"""Direct terminal-to-backend commands. No HTTP, shell execution or browser."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import shlex
import threading
import zipfile

from royale import store
from royale.data import list_prepared
from royale.diagnostics import diagnostics
from royale.emulator import Controller
from royale.jobs import Jobs
from royale.learning import TrainConfig, checkpoint_path, list_runs, load_checkpoint
from royale.sources import catalog

HELP = [
    "space start/stop autoplay   . inspect step   esc STOP   q quit",
    "c connect   m model   d deck   t train   k calibrate   v preview",
    "g toggle inline board between logs and MuMu preview",
    ": command   ? help",
    "",
    "instances | connect [INDEX] | disconnect",
    "models | model INDEX|RUN/best.pt",
    "combination (show replay, board, baseline and combined proposals)",
    "profiles | profile INDEX|ID | calibrate CARD1,CARD2,CARD3,CARD4",
    "positioning baseline|shadow|learned|hybrid [PLACEMENT_RUN/best.pt] (disarms inputs)",
    "cards [SEARCH] | deck [CARD1,...,CARD8] | deck replace OLD NEW | deck sync",
    "download [cochon] | prepare | data | sources",
    "train [bc|bc_cql] [steps] [seed] [cuda:0|cpu]",
    "resume [RUN/latest.pt] [steps] | cancel",
    "evaluate [RUN/best.pt] | runs | export [RUN]",
    "start [PERMISSION] | stop | pause | step | practice",
    "dry-run (explicit input-off diagnostics only)",
    "sessions | diagnose",
    "sim-train [games] [steps] [seed] [cuda:0|cpu] | sim-runs",
]


def parse_command(command: str) -> list[str]:
    # Preserve Windows backslashes. Quotes group values; no shell interpolation.
    words = shlex.split(command, posix=False)
    return [w[1:-1] if len(w) > 1 and w[0] == w[-1] and w[0] in "\"'" else w for w in words]


def compact_event(record: dict) -> str:
    kind, payload = record.get("kind", "state"), record.get("decision")
    stamp = record.get("time", "")[11:19]
    if payload:
        label = {"confirmed": "land", "dispatched_unconfirmed": "play",
                 "dry_run": "dry", "wait": "wait"}.get(payload.get("state"), "decision")
        line = f"[{label}] {stamp} {payload['action']} frame={payload.get('frame_id', '?')}"
        combined = payload.get("combination")
        if combined:
            line += f" | {combined['mode']}"
            for name, short in (("replay", "R"), ("board", "B"), ("combined", "C")):
                proposal = combined.get(name)
                line += f" {short}={proposal['action'] if proposal else '?'}"
        return line
    message = str(record.get("message", "")).replace("\n", " ")
    if "screencap" in message and "timed out" in message:
        message = "capture timeout / disarmed"
    elif message.startswith("Loaded frozen research policy "):
        message = message.removeprefix("Loaded frozen research policy ")
    return f"[{kind}] {stamp} {message}"


class ConsoleService:
    def __init__(self, controller=None, jobs=None):
        store.init_workspace()
        self.controller = controller or Controller()
        self.jobs = jobs or Jobs()
        self.control_epoch = 0
        self.command_lock = threading.Lock()
        self.closed = False
        self.controller.autoplay_available = lambda: not any(
            p.poll() is None for p in list(self.jobs.processes.values()))

    def stop(self):
        self.control_epoch += 1
        self.controller.stop("STOP")
        return ["[state] STOP / disarmed"]

    def close(self):
        self.closed = True
        self.stop()
        self.controller.shutdown.set()
        for job_id, process in self.jobs.processes.items():
            if process.poll() is None:
                self.jobs.cancel(job_id)

    def runs(self):
        runs = [{**r, "scope": "hog"} for r in list_runs()]
        for path in (store.WORKSPACE / "multideck" / "runs").glob("*/run.json"):
            run = store.read_json(path)
            run.update(scope="all", checkpoints=[p.name for p in path.parent.glob("*.pt")])
            runs.append(run)
        for path in (store.WORKSPACE / "competitive-runs").glob("*/run.json"):
            run = store.read_json(path)
            if run.get("status") == "completed":
                run.update(scope="competitive", checkpoints=[p.name for p in path.parent.glob("*.pt")])
                runs.append(run)
        return sorted(runs, key=lambda r: ({"all": 2, "hog": 1, "competitive": 0}[r["scope"]],
                                          r.get("created_at", "")), reverse=True)

    def models(self):
        models = [{"reference": f"{r['scope'] + '/' if r['scope'] != 'hog' else ''}{r['id']}/best.pt", "run": r}
                  for r in self.runs() if r["status"] in ("completed", "running")
                  and "best.pt" in r["checkpoints"]]
        for path in sorted((store.WORKSPACE / "combined-policies").glob("*/policy.json"), reverse=True):
            bundle = store.read_json(path, {})
            if bundle.get("schema") == "replay-board-bounded-rerank-v1":
                models.append({"reference": f"combined/{path.parent.name}/policy.json",
                               "run": {**bundle, "scope": "combined", "status": "research"}})
        if store.read_json(store.WORKSPACE / "policy-settings.json", {}).get("experimental_board_models") is False:
            models = [m for m in models if not m["reference"].startswith(("competitive/", "combined/"))]
        return models

    def datasets(self):
        result = []
        for path in sorted((store.WORKSPACE / "multideck" / "datasets").glob("*/manifest.json"), reverse=True):
            m = store.read_json(path)
            result.append({**m, "scope": "all", "counts": {**m["counts"], "decisions": m["counts"]["rows"]}})
        return result + [{**m, "scope": "hog"} for m in list_prepared()]

    def profiles(self):
        return [{"id": p.parent.name, **store.read_json(p)}
                for p in sorted((store.WORKSPACE / "profiles").glob("*/profile.json"), reverse=True)]

    def snapshot(self):
        runs, datasets = self.runs(), self.datasets()
        status = self.controller.status()
        if status["session_id"]:
            store.atomic_json(store.WORKSPACE / "sessions" / status["session_id"] / "live-status.json",
                              {"updated_at": store.utc(), **status})
        return {"controller": status, "diagnostics": diagnostics(),
                "runs": runs, "datasets": datasets, "jobs": self.jobs.list(),
                "profiles": self.profiles(), "events": store.tail_events(150)}

    def saved_authorization(self):
        record = store.read_json(store.WORKSPACE / "operator_authorization.json", {})
        selected = getattr(self.controller.adapter, "instance", None)
        if (not record.get("operator_confirmed") or not self.controller.adapter.serial
                or record.get("serial") != self.controller.adapter.serial
                or (selected and record.get("instance") != selected["index"])):
            return ""
        return str(record.get("declaration") or "")

    def saved_autoplay_authorization(self):
        record = store.read_json(store.WORKSPACE / "operator_authorization.json", {})
        return self.saved_authorization() if record.get("auto_arm") else ""

    def _reference(self, value=None):
        if value and value.isdigit():
            models = self.models()
            index = int(value) - 1
            if not 0 <= index < len(models):
                raise ValueError("Model index out of range")
            return models[index]["reference"]
        if value and value != "latest":
            return value
        if self.controller.checkpoint and value != "latest":
            return self.controller.checkpoint
        models = [m for m in self.models() if not m["reference"].startswith(("competitive/", "combined/"))]
        preferred = store.read_json(store.WORKSPACE / "policy-settings.json", {}).get("default_model")
        if preferred:
            if preferred not in {m["reference"] for m in models}:
                raise ValueError("Configured default model is unavailable; select a completed checkpoint")
            return preferred
        if not models:
            raise ValueError("No default model. Train a baseline or explicitly select competitive/RUN/best.pt.")
        return models[0]["reference"]

    def launch_training(self, config: TrainConfig):
        with self.controller.lock:
            if (self.controller.armed or self.controller.arm_request
                    or self.controller.autoplay_authorization and not self.controller.autoplay_paused):
                raise ValueError("Disarm, pause automatic play and cancel pending autoplay before training")
            config.validate()
            return self.jobs.launch("train-all" if config.__class__.__module__.endswith("multideck_learning")
                                    else "train", asdict(config))

    def execute(self, command: str, epoch=None) -> list[str]:
        words = parse_command(command)
        if not words:
            return []
        operation, *args = words
        operation = operation.lower()
        if operation in ("stop", "disarm"):
            return self.stop()
        with self.command_lock:
            if self.closed:
                raise ValueError("Terminal is closing")
            if epoch is not None and epoch != self.control_epoch:
                raise ValueError("Command cancelled by STOP")
            if operation in ("auto", "start", "autoplay", "autoplay-when-ready", "arm"):
                with self.controller.lock:
                    if epoch is not None and epoch != self.control_epoch:
                        raise ValueError("Command cancelled by STOP")
                    return self._execute(operation, args)
            return self._execute(operation, args)

    def _execute(self, operation, args):
        c = self.controller
        if operation in ("help", "?"):
            return HELP
        if operation in ("devices", "instances"):
            devices = c.adapter.devices()
            return [f"[mumu] #{d['index']} {d['name']} / "
                    f"{'running' if d['status'] == 'device' else d['status']} / {d['serial'] or '--'}"
                    for d in devices] or ["[mumu] no instance"]
        if operation == "connect":
            c.connect(args[0] if args else None)
            selected = getattr(c.adapter, "instance", None)
            label = f"#{selected['index']}" if selected else ""
            return [f"[mumu] {label} {c.adapter.serial} / emulator capture only"]
        if operation == "disconnect":
            self.stop()
            c.shutdown.set()
            if c.thread:
                c.thread.join(timeout=3)
            with c.lock:
                c.adapter.serial, c.frame, c.observation = None, None, None
                if hasattr(c.adapter, "instance"):
                    c.adapter.instance = None
                c.profile, c.profile_dir, c.state = None, None, "disconnected"
            return ["[mumu] disconnected"]
        if operation == "model":
            reference = self._reference(args[0] if args else "latest")
            c.load_model(reference)
            return [f"[model] {reference} / research / disarmed"]
        if operation == "combination":
            report = (c.last_decision or {}).get("combination")
            if not report:
                return ["[combined] Select a combined bundle and inspect a readable battle frame first."]
            lines = [f"[combined] mode={report['mode']} fallback={report.get('fallback') or 'none'}"]
            for name in ("replay", "board", "baseline", "combined"):
                proposal = report.get(name)
                lines.append(f"[{name}] {proposal['action'] if proposal else 'unavailable'}")
            lines.append(f"[combined] candidate overrides={report.get('candidate_overrides', 0)} / "
                         f"{report.get('frames', 0)} frames; disagreement is not proof of improvement")
            return lines
        if operation in ("models", "runs"):
            if operation == "models":
                return [f"{i:2} {m['reference']}" for i, m in enumerate(self.models(), 1)] or ["[model] none"]
            return [f"{r['id']} {r['status']} step={r.get('step', 0)}" for r in self.runs()[:20]] or ["[run] none"]
        if operation in ("profiles", "profile"):
            profiles = self.profiles()
            if operation == "profiles":
                return [f"{i:2} {p['id']} {p['name']}" for i, p in enumerate(profiles, 1)] or ["[profile] none"]
            if not args:
                raise ValueError("Use profile INDEX or profile ID")
            value = args[0]
            if value.isdigit():
                if not 1 <= int(value) <= len(profiles):
                    raise ValueError("Profile index out of range")
                value = profiles[int(value) - 1]["id"]
            c.load_profile(value)
            return [f"[profile] {value} / disarmed"]
        if operation == "positioning":
            if not 1 <= len(args) <= 2 or args[0] not in ("baseline", "shadow", "learned", "hybrid"):
                raise ValueError("Use positioning baseline|shadow|learned|hybrid [RUN/best.pt]")
            profile = c.configure_placement(args[0], args[1] if len(args) == 2 else None)
            return [f"[positioning] {profile.placement_mode} / {profile.placement_checkpoint or 'no second model'}",
                    "[inputs] disarmed; configuration applies to this session only"]
        if operation == "cards":
            from royale.cards import CARDS, CATALOG_VERSION
            query = " ".join(args).lower()
            vocabulary = getattr(c.model, "vocabulary", None)
            return [f"[cards] catalog {CATALOG_VERSION} / base, -ev1, -hero"] + [
                f"{card} / {spec.cost if spec.cost else 'variable'} elixir / {spec.kind}"
                + (" / absent from loaded model" if vocabulary is not None and card not in vocabulary else "")
                for card, spec in sorted(CARDS.items()) if query in card]
        if operation == "deck":
            if not c.profile:
                raise ValueError("Load a calibration profile first")
            if not args:
                return ["[deck] " + ",".join(c.profile.deck)]
            if args == ["sync"]:
                profile = c.sync_deck()
                return ["[deck] " + ",".join(profile.deck),
                        "[inputs] detected deck saved / paused / Space resumes"]
            if args[0] == "replace":
                from royale.cards import canonical_card
                if len(args) != 3:
                    raise ValueError("Use deck replace OLD NEW")
                old, new = map(canonical_card, args[1:])
                if old not in c.profile.deck:
                    raise ValueError("Replacement card is not in the configured deck: " + old)
                deck = [new if card == old else card for card in c.profile.deck]
            else:
                deck = [card.strip() for card in " ".join(args).split(",")]
            profile = c.update_deck(deck)
            return ["[deck] " + ",".join(profile.deck),
                    "[inputs] paused / check the deck, then Space resumes"]
        if operation == "dry-run":
            c.stop("Explicit dry-run; automatic play paused")
            c.start()
            return ["[state] dry-run / automatic play paused"]
        if operation in ("start", "auto", "autoplay", "autoplay-when-ready"):
            if not c.autoplay_available():
                raise ValueError("Finish or cancel the worker before enabling automatic play")
            authorization = " ".join(args) or (
                c.autoplay_authorization if c._autoplay_target_matches() else self.saved_authorization())
            if not authorization:
                raise ValueError("Start needs saved permission for this MuMu instance; use start PERMISSION.")
            c.enable_autoplay(authorization)
            return ["[state] START / autoplay active / waiting for valid battle / Space or Esc stops"]
        if operation == "practice":
            from royale.practice import launch_practice
            if any(p.poll() is None for p in self.jobs.processes.values()):
                raise ValueError("Finish or cancel the worker before practice")
            epoch = self.control_epoch
            generation = c.generation
            resume_auto = c.autoplay_authorization and not c.autoplay_paused
            try:
                launch_practice(c, self.saved_authorization())
                with c.lock:
                    if (resume_auto and epoch == self.control_epoch
                            and c.generation == generation + 1 and not self.closed):
                        c.enable_autoplay(c.autoplay_authorization)
            finally:
                if self.closed:
                    c.shutdown.set()
            return ["[practice] navigation complete / "
                    + ("automatic play waiting" if resume_auto else "inputs still disarmed")]
        if operation == "pause":
            self.stop()
            with c.lock:
                c.state = "paused"
            return ["[state] paused / disarmed"]
        if operation == "step":
            decision = c.step()
            return [f"[decision] {decision['action']} / {decision.get('state', decision.get('reason', ''))}"]
        if operation == "arm":
            if any(p.poll() is None for p in self.jobs.processes.values()):
                raise ValueError("Finish or cancel the worker before arming")
            authorization = " ".join(args) or self.saved_authorization()
            c.arm(authorization)
            return ["[inputs] ON / permitted test autoplay / research model"]
        if operation == "download":
            source = args[0] if args else "cochon"
            eligible = {s["id"] for s in catalog() if s["status"] == "eligible"}
            if source not in eligible:
                raise ValueError("Source needs license/schema review")
            self.jobs.launch("download", {"source_id": source})
            return [f"[data] downloading {source}"]
        if operation == "prepare":
            self.jobs.launch("prepare-all", {})
            return ["[data] all decks / battle-locked splits"]
        if operation == "data":
            return [f"{d['id']} battles={d['counts']['accepted_battles']} decisions={d['counts']['decisions']}"
                    for d in self.datasets()] or ["[data] none"]
        if operation == "sources":
            return [f"{s['id']:15} {s['status']}" for s in catalog()]
        if operation == "sim-train":
            from royale.board_learning import Config
            with c.lock:
                if (c.armed or c.arm_request
                        or c.autoplay_authorization and not c.autoplay_paused):
                    raise ValueError("Disarm, pause automatic play and cancel pending autoplay before sandbox training")
                config = Config(games=int(args[0]) if args else 500,
                                steps=int(args[1]) if len(args) > 1 else 1000,
                                seed=int(args[2]) if len(args) > 2 else 42,
                                device=args[3] if len(args) > 3 else "cuda:0")
                config.validate()
                self.jobs.launch("train-board", asdict(config))
            return ["[train] Board attention + GRU / synthetic simulator supervision / no live promotion"]
        if operation == "sim-runs":
            paths = sorted((store.WORKSPACE / "board-runs").glob("*/run.json"), reverse=True)
            return [f"[sim] {p.parent.name} {store.read_json(p)['status']} / approximate mechanics"
                    for p in paths] or ["[sim] no board runs"]
        if operation in ("train", "train-legacy"):
            datasets = [d for d in self.datasets() if d["scope"] == ("hog" if operation == "train-legacy" else "all")]
            if not datasets:
                raise ValueError("Prepare a complete all-deck corpus first (train-legacy is Hog Cycle only)")
            config_type = TrainConfig
            if operation == "train":
                from royale.multideck_learning import Config
                config_type = Config
                # A newer focused child corpus must not replace broad training by default.
                datasets.sort(key=lambda d: d.get("counts", {}).get("accepted_battles", 0), reverse=True)
            config = config_type(dataset_id=datasets[0]["id"], algorithm=args[0] if args else "bc",
                                 steps=int(args[1]) if len(args) > 1 else 600,
                                 seed=int(args[2]) if len(args) > 2 else 42,
                                 device=args[3] if len(args) > 3 else "cuda:0")
            self.launch_training(config)
            return [f"[train] {config.algorithm} {config.device} steps={config.steps}"]
        if operation == "resume":
            reference = self._reference(args[0] if args else None)
            if reference.startswith("all/"):
                raise ValueError("All-deck continuation uses --initialize via royale.multideck; optimizer resume is not implemented")
            _, checkpoint = load_checkpoint(reference)
            config = dict(checkpoint["config"])
            config.update(resume=reference, steps=int(args[1]) if len(args) > 1 else 600)
            self.launch_training(TrainConfig(**config))
            return [f"[train] resuming {reference}"]
        if operation == "evaluate":
            reference = self._reference(args[0] if args else None)
            self.jobs.launch("evaluate-all" if reference.startswith("all/") else "evaluate",
                             {"reference": reference[4:] if reference.startswith("all/") else reference,
                              "split": "test"})
            return [f"[eval] locked test / {reference}"]
        if operation == "cancel":
            active = [j for j in self.jobs.list() if j["status"] in ("starting", "running")]
            for job in active:
                self.jobs.cancel(job["id"])
            return ["[worker] cancel requested" if active else "[worker] idle"]
        if operation == "calibrate":
            if not c.adapter.serial:
                raise ValueError("Connect MuMu first")
            if not args:
                raise ValueError("Use calibrate CARD1,CARD2,CARD3,CARD4 (left to right)")
            c.stop("Calibration / disarmed")
            self.jobs.launch("calibrate", {"serial": c.adapter.serial, "cards": args[0].split(","),
                                          "profile": c.profile.model_dump() if c.profile else None})
            return ["[calibrate] select regions in the frozen-frame window; Esc cancels"]
        if operation == "sessions":
            return [f"{p.parent.name} outcome={store.read_json(p).get('outcome') or 'unknown'}"
                    for p in sorted((store.WORKSPACE / "sessions").glob("*/session.json"), reverse=True)][:20] or ["[session] none"]
        if operation == "export":
            reference = args[0] if args else self._reference()
            all_cards = reference.startswith("all/")
            run_id = reference.split("/")[1 if all_cards else 0]
            base = store.WORKSPACE / "multideck" / "runs" if all_cards else store.WORKSPACE / "runs"
            directory = store.contained(base, run_id)
            if not (directory / "run.json").exists():
                raise ValueError("Unknown run")
            output = store.WORKSPACE / "exports" / f"{directory.name}.zip"
            with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
                for path in directory.iterdir():
                    if path.suffix in (".json", ".csv"):
                        archive.write(path, path.name)
            return [f"[export] {output}"]
        if operation == "diagnose":
            d = diagnostics(force=True)
            return [f"[gpu] {d['gpu']['name'] if d['gpu'] else 'unavailable'} CUDA={d['cuda_available']}",
                    f"[env] Python {d['python']} Torch {d['torch']} free={d['disk_free_gb']}GiB",
                    f"[adb] {d['adb_path'] or 'not found'}"]
        raise ValueError(f"Unknown command: {operation}. Press ? for commands.")
