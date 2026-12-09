"""Fixed-budget, resumable placement refinement; no automatic autoplay promotion."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import signal
import threading
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from royale import store
from royale.learning import save_checkpoint
from royale.multideck_learning import checkpoint_path, load_checkpoint
from royale.placement_long_data import load as load_data, prepare
from royale.placement_specialist import (SCHEMA as PREVIOUS_SCHEMA, blend_scores, calibrate,
                                         metrics, tile_head)

SCHEMA = "ultimate-placement-residual-v2"


class ResidualPlacement(nn.Module):
    """Frozen incumbent mixture plus bounded spatial corrections."""
    def __init__(self, hidden, width=256, dropout=.2, limit=2., cards=8):
        super().__init__()
        self.parent_head, self.previous_head = tile_head(hidden), tile_head(hidden)
        for parameter in (*self.parent_head.parameters(), *self.previous_head.parameters()):
            parameter.requires_grad_(False)
        self.register_buffer("previous_weights", torch.zeros(cards))
        self.correction = nn.Sequential(
            nn.LayerNorm(hidden + 32), nn.Linear(hidden + 32, width), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout))
        self.spatial = nn.Linear(width, 576 + 18 + 32)
        nn.init.zeros_(self.spatial.weight)
        nn.init.zeros_(self.spatial.bias)
        self.limit = limit

    def teacher(self, joint, card):
        with torch.no_grad():
            parent = self.parent_head(joint).log_softmax(-1)
            previous = self.previous_head(joint).log_softmax(-1)
            weights = self.previous_weights[card, None]
            return torch.logaddexp(parent + (1 - weights).clamp_min(1e-30).log(),
                                   previous + weights.clamp_min(1e-30).log())

    def forward(self, joint, card, teacher=None):
        teacher = self.teacher(joint, card) if teacher is None else teacher
        raw = self.spatial(self.correction(joint))
        grid = raw[:, :576].reshape(-1, 32, 18)
        grid = grid + raw[:, 576:594, None].transpose(1, 2) + raw[:, 594:, None]
        delta = self.limit * (grid.flatten(1) / self.limit).tanh()
        return (teacher + delta).log_softmax(-1)


def loss_for(logp, target, teacher, smoothing, distillation):
    exact = F.nll_loss(logp, target)
    dx = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=target.device)
    dy = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=target.device)
    x, y = target[:, None] % 18 + dx, target[:, None] // 18 + dy
    valid = (x >= 0) & (x < 18) & (y >= 0) & (y < 32)
    neighbors = (y.clamp(0, 31) * 18 + x.clamp(0, 17)).long()
    spatial = -(logp.gather(1, neighbors) * valid).sum(-1) / valid.sum(-1)
    anchor = F.kl_div(logp, teacher, log_target=True, reduction="batchmean")
    return (1 - smoothing) * exact + smoothing * spatial.mean() + distillation * anchor


@dataclass
class Config:
    dataset: str
    initialize: str
    steps: int = 200000
    batch_size: int = 512
    width: int = 256
    dropout: float = .2
    limit: float = 2.
    learning_rate: float = .00005
    warmup_steps: int = 2000
    weight_decay: float = .02
    smoothing: float = .05
    distillation: float = .2
    ema_decay: float = .999
    evaluate_every: int = 2000
    save_every: int = 1000
    heartbeat_every: int = 250
    seed: int = 107
    device: str = "cuda:0"
    resume: str | None = None

    def validate(self):
        integers = (self.steps, self.batch_size, self.width, self.warmup_steps, self.evaluate_every,
                    self.save_every, self.heartbeat_every, self.seed)
        if (any(type(v) is not int for v in integers) or not 1 <= self.steps <= 1000000
                or not 1 <= self.batch_size <= 2048 or self.width not in (64, 128, 256, 512)
                or not 0 <= self.warmup_steps < self.steps
                or not 1 <= self.evaluate_every <= self.steps or not 1 <= self.save_every <= self.steps
                or not 1 <= self.heartbeat_every <= self.steps or not 0 <= self.seed < 2**31):
            raise ValueError("Invalid long placement training budget")
        floats = (self.dropout, self.limit, self.learning_rate, self.weight_decay,
                  self.smoothing, self.distillation, self.ema_decay)
        if (not all(math.isfinite(v) for v in floats) or not 0 <= self.dropout <= .5
                or not .1 <= self.limit <= 4 or not 0 < self.learning_rate <= .001
                or not 0 <= self.weight_decay <= 1 or not 0 <= self.smoothing <= .2
                or not 0 <= self.distillation <= 2 or not 0 <= self.ema_decay < 1):
            raise ValueError("Invalid placement regularization settings")
        if self.device not in ("cpu", "cuda:0") or self.device == "cuda:0" and not torch.cuda.is_available():
            raise ValueError("Requested placement training device unavailable")


def rate(config, step):
    if config.warmup_steps and step <= config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    fraction = (step - config.warmup_steps - 1) / max(1, config.steps - config.warmup_steps - 1)
    return config.learning_rate * (.05 + .95 * .5 * (1 + math.cos(math.pi * fraction)))


def batch(data, indices, device):
    return (torch.tensor(data["joint"][indices], device=device),
            torch.tensor(data["card"][indices], device=device),
            torch.tensor(data["target"][indices], device=device))


@torch.inference_mode()
def predict(model, data, device, teacher_only=False):
    model.eval()
    outputs = []
    for start in range(0, len(data["target"]), 512):
        x, card, _ = batch(data, slice(start, start + 512), device)
        outputs.append((model.teacher(x, card) if teacher_only else model(x, card)).cpu().numpy())
    return np.concatenate(outputs)


def evaluate(model, data, cards, device):
    return metrics(predict(model, data, device), data, cards)


def sampler(data):
    populations = [np.flatnonzero(data["card"] == i) for i in np.unique(data["card"])]
    probabilities = np.sqrt([len(p) for p in populations])
    return populations, probabilities / probabilities.sum()


def sample(populations, probabilities, rng, size):
    chosen = rng.choice(len(populations), size=size, p=probabilities)
    indices = np.empty(size, dtype=np.int64)
    for i, population in enumerate(populations):
        mask = chosen == i
        indices[mask] = population[rng.integers(len(population), size=int(mask.sum()))]
    return indices


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def previous_checkpoint(reference):
    path = store.contained(store.WORKSPACE / "placement-runs", reference)
    run = store.read_json(path.parent / "run.json", {})
    if (path.name != "best.pt" or run.get("status") != "completed"
            or store.sha256(path) != run.get("checkpoint_sha256") or run.get("schema") != PREVIOUS_SCHEMA):
        raise ValueError("Initialize from a completed verified first-generation placement specialist")
    return torch.load(path, map_location="cpu", weights_only=True), store.sha256(path)


def validate_resume(config, checkpoint, data_hash, teacher_hash):
    if (checkpoint.get("schema") != SCHEMA or checkpoint.get("dataset_sha256") != data_hash
            or checkpoint.get("teacher_sha256") != teacher_hash):
        raise ValueError("Long placement resume lineage mismatch")
    for name, value in asdict(config).items():
        if name != "resume" and checkpoint["config"].get(name) != value:
            raise ValueError(f"Resume changed {name}; start a new experiment instead")
    if (not 0 <= checkpoint["step"] <= config.steps
            or checkpoint.get("run", {}).get("status") == "completed"):
        raise ValueError("Resume requires an unfinished training or final-evaluation run")


def train(config, progress=lambda **p: None, cancel=None):
    config.validate()
    torch.set_num_threads(4)
    torch.manual_seed(config.seed)
    if config.device == "cuda:0":
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.set_per_process_memory_fraction(.5)
    meta, data = load_data(config.dataset, ("train", "validation"))
    data_hash = store.sha256(store.WORKSPACE / "placement-long-datasets" / config.dataset / "manifest.json")
    teacher, teacher_hash = previous_checkpoint(config.initialize)
    if (teacher["cards"] != meta["cards"] or teacher["replay_sha256"] != meta["replay_sha256"]
            or store.sha256(checkpoint_path(meta["replay_reference"].removeprefix("all/"))) != meta["replay_sha256"]):
        raise ValueError("Training features, incumbent and frozen encoder must match")
    parent, _ = load_checkpoint(meta["replay_reference"].removeprefix("all/"), "cpu")
    model = ResidualPlacement(meta["hidden"], config.width, config.dropout, config.limit)
    model.parent_head.load_state_dict(parent.tile.state_dict())
    model.previous_head.load_state_dict(teacher["model"])
    model.previous_weights.copy_(torch.tensor([teacher["blend_weights"][c] for c in meta["cards"]]))
    del parent
    model.to(config.device)
    ema = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config.learning_rate, weight_decay=config.weight_decay)
    rng = np.random.default_rng(config.seed)
    populations, probabilities = sampler(data["train"])
    validation_teacher = predict(model, data["validation"], config.device, teacher_only=True)
    initial = metrics(validation_teacher, data["validation"], meta["cards"])
    completed, best_value, best_state = 0, initial["macro_card_cross_entropy"], cpu_state(ema)
    if config.resume:
        path = store.contained(store.WORKSPACE / "placement-runs", config.resume)
        integrity = store.read_json(path.with_suffix(".sha256.json"), {})
        if path.name != "latest.pt" or store.sha256(path) != integrity.get("sha256"):
            raise ValueError("Resume checkpoint integrity failure")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        validate_resume(config, checkpoint, data_hash, teacher_hash)
        directory = path.parent
        run = checkpoint["run"]
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        completed = checkpoint["step"]
        best_value, best_state = checkpoint["best_value"], checkpoint["best_model"]
        rng.bit_generator.state = json.loads(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if config.device == "cuda:0":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        source_hashes = {name: store.sha256(Path(__file__).with_name(name)) for name in run["source_sha256"]}
        if source_hashes != run["source_sha256"]:
            raise ValueError("Training source changed since latest checkpoint; cannot resume exactly")
    else:
        directory = store.WORKSPACE / "placement-runs" / store.identifier("ultimate-position-v2")
        directory.mkdir(parents=True)
        run = {
            "id": directory.name, "schema": SCHEMA, "created_at": store.utc(), "config": asdict(config),
            "dataset_sha256": data_hash, "teacher_sha256": teacher_hash, "cards": meta["cards"],
            "replay_reference": meta["replay_reference"], "replay_sha256": meta["replay_sha256"],
            "dataset": {s: {k: v for k, v in info.items() if k not in ("source_shards", "files")}
                        for s, info in meta["splits"].items()},
            "baseline_validation": initial, "best_validation": initial, "best_step": 0, "history": [],
            "selection": "Lowest EMA macro-card validation placement NLL, including the unchanged incumbent.",
            "stopping": "Fixed optimizer budget. No validation plateau stops training early.",
            "live_promoted": False, "live_win_rate": None, "neural_board_features": False,
            "source_sha256": {name: store.sha256(Path(__file__).with_name(name)) for name in
                              ("placement_long_training.py", "placement_long_data.py", "placement_specialist.py")},
            "limitations": [meta["scope"], meta["training"], meta["holdout"], meta["test_note"]],
        }
    initial_step, started = completed, time.monotonic()
    prior_seconds = run.get("elapsed_seconds", 0.)
    run.update(status="running", pid=os.getpid(), step=completed, optimizer_resumed=bool(config.resume))

    def persist():
        run.update(step=completed, updated_at=store.utc(),
                   elapsed_seconds=prior_seconds + time.monotonic() - started,
                   latest_checkpoint_step=completed)
        latest = {
            "schema": SCHEMA, "config": asdict(config), "step": completed, "dataset_sha256": data_hash,
            "teacher_sha256": teacher_hash, "model": cpu_state(model), "ema": cpu_state(ema),
            "optimizer": optimizer.state_dict(), "best_model": best_state, "best_value": best_value,
            "numpy_rng": json.dumps(rng.bit_generator.state), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if config.device == "cuda:0" else [], "run": run,
        }
        save_checkpoint(directory / "latest.pt", latest)
        store.atomic_json(directory / "run.json", run)

    def runtime_checkpoint(state, weights, supported, step):
        return {"schema": SCHEMA, "hidden": meta["hidden"], "width": config.width,
                "dropout": config.dropout, "limit": config.limit, "cards": meta["cards"],
                "replay_reference": meta["replay_reference"], "replay_sha256": meta["replay_sha256"],
                "dataset_sha256": data_hash, "teacher_sha256": teacher_hash, "model": state,
                "blend_weights": weights, "supported_cards": supported, "step": step}

    persist()
    progress(stage="training_started", run_id=run["id"], step=completed, total=config.steps)
    try:
        for step in range(completed + 1, config.steps + 1):
            if cancel is not None and cancel.is_set():
                run.update(status="interrupted", stop_reason="operator_request")
                persist()
                return run
            model.train()
            indices = sample(populations, probabilities, rng, config.batch_size)
            x, card, target = batch(data["train"], indices, config.device)
            teacher_logp = model.teacher(x, card)
            logp = model(x, card, teacher_logp)
            loss = loss_for(logp, target, teacher_logp, config.smoothing, config.distillation)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite long-run placement loss")
            lr = rate(config, step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
            optimizer.step()
            with torch.no_grad():
                parameters = dict(model.named_parameters())
                for name, parameter in ema.named_parameters():
                    if parameters[name].requires_grad:
                        parameter.mul_(config.ema_decay).add_(parameters[name], alpha=1 - config.ema_decay)
            completed = step
            if step % config.evaluate_every == 0 or step == config.steps:
                measured = evaluate(ema, data["validation"], meta["cards"], config.device)
                value = measured["macro_card_cross_entropy"]
                if not math.isfinite(value):
                    raise ValueError("Nonfinite placement validation")
                if value < best_value:
                    best_value, best_state = value, cpu_state(ema)
                    run.update(best_step=step, best_validation=measured)
                    save_checkpoint(directory / "best.pt", runtime_checkpoint(
                        best_state, {c: 1. for c in meta["cards"]}, meta["cards"], step))
                run["history"].append({"step": step, "loss": float(loss.detach()),
                                       "macro_placement_nll": value, "learning_rate": lr})
                progress(stage="validation", run_id=run["id"], step=step, total=config.steps,
                         validation=measured, best_step=run["best_step"])
            if step % config.save_every == 0 or step == config.steps:
                persist()
            if step % config.heartbeat_every == 0 or step == config.steps:
                elapsed = time.monotonic() - started
                speed = (step - initial_step) / max(elapsed, 1e-9)
                run.update(step=step, updated_at=store.utc(), elapsed_seconds=prior_seconds + elapsed,
                           updates_per_second=speed, eta_seconds=(config.steps - step) / max(speed, 1e-9))
                store.atomic_json(directory / "run.json", run)
                progress(stage="training", run_id=run["id"], step=step, total=config.steps,
                         loss=float(loss.detach()), best_step=run["best_step"], learning_rate=lr,
                         updates_per_second=speed, eta_seconds=run["eta_seconds"])
        ema.load_state_dict(best_state)
        candidate = predict(ema, data["validation"], config.device)
        weights = calibrate(validation_teacher, candidate, data["validation"], meta["cards"])
        supported = sorted(set(teacher["supported_cards"]) | {c for c, w in weights.items() if w > 0})
        run.update(selection_frozen_at=store.utc(), blend_weights=weights, supported_cards=supported,
                   validation_improved=best_value < initial["macro_card_cross_entropy"],
                   checkpoint=directory.name + "/best.pt")
        store.atomic_json(directory / "run.json", run)
        # Load test features only after all training and validation selection are frozen.
        _, test_parts = load_data(config.dataset, ("test",))
        test = test_parts["test"]
        previous = predict(ema, test, config.device, teacher_only=True)
        proposed = predict(ema, test, config.device)
        mixed = blend_scores(previous, proposed, [weights[meta["cards"][i]] for i in test["card"]])
        run.update(incumbent_test=metrics(previous, test, meta["cards"]),
                   candidate_test=metrics(proposed, test, meta["cards"]),
                   tandem_test=metrics(mixed, test, meta["cards"]))
        save_checkpoint(directory / "best.pt", runtime_checkpoint(best_state, weights, supported, run["best_step"]))
        if previous_checkpoint(config.initialize)[1] != teacher_hash:
            raise ValueError("Incumbent checkpoint changed during training")
        if store.sha256(checkpoint_path(meta["replay_reference"].removeprefix("all/"))) != meta["replay_sha256"]:
            raise ValueError("Replay checkpoint changed during training")
        run.update(status="completed", stop_reason="fixed_update_budget",
                   checkpoint_sha256=store.sha256(directory / "best.pt"),
                   parent_unchanged=True, incumbent_unchanged=True, completed_at=store.utc())
        persist()
    except BaseException as exc:
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        # The last atomic latest.pt remains the exact resumable optimizer boundary.
        store.atomic_json(directory / "run.json", run)
        raise
    return run


class LongPlacementPredictor:
    uses_replay_context = True
    neural_board_features = False

    def __init__(self, reference, checkpoint, run):
        if (checkpoint.get("schema") != SCHEMA or checkpoint.get("dataset_sha256") != run.get("dataset_sha256")
                or checkpoint.get("replay_sha256") != run.get("replay_sha256")):
            raise ValueError("Long placement checkpoint contract mismatch")
        self.model = ResidualPlacement(checkpoint["hidden"], checkpoint["width"],
                                       checkpoint["dropout"], checkpoint["limit"]).eval()
        self.model.load_state_dict(checkpoint["model"])
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError("Nonfinite placement correction")
        self.supported, self.weights = set(checkpoint["supported_cards"]), checkpoint["blend_weights"]
        self.parent_reference, self.parent_hash = checkpoint["replay_reference"], checkpoint["replay_sha256"]
        self.reference, self.digest, self.cards = reference, run["checkpoint_sha256"], checkpoint["cards"]

    @torch.inference_mode()
    def scores(self, observation, profile, card, anchor, *, replay_context=None):
        if card not in self.supported:
            raise ValueError("No validated placement gain for this card; preserve baseline")
        if not replay_context or replay_context.get("parent_sha256") != self.parent_hash:
            raise ValueError("Placement correction requires its frozen encoder")
        if replay_context.get("observation") is not observation:
            raise ValueError("Placement context belongs to a different observation")
        slot = sorted(profile.deck).index(card)
        x = torch.cat((replay_context["state"], replay_context["deck"][:, slot]), -1)
        index = torch.tensor([self.cards.index(card)], dtype=torch.long)
        teacher = self.model.teacher(x, index)
        predicted = self.model(x, index, teacher)
        return blend_scores(teacher.numpy(), predicted.numpy(), [self.weights[card]])[0]


def campaign(output, profile_path, *, steps=200000, dataset=None, resume=None, device="cuda:0"):
    output = Path(output)
    if not resume and output.exists():
        raise ValueError("Campaign report already exists; use a new path or explicit resume")
    cancelled = threading.Event()
    profile = store.read_json(Path(profile_path))
    settings = store.read_json(store.WORKSPACE / "policy-settings.json", {})
    incumbent = profile.get("placement_checkpoint")
    replay = settings.get("default_model")
    if not incumbent or not replay:
        raise ValueError("Profile must select the incumbent placement and replay models")
    report = store.read_json(output, {}) if resume else {
        "created_at": store.utc(), "status": "preparing", "requested_updates": steps,
        "incumbent": incumbent, "replay": replay, "profile": str(profile_path),
        "live_promoted": False, "live_win_rate": None}

    def emit(**point):
        report.update(last_progress=point, updated_at=store.utc())
        if point.get("run_id"):
            report["active_run"] = point["run_id"]
            report["status"] = "training"
        if point.get("dataset"):
            report["preparing_dataset"] = point["dataset"]
        store.atomic_json(output, report)
        print(json.dumps(point), flush=True)

    previous_handler = signal.signal(signal.SIGINT, lambda *_: cancelled.set())
    try:
        if resume:
            path = store.contained(store.WORKSPACE / "placement-runs", resume)
            saved = store.read_json(path.parent / "run.json")
            config = Config(**{**saved["config"], "resume": resume})
        else:
            if dataset is None:
                meta = prepare("ultimate-winners-20261208-052933-9282ac", replay, profile["deck"],
                               device=device, progress=emit, cancel=cancelled)
                dataset = meta["id"]
            config = Config(dataset, incumbent, steps=steps, warmup_steps=min(2000, steps - 1),
                            evaluate_every=min(2000, steps), save_every=min(1000, steps),
                            heartbeat_every=min(250, steps), device=device)
        report.update(dataset=config.dataset, config=asdict(config))
        store.atomic_json(output, report)
        result = train(config, emit, cancelled)
        report.update(status=result["status"], active_run=result["id"], step=result["step"],
                      best_step=result["best_step"], result=result)
        store.atomic_json(output, report)
        return report
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        store.atomic_json(output, report)
        raise
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=store.WORKSPACE / "profiles/mumu-starter-900x1600/profile.json")
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--dataset")
    parser.add_argument("--resume")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args(argv)
    if args.steps < 200000:
        parser.error("This long-run launcher requires at least 200,000 optimizer updates")
    result = campaign(args.output, args.profile, steps=args.steps, dataset=args.dataset,
                      resume=args.resume, device=args.device)
    print(json.dumps({"status": result["status"], "run": result.get("active_run"),
                      "step": result.get("step")}), flush=True)


if __name__ == "__main__":
    main()
