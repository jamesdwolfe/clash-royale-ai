"""Ultimate Champion placement-only specialization of a frozen replay Transformer."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from royale import store
from royale.learning import save_checkpoint
from royale.multideck_data import dataset_dir, load_manifest, load_shard, observations
from royale.multideck_learning import checkpoint_path, load_checkpoint
from royale.transformer_policy import AGE_SECONDS, HISTORY, SCHEMA as TRANSFORMER_SCHEMA

SCHEMA = "ultimate-event-placement-specialist-v1"
DATA_SCHEMA = "ultimate-event-placement-features-v1"


def tile_head(hidden):
    return nn.Sequential(nn.Linear(hidden + 32, 128), nn.SiLU(), nn.Linear(128, 576))


@torch.inference_mode()
def prepare(dataset, replay_reference, cards, *, train_rows=80000, heldout_rows=16000,
            device="cuda:0", seed=73, progress=lambda **p: None):
    """Sample across every inherited shard; the target action never enters encoder inputs."""
    manifest = load_manifest(dataset)
    if manifest.get("selection", {}).get("processor") != "ultimate-champion-winners-v1":
        raise ValueError("Strict Ultimate Champion winner data is required")
    model, parent = load_checkpoint(replay_reference.removeprefix("all/"), device)
    if parent.get("schema") != TRANSFORMER_SCHEMA or parent["vocabulary"] != manifest["vocabulary"]:
        raise ValueError("Frozen encoder must be a compatible causal Transformer")
    cards = sorted(cards)
    if len(cards) != 8 or len(set(cards)) != 8 or any(c not in manifest["vocabulary"] for c in cards):
        raise ValueError("Specify eight distinct known target cards")
    if not 8 <= train_rows <= 1000000 or not 8 <= heldout_rows <= 200000:
        raise ValueError("Invalid placement sample limits")
    model.eval()
    rng = np.random.default_rng(seed)
    target = store.WORKSPACE / "placement-event-datasets" / store.identifier("ultimate-tiles")
    target.mkdir(parents=True)
    reference = "all/" + replay_reference.removeprefix("all/")
    parent_hash = store.sha256(checkpoint_path(reference.removeprefix("all/")))
    metadata = {"id": target.name, "schema": DATA_SCHEMA, "status": "preparing", "created_at": store.utc(),
                "replay_reference": reference, "replay_sha256": parent_hash, "cards": cards,
                "source_dataset": dataset, "source_manifest_sha256": store.sha256(dataset_dir(dataset) / "manifest.json"),
                "hidden": parent["config"]["hidden"], "seed": seed, "splits": {},
                "scope": "Real Ultimate Champion deployment targets; encoder sees deck, levels, clock and prior events only.",
                "neural_board_features": False, "exact_deck_only": False,
                "split_policy": "Retain inherited whole-battle splits; reject overlap among sampled battles.",
                "test_note": "Existing corpus holdout, not a fresh independent live benchmark."}
    store.atomic_json(target / "manifest.json", metadata)
    token_to_index = {manifest["vocabulary"][card]: i for i, card in enumerate(cards)}
    seen = {}
    try:
        for split in ("train", "validation", "test"):
            descriptors = manifest["splits"][split]["shards"]
            cap = train_rows if split == "train" else heldout_rows
            per_card_per_shard = max(1, cap // (len(descriptors) * len(cards)))
            parts, audit, total = [], [], 0
            seen[split] = set()
            exact_deck_rows = 0
            for descriptor in descriptors:
                data = load_shard(dataset_dir(dataset), descriptor)
                rows = data["rows"]
                plays = np.flatnonzero(rows[:, 4] >= 2)
                tokens = data["decks"][rows[plays, 0], rows[plays, 1], (rows[plays, 4] - 2) // 576]
                ids = np.concatenate([rng.choice(plays[tokens == token],
                                                min(per_card_per_shard, int((tokens == token).sum())),
                                                replace=False) for token in token_to_index])
                if not len(ids):
                    continue
                chosen = rows[ids]
                if (not np.all(data["battle_quality"][chosen[:, 0]] == 3)
                        or not np.all(data["outcome_known"][chosen[:, 0]])
                        or not np.all(data["outcomes"][chosen[:, 0]] * (1 - 2 * chosen[:, 1]) == 1)):
                    raise ValueError("Sample includes a non-Ultimate or non-winning perspective")
                fingerprints = data["fingerprints"][chosen[:, 0]]
                selected_battles = set(fingerprints.tolist())
                if any(selected_battles & value for name, value in seen.items() if name != split):
                    raise ValueError("Placement battle leakage across splits")
                seen[split].update(selected_battles)
                exact_deck_rows += int(np.all(
                    np.sort(data["decks"][chosen[:, 0], chosen[:, 1]], axis=1) ==
                    sorted(token_to_index), axis=1).sum())
                for start in range(0, len(ids), 256):
                    chunk = ids[start:start + 256]
                    arrays = observations(data, chunk, history_length=HISTORY, age_seconds=AGE_SECONDS)
                    if (arrays["history"][..., 1] < 0).any():
                        raise ValueError("Future event in causal placement context")
                    batch = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
                    tokens_encoded, deck = model.encode(batch)
                    actions = rows[chunk, 4]
                    slots = torch.as_tensor((actions - 2) // 576, device=device)
                    selected_cards = batch["deck"][torch.arange(len(chunk), device=device), slots]
                    joint = torch.cat((tokens_encoded[:, -1],
                                       deck[torch.arange(len(chunk), device=device), slots]), -1)
                    parts.append({"joint": joint.float().cpu().numpy(),
                                  "target": ((actions - 2) % 576).astype(np.int64),
                                  "card": np.array([token_to_index[int(t)] for t in selected_cards.cpu()], np.int64),
                                  "battle": data["fingerprints"][rows[chunk, 0]],
                                  "tick": rows[chunk, 2].copy()})
                total += len(ids)
                audit.append({"file": descriptor["file"], "sha256": descriptor["sha256"], "selected": len(ids)})
                progress(stage="encoding", split=split, shards=len(audit), rows=total)
            if not parts:
                raise ValueError("No target-card plays in an inherited split")
            arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            np.savez_compressed(target / f"{split}.npz", **arrays)
            metadata["splits"][split] = {
                "rows": total, "games": len(seen[split]), "exact_target_deck_rows": exact_deck_rows,
                "by_card": {c: int((arrays["card"] == i).sum()) for i, c in enumerate(cards)},
                "sha256": store.sha256(target / f"{split}.npz"), "source_shards": audit}
            store.atomic_json(target / "manifest.json", metadata)
        if store.sha256(checkpoint_path(reference.removeprefix("all/"))) != parent_hash:
            raise ValueError("Replay parent changed during encoding")
        metadata.update(status="complete", completed_at=store.utc())
        store.atomic_json(target / "manifest.json", metadata)
    except BaseException as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        store.atomic_json(target / "manifest.json", metadata)
        raise
    return metadata


def load_features(reference):
    directory = store.contained(store.WORKSPACE / "placement-event-datasets", reference)
    meta = store.read_json(directory / "manifest.json", {})
    if meta.get("schema") != DATA_SCHEMA or meta.get("status") != "complete":
        raise ValueError("Complete verified placement feature dataset required")
    result = {}
    for split in ("train", "validation", "test"):
        path = directory / f"{split}.npz"
        if store.sha256(path) != meta["splits"][split]["sha256"]:
            raise ValueError("Placement feature integrity failure")
        with np.load(path, allow_pickle=False) as archive:
            result[split] = {k: archive[k] for k in archive.files}
        arrays = result[split]
        if (len(arrays["target"]) != meta["splits"][split]["rows"]
                or arrays["joint"].shape != (len(arrays["target"]), meta["hidden"] + 32)
                or not np.isfinite(arrays["joint"]).all()
                or not np.all((arrays["target"] >= 0) & (arrays["target"] < 576))
                or not np.all((arrays["card"] >= 0) & (arrays["card"] < len(meta["cards"])))):
            raise ValueError("Invalid placement feature arrays")
    return meta, result


@torch.inference_mode()
def predictions(model, data, device):
    model.eval()
    return np.concatenate([model(torch.as_tensor(data["joint"][s:s + 1024], device=device)).log_softmax(-1).cpu().numpy()
                           for s in range(0, len(data["joint"]), 1024)])


def metrics(logp, data, cards):
    targets, prediction = data["target"], logp.argmax(-1)
    distance = np.hypot(prediction % 18 - targets % 18, prediction // 18 - targets // 18)
    top = np.argpartition(logp, -5, axis=-1)[:, -5:]
    values = {"cross_entropy": -logp[np.arange(len(targets)), targets],
              "exact_tile": prediction == targets, "within_2_tiles": distance <= 2,
              "distance_tiles": distance, "top5_tile": (top == targets[:, None]).any(-1)}
    by_card = {}
    for i, card in enumerate(cards):
        index = data["card"] == i
        if index.any():
            by_card[card] = {"rows": int(index.sum()), **{k: float(v[index].mean()) for k, v in values.items()}}
    return {"rows": len(targets), "by_card": by_card,
            **{k: float(v.mean()) for k, v in values.items()},
            "macro_card_cross_entropy": float(np.mean([r["cross_entropy"] for r in by_card.values()])),
            "scope": "Placement given the expert's card; no card-choice or live-win claim."}


def blend_scores(baseline, specialist, weights):
    # Probability mixture preserves the parent's distribution when a card has no validated gain.
    weights = np.asarray(weights)[:, None]
    return np.logaddexp(baseline + np.log(np.maximum(1 - weights, 1e-30)),
                        specialist + np.log(np.maximum(weights, 1e-30))).astype(np.float32)


def calibrate(baseline, candidate, data, cards, min_rows=50):
    weights = {}
    for i, card in enumerate(cards):
        subset = {k: v[data["card"] == i] for k, v in data.items()}
        parent = baseline[data["card"] == i]
        other = candidate[data["card"] == i]
        weight = 0.
        if len(parent) >= min_rows:
            initial = metrics(parent, subset, cards)
            best = initial["cross_entropy"]
            for option in (.25, .5, .75, 1.):
                mixed = blend_scores(parent, other, np.full(len(parent), option))
                measured = metrics(mixed, subset, cards)
                if (measured["cross_entropy"] < best - .005
                        and measured["distance_tiles"] <= initial["distance_tiles"] + .1):
                    best, weight = measured["cross_entropy"], option
        weights[card] = weight
    return weights


@dataclass
class Config:
    dataset: str
    steps: int = 5000
    batch_size: int = 512
    evaluate_every: int = 250
    patience: int = 6
    learning_rate: float = .0001
    seed: int = 73
    device: str = "cuda:0"

    def validate(self):
        if (not 1 <= self.steps <= 100000 or not 1 <= self.batch_size <= 4096
                or not 1 <= self.evaluate_every <= self.steps or not 1 <= self.patience <= 100
                or not 0 < self.learning_rate <= .01 or not 0 <= self.seed < 1000000):
            raise ValueError("Invalid specialist training configuration")
        if self.device not in ("cpu", "cuda:0") or self.device == "cuda:0" and not torch.cuda.is_available():
            raise ValueError("Training device unavailable")


def train(config, progress=lambda **p: None):
    config.validate()
    meta, data = load_features(config.dataset)
    reference = meta["replay_reference"].removeprefix("all/")
    if store.sha256(checkpoint_path(reference)) != meta["replay_sha256"]:
        raise ValueError("Frozen encoder changed after feature extraction")
    parent, _ = load_checkpoint(reference, "cpu")
    original = copy.deepcopy(parent.tile).to(config.device).eval()
    model = copy.deepcopy(original)
    del parent
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=.01)
    directory = store.WORKSPACE / "placement-runs" / store.identifier("ultimate-position")
    directory.mkdir(parents=True)
    dataset_hash = store.sha256(store.WORKSPACE / "placement-event-datasets" / config.dataset / "manifest.json")
    validation_parent = predictions(original, data["validation"], config.device)
    baseline = metrics(validation_parent, data["validation"], meta["cards"])
    run = {"id": directory.name, "schema": SCHEMA, "status": "running", "created_at": store.utc(),
           "config": asdict(config), "dataset_sha256": dataset_hash, "replay_reference": meta["replay_reference"],
           "replay_sha256": meta["replay_sha256"], "cards": meta["cards"], "dataset": meta["splits"],
           "baseline_validation": baseline, "best_validation": baseline, "best_step": 0,
           "history": [], "live_promoted": False, "neural_board_features": False, "live_win_rate": None,
           "selection": "Macro per-card placement NLL on inherited validation split; test never selects checkpoint.",
           "limitations": [meta["scope"], meta["test_note"],
                           "Current cards across diverse decks; not exact-deck human board training."]}
    best, plateau, best_state = baseline["macro_card_cross_entropy"], 0, copy.deepcopy(model.state_dict())
    store.atomic_json(directory / "run.json", run)
    started = time.monotonic()
    populations = [np.flatnonzero(data["train"]["card"] == i) for i in range(len(meta["cards"]))]
    populations = [p for p in populations if len(p)]
    try:
        for step in range(1, config.steps + 1):
            model.train()
            indices = np.array([rng.choice(populations[i]) for i in rng.integers(len(populations), size=config.batch_size)])
            x = torch.as_tensor(data["train"]["joint"][indices], device=config.device)
            target = torch.as_tensor(data["train"]["target"][indices], device=config.device)
            logits = model(x)
            loss = F.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite placement loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step % config.evaluate_every and step != config.steps:
                continue
            measured = metrics(predictions(model, data["validation"], config.device),
                               data["validation"], meta["cards"])
            value = measured["macro_card_cross_entropy"]
            plateau += 1
            if value < best - .001:
                best, plateau = value, 0
                best_state = copy.deepcopy(model.state_dict())
                run.update(best_step=step, best_validation=measured)
            point = {"step": step, "loss": float(loss.detach()), "macro_placement_nll": value}
            run["history"].append(point)
            run.update(step=step, elapsed_seconds=time.monotonic() - started)
            store.atomic_json(directory / "run.json", run)
            progress(**point)
            if plateau >= config.patience:
                break
        model.load_state_dict(best_state)
        validation_candidate = predictions(model, data["validation"], config.device)
        weights = calibrate(validation_parent, validation_candidate, data["validation"], meta["cards"])
        supported = sorted(c for c, weight in weights.items()
                           if weight > 0 and meta["splits"]["train"]["by_card"].get(c, 0) >= 100)
        weights = {c: w if c in supported else 0. for c, w in weights.items()}
        run.update(blend_weights=weights, supported_cards=supported, selection_frozen_at=store.utc())
        checkpoint = {"schema": SCHEMA, "hidden": meta["hidden"], "cards": meta["cards"],
                      "replay_reference": meta["replay_reference"], "replay_sha256": meta["replay_sha256"],
                      "dataset_sha256": dataset_hash, "blend_weights": weights, "supported_cards": supported,
                      "step": run["best_step"], "model": {k: v.cpu() for k, v in model.state_dict().items()}}
        save_checkpoint(directory / "best.pt", checkpoint)
        store.atomic_json(directory / "run.json", run)
        test_parent = predictions(original, data["test"], config.device)
        test_candidate = predictions(model, data["test"], config.device)
        test_weights = [weights[meta["cards"][i]] for i in data["test"]["card"]]
        mixed = blend_scores(test_parent, test_candidate, test_weights)
        run.update(baseline_test=metrics(test_parent, data["test"], meta["cards"]),
                   specialist_test=metrics(test_candidate, data["test"], meta["cards"]),
                   tandem_test=metrics(mixed, data["test"], meta["cards"]), status="completed",
                   stop_reason="validation_patience" if step < config.steps else "step_cap",
                   checkpoint=directory.name + "/best.pt", checkpoint_sha256=store.sha256(directory / "best.pt"),
                   completed_at=store.utc(), elapsed_seconds=time.monotonic() - started)
        if store.sha256(checkpoint_path(reference)) != meta["replay_sha256"]:
            raise ValueError("Parent checkpoint changed during specialist training")
        run["parent_unchanged"] = True
    except BaseException as exc:
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        store.atomic_json(directory / "run.json", run)
    return run


class EventPlacementPredictor:
    uses_replay_context = True
    neural_board_features = False

    def __init__(self, reference, checkpoint, run):
        if (checkpoint.get("schema") != SCHEMA or checkpoint.get("dataset_sha256") != run.get("dataset_sha256")
                or checkpoint.get("replay_sha256") != run.get("replay_sha256")):
            raise ValueError("Placement specialist contract mismatch")
        self.model = tile_head(checkpoint["hidden"]).eval()
        self.model.load_state_dict(checkpoint["model"])
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError("Nonfinite specialist weights")
        self.supported = set(checkpoint["supported_cards"])
        self.weights = checkpoint["blend_weights"]
        self.parent_reference, self.parent_hash = checkpoint["replay_reference"], checkpoint["replay_sha256"]
        self.reference, self.digest = reference, run["checkpoint_sha256"]
        self.cards = checkpoint["cards"]

    @torch.inference_mode()
    def scores(self, observation, profile, card, anchor, *, replay_context=None):
        if card not in self.supported:
            raise ValueError("No validated placement gain for this card; preserve baseline")
        if not replay_context or replay_context.get("parent_sha256") != self.parent_hash:
            raise ValueError("Placement specialist requires its exact frozen parent encoder")
        if replay_context.get("observation") is not observation:
            raise ValueError("Placement context belongs to a different observation")
        slot = sorted(profile.deck).index(card)
        state, deck = replay_context["state"], replay_context["deck"]
        x = torch.cat((state, deck[:, slot]), -1)
        specialist = self.model(x).log_softmax(-1).numpy()
        prior = replay_context["tile_logp"][:, slot].numpy()
        return blend_scores(prior, specialist, [self.weights[card]])[0]


def verify_archived(profile, reference, replay_reference, limit=100):
    """Input-free integration test, not a live match or a new expert evaluation."""
    from royale.live_policy import AllDeckPreview, visible_mask
    from royale.vision import Profile
    profile = Profile.model_validate(profile)
    model = AllDeckPreview(replay_reference.removeprefix("all/"))
    samples, fallbacks, timings = [], Counter(), {m: [] for m in ("baseline", "shadow", "hybrid")}
    profile.placement_checkpoint = reference
    directories = sorted((store.WORKSPACE / "sessions").glob("session-*"), reverse=True)
    for directory in directories:
        for path in sorted((directory / "observations").glob("*-before.json")):
            record = store.read_json(path)
            obs = record["observation"]
            if (not obs.get("valid") or not obs.get("board_ready")
                    or not (obs.get("clock") or {}).get("valid")
                    or not set(obs.get("hand", [])) <= set(profile.deck)):
                continue
            obs = {k: v for k, v in obs.items() if k != "captured"}
            # Archived monotonic timestamps are not live. Use fixed, explicit timing for this check.
            obs.update(observation_age_seconds=.1, input_delay_seconds=.12, live_spell_timing=True)
            decisions = {}
            for mode in timings:
                profile.placement_mode = mode
                start = time.perf_counter()
                decisions[mode] = model.predict(obs, profile)
                timings[mode].append((time.perf_counter() - start) * 1000)
            baseline, shadow, hybrid = (decisions[m] for m in timings)
            if shadow["action_id"] != baseline["action_id"]:
                raise ValueError("Shadow changed the baseline action")
            mask = visible_mask(obs, profile)
            if not mask[hybrid["action_id"]] or hybrid["card"] not in (baseline["card"], None):
                raise ValueError("Tandem changed card identity or selected an illegal tile")
            if any(d["execution_permitted"] for d in decisions.values()):
                raise ValueError("Archived verification must never permit input")
            detail = hybrid["placement_trace"].get("ranker", {})
            if detail.get("fallback"):
                fallbacks[detail["fallback"]] += 1
            samples.append({"source": str(path), "baseline": baseline["action"], "hybrid": hybrid["action"],
                            "changed": baseline["action_id"] != hybrid["action_id"], "ranker": detail})
            if len(samples) >= limit:
                break
        if len(samples) >= limit:
            break
    return {"status": "pass" if samples else "no_matching_archived_frames", "samples": len(samples),
            "replay_reference": replay_reference, "placement_checkpoint": reference,
            "changed_tiles": sum(s["changed"] for s in samples), "fallbacks": dict(fallbacks),
            "latency_ms": {m: {"median": float(np.median(t)), "p95": float(np.percentile(t, 95))}
                           for m, t in timings.items() if t}, "cases": samples,
            "scope": "Input-free archived observations with fixed age/delay. No tactical quality or live outcome claim.",
            "live_win_rate": None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--dataset", required=True)
    prepare_parser.add_argument("--replay", required=True)
    prepare_parser.add_argument("--profile", type=Path, required=True)
    prepare_parser.add_argument("--train-rows", type=int, default=80000)
    prepare_parser.add_argument("--heldout-rows", type=int, default=16000)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--dataset", required=True)
    train_parser.add_argument("--steps", type=int, default=5000)
    train_parser.add_argument("--evaluate-every", type=int, default=250)
    verify_parser = commands.add_parser("verify-archived")
    verify_parser.add_argument("--profile", type=Path, required=True)
    verify_parser.add_argument("--replay", required=True)
    verify_parser.add_argument("--checkpoint", required=True)
    verify_parser.add_argument("--output", type=Path, required=True)
    for command in (prepare_parser, train_parser):
        command.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; preserve earlier evidence")
    progress = lambda **p: print(json.dumps(p), flush=True)
    if args.command == "prepare":
        profile = store.read_json(args.profile)
        result = prepare(args.dataset, args.replay, profile["deck"], train_rows=args.train_rows,
                         heldout_rows=args.heldout_rows, device=args.device, progress=progress)
    elif args.command == "train":
        result = train(Config(args.dataset, steps=args.steps, evaluate_every=args.evaluate_every,
                              device=args.device), progress=progress)
    else:
        result = verify_archived(store.read_json(args.profile), args.checkpoint, args.replay)
    store.atomic_json(args.output, result)
    progress(stage="complete", id=result.get("id"), status=result["status"])


if __name__ == "__main__":
    main()
