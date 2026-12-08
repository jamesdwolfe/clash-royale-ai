"""Catalog-wide tactical distillation with deck-disjoint validation and preserved parent weights."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from royale import store
from royale.anydeck_data import prepare
from royale.anydeck_model import AnyDeckPolicy, RULES_HASH, SCHEMA, VOCABULARY, expand_starter
from royale.competitive_policy import load_model
from royale.learning import save_checkpoint
from royale.multideck_learning import balanced_loss, choose, summarize
from royale.position_experiments import visible_progress
from royale.simulator import DECK


@dataclass
class Config:
    initialize: str
    steps: int = 100000
    batch_size: int = 256
    train_decks: int = 512
    holdout_decks: int = 64
    scenes_per_deck: int = 32
    evaluate_every: int = 1000
    patience: int = 12
    min_delta: float = .001
    learning_rate: float = .0001
    seed: int = 71
    device: str = "cuda:0"

    def validate(self):
        for name in ("steps", "batch_size", "train_decks", "holdout_decks", "scenes_per_deck",
                     "evaluate_every", "patience", "seed"):
            if type(getattr(self, name)) is not int:
                raise ValueError("Training counts must be integers")
        if (not 1 <= self.steps <= 1000000 or not 8 <= self.batch_size <= 1024
                or not 64 <= self.train_decks <= 4096 or not 2 <= self.holdout_decks <= 256
                or not 8 <= self.scenes_per_deck <= 128 or not 1 <= self.evaluate_every <= 10000
                or not 1 <= self.patience <= 1000 or not 0 <= self.seed < 100000
                or self.train_decks * self.scenes_per_deck >= 1000000
                or not 0 < self.learning_rate <= .001 or not 0 <= self.min_delta <= 1):
            raise ValueError("Invalid any-deck training configuration")
        if self.device not in ("cpu", "cuda:0") or self.device == "cuda:0" and not torch.cuda.is_available():
            raise ValueError("Requested training device unavailable")


def batch(data, indices, device):
    return {k: torch.as_tensor(v[indices], device=device)[:, None] for k, v in data.items()}


@torch.inference_mode()
def evaluate(model, data, device):
    model.eval()
    losses, predictions, tiles = [], [], []
    for start in range(0, len(data["action"]), 256):
        x = batch(data, slice(start, start + 256), device)
        scores = model(x)[0][:, 0]
        target = x["action"][:, 0]
        losses.extend(F.nll_loss(scores, target, reduction="none").cpu().tolist())
        predictions.extend(choose(scores).cpu().tolist())
        slot = ((target - 2).clamp_min(0) // 576)
        tiles.extend(scores[:, 2:].reshape(-1, 8, 576)[
            torch.arange(len(slot), device=device), slot].argmax(-1).cpu().tolist())
    labels, predicted = data["action"], np.asarray(predictions)
    metrics = summarize(labels, predicted)
    metrics["balanced_cross_entropy"] = balanced_loss(np.asarray(losses), labels)
    metrics["cross_entropy"] = float(np.mean(losses))
    plays = labels >= 2
    if plays.any():
        true, guess = (labels[plays] - 2) % 576, np.asarray(tiles)[plays]
        error = np.hypot(true % 18 - guess % 18, true // 18 - guess // 18)
        metrics["recorded_card_tile_error"] = float(error.mean())
        metrics["recorded_card_within_2_tiles"] = float(np.mean(error <= 2))
    metrics["illegal_action_rate"] = float(np.mean(~data["legal"][np.arange(len(labels)), predicted]))
    metrics["scope"] = "Agreement with synthetic tactical teacher, not gameplay strength or human expertise"
    return metrics


def train(config, anchors, output, *, progress=visible_progress):
    config.validate()
    output = Path(output)
    if output.exists():
        raise ValueError("Report already exists; preserve prior evidence")
    torch.set_num_threads(4)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    parent, checkpoint = load_model(config.initialize, config.device)
    model = parent if checkpoint["schema"] == SCHEMA else expand_starter(parent)
    if not isinstance(model, AnyDeckPolicy):
        raise ValueError("Initialization did not produce an any-deck model")
    parent_path = store.contained(store.WORKSPACE / "competitive-runs", config.initialize)
    parent_hash = store.sha256(parent_path)
    # No trajectory/outcome labels exist in static tactical scenes.
    for name in ("outcome", "future_board", "action_encoder"):
        getattr(model, name).requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config.learning_rate)
    directory = store.WORKSPACE / "competitive-runs" / store.identifier("anydeck-board")
    directory.mkdir(parents=True)
    run = {"id": directory.name, "status": "running", "created_at": store.utc(), "schema": SCHEMA,
           "config": asdict(config), "rules_hash": RULES_HASH, "initialization": config.initialize,
           "parent_sha256": parent_hash, "history": [], "live_compatible": False, "step": 0,
           "live_win_rate": None, "supervision": "Synthetic tactical-scene distillation, not new outcome RL",
           "limitations": ["Special card, evolution and Hero mechanics not simulated",
                           "Static scenes do not establish temporal reasoning or win-rate gains",
                           "Catalog input coverage is distinct from supervised action coverage"],
           "source_sha256": {n: store.sha256(Path(__file__).parent / n) for n in (
               "anydeck_model.py", "anydeck_data.py", "anydeck_training.py", "board_tactics.py",
               "cards.py", "competitive_policy.py", "competitive_model.py")}}
    started = time.perf_counter()
    best, best_step, plateau, reference = float("inf"), 0, 0, float("inf")

    def persist():
        run.update(elapsed_seconds=time.perf_counter() - started,
                   best_step=best_step, best_validation_loss=best if np.isfinite(best) else None)
        store.atomic_json(directory / "run.json", run)
        store.atomic_json(output, run)

    def emit(**point):
        run["last_progress"] = point
        persist()
        progress(run_id=directory.name, **point)

    def save(name):
        save_checkpoint(directory / name, {
            "schema": SCHEMA, "rules_hash": RULES_HASH, "vocabulary": VOCABULARY, "context_features": 80,
            "hidden": model.hidden_size, "model": model.state_dict(), "step": run["step"],
            "live_compatible": False, "initialization": config.initialize, "parent_sha256": parent_hash,
            "supervision": run["supervision"], "value_training": "not supervised by these static scenes",
            "config": asdict(config), "optimizer": optimizer.state_dict(),
            "dataset_sha256": store.sha256(directory / "dataset.json")})

    persist()
    try:
        data, audit = prepare(directory, anchors, train_decks=config.train_decks,
                              holdout_decks=config.holdout_decks, scenes_per_deck=config.scenes_per_deck,
                              seed=config.seed, progress=emit)
        run["dataset"] = {s: {k: v for k, v in a.items() if k != "deck_lists"} for s, a in audit.items()}
        run["selection"] = "Mean balanced CE on unseen-deck validation and known-anchor/new-position validation"

        def validation():
            unseen = evaluate(model, data["validation"], config.device)
            anchor = evaluate(model, data["anchor_validation"], config.device)
            loss = (unseen["balanced_cross_entropy"] + anchor["balanced_cross_entropy"]) / 2
            if not np.isfinite(loss):
                raise ValueError("Nonfinite validation")
            return loss, unseen, anchor

        best, unseen, anchor = validation()
        reference = best
        run["initial_validation"] = {"unseen_decks": unseen, "anchor_decks": anchor}
        save("best.pt")
        emit(stage="initial_validation", validation=unseen, anchor_validation=anchor)
        train_data = data["train"]
        waits, plays = (np.flatnonzero(train_data["action"] == 0), np.flatnonzero(train_data["action"] >= 2))
        if not len(waits) or not len(plays):
            raise ValueError("Need both WAIT and play tactical supervision")
        for step in range(1, config.steps + 1):
            model.train()
            indices = np.concatenate((rng.choice(waits, config.batch_size // 2),
                                      rng.choice(plays, config.batch_size - config.batch_size // 2)))
            x = batch(train_data, indices, config.device)
            scores = model(x)[0][:, 0]
            labels = x["action"][:, 0]
            loss = F.nll_loss(scores, labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite tactical training loss")
            warmup = min(500, config.steps)
            lr = float(config.learning_rate * min(1., step / warmup) * (.1 + .9 * .5 * (
                1 + np.cos(np.pi * step / config.steps))))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            run["step"] = step
            if step % 100 == 0:
                emit(stage="training", step=step, total=config.steps, loss=float(loss.detach()))
            if step % config.evaluate_every == 0 or step == config.steps:
                current, unseen, anchor = validation()
                improved = current < best
                if improved:
                    best, best_step = current, step
                    save("best.pt")
                if improved and best < reference - config.min_delta:
                    reference, plateau = best, 0
                else:
                    plateau += 1
                point = {"step": step, "selection_loss": current, "validation": unseen,
                         "anchor_validation": anchor, "accepted_as_best": improved,
                         "checks_without_improvement": plateau}
                run["history"].append(point)
                save("latest.pt")
                emit(stage="validation", **point)
                if plateau >= config.patience and step < config.steps:
                    run["stop_reason"] = "validation_plateau"
                    break
        run["selection_frozen_at"] = store.utc()
        persist()
        best_checkpoint = torch.load(directory / "best.pt", map_location=config.device, weights_only=True)
        model.load_state_dict(best_checkpoint["model"])
        run["test"] = evaluate(model, data["test"], config.device)
        run["anchor_test"] = evaluate(model, data["anchor_test"], config.device)
        run["parent_unchanged"] = store.sha256(parent_path) == parent_hash
        if not run["parent_unchanged"]:
            raise ValueError("Parent checkpoint changed")
        run.update(status="completed", finished_at=store.utc(), selected_checkpoint=directory.name + "/best.pt",
                   stop_reason=run.get("stop_reason", "step_limit"))
        emit(stage="complete", validation=run["test"], anchor_validation=run["anchor_test"])
        return run
    except BaseException as exc:
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        persist()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", required=True)
    parser.add_argument("--profile", default="mumu-starter-900x1600")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", help="Optionally create new combined bundles after successful training")
    args = parser.parse_args(argv)
    from royale.vision import Profile
    profile = Profile(**store.read_json(store.contained(
        store.WORKSPACE / "profiles", args.profile) / "profile.json"))
    print("ANY-DECK BOARD TRAINING: synthetic tactical lessons, not real-game outcomes.", flush=True)
    run = train(Config(args.initialize, steps=args.steps, device=args.device),
                [list(DECK), profile.deck], args.output)
    if args.replay:
        from royale.combined_policy import CombinedPolicy, create_bundle
        output = args.output.with_name("ANYDECK_MODEL_SELECTION.json")
        if output.exists():
            raise ValueError("Any-deck selection file already exists; prior evidence retained")
        bundles = {mode: create_bundle(args.replay, run["selected_checkpoint"], mode=mode)
                   for mode in ("shadow", "combined")}
        for bundle in bundles.values():
            CombinedPolicy(bundle["reference"]).validate_profile(profile)
        store.atomic_json(output, {"created_at": store.utc(), "default_mode": "shadow",
                                   "live_promoted": False, "references": {k: b["reference"] for k, b in bundles.items()},
                                   "profile": args.profile, "profile_compatible": True})
        print("Any-deck combination ready; selection file: " + str(output), flush=True)


if __name__ == "__main__":
    main()
