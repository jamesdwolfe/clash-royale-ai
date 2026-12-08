"""Visible, separately reported replay and full-board research training campaigns."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

from royale import store


def visible_progress(**point):
    stage = point.get("stage", "validation" if point.get("evaluated") else "iteration")
    simple = {k: point[k] for k in ("run_id", "iteration", "step", "total", "game", "games", "name",
                                   "loss", "outcome", "best_validation_loss", "observation_mode")
              if k in point}
    print(f"[{time.strftime('%H:%M:%S')}] {stage}: {json.dumps(simple)}", flush=True)
    for key in ("validation", "robust_validation"):
        metrics = point.get(key)
        if not metrics:
            continue
        keys = ("balanced_cross_entropy", "card_accuracy_on_plays", "play_precision", "play_recall",
                "placement", "play_brier_score", "by_context", "games", "wins", "draws", "losses",
                "win_rate", "score", "strong_opponent_score", "wilson_95", "diagnostics")
        print(key + ": " + json.dumps({k: metrics[k] for k in keys if k in metrics}, indent=2), flush=True)


def new_report(output, track, protocol):
    output = Path(output)
    if output.exists():
        raise ValueError("Report already exists; choose a new path to preserve previous evidence")
    report = {"created_at": store.utc(), "status": "running", "track": track, "protocol": protocol,
              "live_promoted": False, "live_win_rate": None,
              "source_sha256": {name: store.sha256(Path(__file__).parent / name) for name in (
                  "spatial.py", "multideck_learning.py", "competitive_model.py", "competitive_policy.py",
                  "competitive_learning.py", "decision_metrics.py", "position_experiments.py")}}
    store.atomic_json(output, report)
    return output, report


def reporter(output, report, progress):
    def emit(**point):
        # Full histories remain in each run.json; this file provides a small current-status record.
        report["last_progress"] = point
        report["updated_at"] = store.utc()
        if point.get("run_id"):
            report["active_run"] = point["run_id"]
        store.atomic_json(output, report)
        progress(**point)
    return emit


def run_replay(dataset_id, initialize, output, *, pilot_steps=10000, steps=800000,
               batch_size=512, evaluation_rows=100000, test_rows=100000,
               device="cuda:0", seed=57, progress=visible_progress):
    from royale.multideck_data import dataset_dir, load_manifest
    from royale.multideck_learning import (Config, checkpoint_path, evaluation_data, load_checkpoint,
                                           score, train, validate_initialization)
    manifest = load_manifest(dataset_id)
    if manifest.get("selection", {}).get("processor") != "ultimate-champion-winners-v1":
        raise ValueError("Use the strict Ultimate Champion winner-only dataset")
    model, parent = load_checkpoint(initialize, "cpu")
    del model
    if parent["config"]["dataset_id"] != dataset_id or parent["config"].get("spatial_placement", False):
        raise ValueError("Matched pilots need the unchanged, non-spatial winner-only parent")
    base = Config(dataset_id=dataset_id, initialize=initialize, steps=pilot_steps, batch_size=batch_size,
                  hidden=parent["config"]["hidden"], device=device, seed=seed, learning_rate=.00002,
                  mirror_probability=.5, lr_schedule="cosine", warmup_steps=500, card_loss_weight=.25,
                  evaluation_rows=evaluation_rows, evaluate_every=min(2500, pilot_steps))
    for config in (base, replace(base, spatial_placement=True), replace(base, steps=steps)):
        config.validate()
        validate_initialization(config, manifest, parent)
    if not 1 <= test_rows <= 1000000:
        raise ValueError("Invalid test rows")
    original_hash = store.sha256(checkpoint_path(initialize))
    output, report = new_report(output, "ultimate_champion_replay", {
        "base_config": asdict(base), "pilot_steps_each": pilot_steps, "long_steps_cap": steps,
        "dataset_manifest_sha256": store.sha256(dataset_dir(dataset_id) / "manifest.json"),
        "parent_sha256": original_hash, "test_rows": test_rows,
        "selection": "Balanced validation cross-entropy only; all test results computed after selection freezes",
        "stopping": {"patience": 8, "minimum_cumulative_gain": .001, "evaluate_every": min(10000, steps)},
        "data": "Only Ultimate Champion winning perspectives; causal deployments are not moving-unit states",
        "comparison": "Matched pilot steps and sample seeds, not equal wall time or FLOPs",
        "test_note": "Previously used held-out replay split; not a new independent win-rate benchmark",
    })
    emit = reporter(output, report, progress)
    report["pilots"] = []
    try:
        for spatial in (False, True):
            name = "spatial_deployments" if spatial else "ordinary_continuation"
            emit(stage="pilot_start", name=name)
            run = train(replace(base, spatial_placement=spatial), progress=emit, heartbeat=emit)
            report["pilots"].append({k: run[k] for k in (
                "id", "config", "best_validation_loss", "best_step", "step", "status")})
            report["pilots"][-1]["name"] = name
            store.atomic_json(output, report)
        pilot = min(report["pilots"], key=lambda r: r["best_validation_loss"])
        report.update(selected_pilot=pilot["name"], pilot_selection_frozen_at=store.utc())
        emit(stage="long_run_start", name=pilot["name"])
        settings = {**pilot["config"], "initialize": pilot["id"] + "/best.pt", "steps": steps,
                    "seed": seed + 1, "evaluate_every": min(10000, steps),
                    "early_stopping_patience": 8, "early_stopping_min_delta": .001}
        extended = train(Config(**settings), progress=emit, heartbeat=emit)
        report.update(extended={k: extended[k] for k in (
            "id", "config", "best_validation_loss", "best_step", "step", "status", "stop_reason")},
            selected_checkpoint=extended["id"] + "/best.pt", selection_frozen_at=store.utc())
        store.atomic_json(output, report)
        test, sample = evaluation_data(dataset_dir(dataset_id), manifest["splits"]["test"]["shards"],
                                       test_rows, 9137)
        report.update(test_sample=sample, evaluations={})
        references = [("previous_model", initialize),
                      *[(p["name"], p["id"] + "/best.pt") for p in report["pilots"]],
                      ("extended", report["selected_checkpoint"])]
        for name, reference in references:
            model, _ = load_checkpoint(reference, device)
            report["evaluations"][name] = {"checkpoint": reference, "metrics": score(model, test, device),
                                           "sha256": store.sha256(checkpoint_path(reference))}
            del model
            emit(stage="test_evaluated", name=name, validation=report["evaluations"][name]["metrics"])
        if store.sha256(checkpoint_path(initialize)) != original_hash:
            raise ValueError("Parent checkpoint changed during training")
        report.update(status="completed", finished_at=store.utc(), parent_checkpoint_unchanged=True)
        emit(stage="complete", name=report["selected_checkpoint"])
        return report
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        store.atomic_json(output, report)
        raise


def run_board(output, *, config=None, progress=visible_progress):
    from royale.competitive_learning import Config, train
    from royale.competitive_policy import SPATIAL_SCHEMA
    config = config or Config(
        architecture=SPATIAL_SCHEMA, hidden=128, device="cuda:0", seed=57,
        iterations=150, games_per_iteration=16, rollout_batch_size=8,
        evaluation_games=40, evaluate_every=10, warmup_games=64, warmup_steps=2000,
        learning_rate=.0001, tactical_defense="capability",
        early_stopping_patience=6, early_stopping_min_iterations=80)
    config.validate()
    output, report = new_report(output, "full_board_simulation", {
        "config": asdict(config), "training_game_cap": config.iterations * config.games_per_iteration,
        "data": "Approximate starter-deck simulator only; not Ultimate Champion or reviewed human boards",
        "selection": "Fixed clean/noisy strong-opponent outcomes, then overall score and tower HP margin",
        "reward": "Terminal simulated outcome; diagnostics do not invent dense win rewards",
        "initial_comparison": "Untrained starting policy, not a claim against the existing live replay model",
    })
    emit = reporter(output, report, progress)
    try:
        run = train(config, progress=emit)
        report.update(status="completed", run_id=run["id"], selected_checkpoint=run["id"] + "/best.pt",
                      best_step=run["best_step"], completed_iterations=run["step"],
                      stop_reason=run["stop_reason"], test=run["test"],
                      robust_test=run.get("robust_test"), finished_at=store.utc())
        emit(stage="complete", name=report["selected_checkpoint"],
             validation=run["test"], robust_validation=run.get("robust_test"))
        return report
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        store.atomic_json(output, report)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=("replay", "board"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--initialize")
    args = parser.parse_args(argv)
    print("Research training. No live model will be replaced. Ctrl+C stops this visible process.", flush=True)
    print("Full metrics and checkpoints are saved as training proceeds.", flush=True)
    if args.track == "replay":
        if not args.dataset or not args.initialize:
            parser.error("Replay training needs --dataset and --initialize")
        result = run_replay(args.dataset, args.initialize, args.output)
    else:
        result = run_board(args.output)
    print(f"Finished: {result['status']}. Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
