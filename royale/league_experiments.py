"""Matched Ultimate-only versus 70/30 Ultimate/Royal winner continuations."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from royale import store
from royale.league_mixture import combine_validation
from royale.multideck_data import dataset_dir, load_manifest
from royale.multideck_learning import (Config, checkpoint_path, evaluation_data, load_checkpoint,
                                      score, train, validate_initialization)
from royale.ultimate_winners import prepare_winners


def recommend(runs, minimum_gain=.002):
    """Require a repeatable mixture advantage; neither recipe is auto-deployed."""
    by_seed = {}
    for run in runs:
        by_seed.setdefault(run["config"]["seed"], {})[run["name"]] = run
    gains = [pair["ultimate_only"]["best_validation_loss"]
             - pair["mixed_70_30"]["best_validation_loss"] for pair in by_seed.values()]
    mean_gain = float(np.mean(gains))
    wins = sum(gain > 0 for gain in gains)
    mixture_wins = mean_gain > minimum_gain and wins > len(gains) / 2
    recipe = "mixed_70_30" if mixture_wins else "ultimate_only"
    chosen = min((r for r in runs if r["name"] == recipe), key=lambda r: r["best_validation_loss"])
    improvement = chosen["initial_validation"]["league_balanced_cross_entropy"] - chosen["best_validation_loss"]
    return {
        "recipe": recipe if improvement > minimum_gain else "unchanged_champion",
        "checkpoint": (chosen["id"] + "/best.pt" if improvement > minimum_gain
                       else chosen["config"]["initialize"]),
        "paired_mixture_gains": gains, "mean_mixture_gain": mean_gain,
        "seeds_favoring_mixture": wins, "minimum_mean_gain": minimum_gain,
        "note": "Validation recommendation only; no live win-rate or deployment claim.",
    }


def run_experiments(parent_id, dataset_id, initialize, output, *, royal_dataset_id=None,
                    steps=50000, batch_size=500, seeds=(61, 62, 63), device="cuda:0",
                    evaluation_rows=100000, test_rows=100000, progress=print):
    output = Path(output)
    if output.exists():
        raise ValueError("Report already exists; preserve previous experiment evidence")
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or not 0 <= seed < 2**31 for seed in seeds)
            or type(test_rows) is not int or not 1 <= test_rows <= 1000000):
        raise ValueError("Invalid experiment seeds or test rows")
    manifest = load_manifest(dataset_id)
    parent_manifest = load_manifest(parent_id)
    lineage = manifest.get("parent_dataset", {})
    if (lineage.get("id") != parent_id or manifest.get("selection", {}).get("quality_tier") != 3
            or lineage.get("sha256") != store.sha256(dataset_dir(parent_id) / "manifest.json")):
        raise ValueError("Ultimate dataset must inherit the selected league-enriched parent")
    model, parent = load_checkpoint(initialize, "cpu")
    del model
    if (parent["config"]["dataset_id"] != dataset_id
            or parent.get("dataset_selection", {}).get("processor") != "ultimate-champion-winners-v1"):
        raise ValueError("Comparison must start from a strict Ultimate-only checkpoint")
    common = dict(dataset_id=dataset_id, initialize=initialize, steps=steps,
                  batch_size=batch_size, hidden=parent["config"]["hidden"],
                  spatial_placement=parent["config"].get("spatial_placement", False),
                  device=device, learning_rate=.00001, lr_schedule="cosine",
                  warmup_steps=min(500, max(0, steps - 1)), mirror_probability=.5,
                  card_loss_weight=.25, evaluation_rows=evaluation_rows,
                  evaluate_every=min(5000, steps), max_broad_regression=.005)
    for fraction in (0., .3):
        config = Config(**common, seed=seeds[0], royal_dataset_id=royal_dataset_id or "pending",
                        royal_fraction=fraction)
        config.validate()
        validate_initialization(config, manifest, parent)
    original_hash = store.sha256(checkpoint_path(initialize))
    settings_path = store.WORKSPACE / "policy-settings.json"
    settings_hash = store.sha256(settings_path) if settings_path.exists() else None
    report = {
        "created_at": store.utc(), "status": "preparing", "runs": [],
        "parent_checkpoint": initialize, "parent_checkpoint_sha256": original_hash,
        "live_promoted": False, "live_win_rate": None,
        "source_sha256": {name: store.sha256(Path(__file__).parent / name) for name in (
            "league_experiments.py", "league_mixture.py", "ultimate_winners.py",
            "multideck_learning.py", "multideck_data.py")},
        "protocol": {
            "steps_per_run": steps, "seeds": list(seeds), "runs": len(seeds) * 2,
            "training_mixture": {"ultimate": .7, "royal": .3},
            "validation_mixture": {"ultimate": .7, "royal": .3},
            "batch_size": batch_size, "common_settings": common,
            "checkpoint_selection": "70/30 weighted cohort-balanced validation CE; Ultimate regression <= 0.5%",
            "recipe_selection": "Mean paired mixture gain > 0.002 and majority of seeds favor mixture",
            "stopping": "Fixed equal update budgets; best checkpoint retained including step zero",
            "comparison": "Matched updates, examples and seeds; not identical rows or wall time",
            "test": "Both original battle-isolated cohorts; inspected only after all selection freezes",
            "test_rows_per_cohort": test_rows,
            "benchmark_note": "Ultimate test benchmark was previously used; not a new untouched benchmark.",
            "architecture": "Existing champion architecture; no Transformer or fabricated board state",
        },
        "datasets": {"ultimate": dataset_id, "parent": parent_manifest["id"]},
        "live_settings_sha256_at_start": settings_hash,
    }
    store.atomic_json(output, report)

    def emit(**point):
        compact = {k: point[k] for k in (
            "stage", "run_id", "step", "total", "loss", "elapsed_seconds", "best_validation_loss",
            "split", "shard", "total_shards", "battles", "name", "seed") if k in point}
        if "validation" in point:
            metrics = point["validation"]
            compact.update(validation_loss=metrics.get("league_balanced_cross_entropy"),
                           ultimate_loss=metrics["balanced_cross_entropy"],
                           royal_loss=metrics.get("royal_champion", {}).get("balanced_cross_entropy"))
        report.update(last_progress=compact, updated_at=store.utc())
        if point.get("run_id"):
            report["active_run"] = point["run_id"]
        store.atomic_json(output, report)
        progress(compact)

    try:
        emit(stage="protocol_saved")
        if royal_dataset_id is None:
            royal = prepare_winners(parent_id, emit, quality_tier=2)
            royal_dataset_id = royal["id"]
        else:
            royal = load_manifest(royal_dataset_id)
        report["datasets"]["royal"] = royal_dataset_id
        report["status"] = "running"
        report["dataset_manifest_sha256"] = {
            m["id"]: store.sha256(dataset_dir(m["id"]) / "manifest.json") for m in (manifest, royal)}
        for seed in seeds:
            # Start the requested candidate first; the same-seed control follows on the same GPU.
            for name, fraction in (("mixed_70_30", .3), ("ultimate_only", 0.)):
                config = Config(**common, seed=seed, royal_dataset_id=royal_dataset_id,
                                royal_fraction=fraction)
                report["active_candidate"] = {"name": name, "seed": seed, "config": asdict(config)}
                emit(stage="run_started", name=name, seed=seed)
                run = train(config, progress=emit, heartbeat=emit)
                summary = {k: run[k] for k in (
                    "id", "config", "status", "step", "best_step", "best_validation_loss",
                    "initial_validation", "selection_metric", "elapsed_seconds", "sampled_decisions",
                    "stop_reason", "validation_plan", "league_mixture")}
                report["runs"].append({"name": name, **summary})
                emit(stage="run_completed", run_id=run["id"], step=run["step"],
                     best_validation_loss=run["best_validation_loss"])
        report["recommendation"] = recommend(report["runs"])
        report["selected_checkpoint"] = report["recommendation"]["checkpoint"]
        report["selection_frozen_at"] = store.utc()
        report["status"] = "evaluating"
        emit(stage="selection_frozen")

        cohorts, plans = {}, {}
        for name, m in (("ultimate", manifest), ("royal", royal)):
            cohorts[name], plans[name] = evaluation_data(
                dataset_dir(m["id"]), m["splits"]["test"]["shards"], test_rows, 9137)
        report["test_samples"] = plans
        report["evaluations"] = {}
        references = [("unchanged_champion", initialize)] + [
            (f"{r['name']}_seed_{r['config']['seed']}", r["id"] + "/best.pt") for r in report["runs"]]
        for name, reference in references:
            model, _ = load_checkpoint(reference, device)
            metrics = {cohort: score(model, arrays, device, batch_size)
                       for cohort, arrays in cohorts.items()}
            report["evaluations"][name] = {
                "checkpoint": reference, "sha256": store.sha256(checkpoint_path(reference)),
                "metrics": metrics,
                "league_balanced_cross_entropy": combine_validation(
                    metrics["ultimate"], metrics["royal"], .3)["league_balanced_cross_entropy"],
            }
            del model
            emit(stage="test_evaluated", name=name)
        if store.sha256(checkpoint_path(initialize)) != original_hash:
            raise ValueError("Parent checkpoint changed during experiment")
        for dataset, digest in report["dataset_manifest_sha256"].items():
            if store.sha256(dataset_dir(dataset) / "manifest.json") != digest:
                raise ValueError("Dataset manifest changed during experiment")
        current_settings_hash = store.sha256(settings_path) if settings_path.exists() else None
        report.update(status="completed", finished_at=store.utc(), parent_checkpoint_unchanged=True,
                      live_settings_unchanged=current_settings_hash == settings_hash)
        emit(stage="complete")
        return report
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=str(exc), updated_at=store.utc())
        store.atomic_json(output, report)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", default="all-quality-20261208-042333-9b0197")
    parser.add_argument("--dataset", default="ultimate-winners-20261208-052933-9282ac")
    parser.add_argument("--initialize", default="all-bc-20261208-081758-800c88/best.pt")
    parser.add_argument("--royal-dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[61, 62, 63])
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args(argv)
    import json
    print("70/30 winner training comparison. Live model unchanged. Ctrl+C stops.", flush=True)
    run_experiments(args.parent, args.dataset, args.initialize, args.output,
                    royal_dataset_id=args.royal_dataset, steps=args.steps,
                    seeds=tuple(args.seeds), device=args.device,
                    progress=lambda point: print(json.dumps(point), flush=True))


if __name__ == "__main__":
    main()
