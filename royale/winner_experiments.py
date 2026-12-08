"""Validation-selected, matched-step capacity trials followed by longer winner-only training."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from royale import store
from royale.multideck_data import dataset_dir, load_manifest, root
from royale.multideck_learning import (Config, checkpoint_path, evaluation_data, load_checkpoint,
                                      score, train, validate_initialization)


def run_experiments(dataset_id, initialize, *, pilot_steps=10000, steps=200000,
                    batch_size=1024, seed=45, device="cuda:0", output=None,
                    evaluation_rows=50000, test_rows=100000, progress=lambda **kw: None):
    manifest = load_manifest(dataset_id)
    selection = manifest.get("selection", {})
    if (selection.get("processor") != "ultimate-champion-winners-v1"
            or selection.get("quality_tier") != 3 or selection.get("perspective_outcome") != 1):
        raise ValueError("Select the strict Ultimate Champion winner-only corpus")
    original, parent = load_checkpoint(initialize, "cpu")
    del original
    if parent["config"]["hidden"] != 256 or parent["config"]["dataset_id"] != dataset_id:
        raise ValueError("These matched trials require a 256-wide checkpoint from the same winner corpus")
    common = dict(dataset_id=dataset_id, algorithm="bc", batch_size=batch_size, device=device,
                  seed=seed, learning_rate=.00003, mirror_probability=.5, lr_schedule="cosine",
                  warmup_steps=200, card_loss_weight=.25, evaluation_rows=evaluation_rows)
    pilot_specs = [
        ("continued_256", dict(hidden=256)),
        ("widened_512", dict(hidden=512, allow_model_widening=True)),
        ("widened_512_regularized", dict(hidden=512, allow_model_widening=True,
                                        tile_smoothing=.05, ema_decay=.999)),
    ]
    configs = [Config(**common, **spec, initialize=initialize, steps=pilot_steps,
                      evaluate_every=min(2500, pilot_steps)) for _, spec in pilot_specs]
    for config in configs:
        config.validate()
        validate_initialization(config, manifest, parent)
    if type(steps) is not int or not 1 <= steps <= 1000000 or not 1 <= test_rows <= 1000000:
        raise ValueError("Invalid long-run steps or test sample size")
    output = Path(output) if output else root() / "reports" / (store.identifier("winner-upgrades") + ".json")
    if output.exists():
        raise ValueError("Choose a new output file; prior experiment evidence is preserved")
    parent_hash = store.sha256(checkpoint_path(initialize))
    report = {
        "created_at": store.utc(), "status": "running", "dataset_id": dataset_id,
        "dataset_manifest_sha256": store.sha256(dataset_dir(dataset_id) / "manifest.json"),
        "parent_checkpoint": initialize, "parent_checkpoint_sha256": parent_hash,
        "protocol": {
            "pilot_steps": pilot_steps, "long_run_step_cap": steps,
            "candidates": [{"name": name, "config": asdict(config)}
                           for (name, _), config in zip(pilot_specs, configs)],
            "selection": "Lowest validation balanced cross-entropy; test excluded until all selection is frozen.",
            "long_run": {"learning_rate": .00003, "seed": seed + 1, "evaluate_every": min(5000, steps),
                         "early_stopping_patience": 5, "early_stopping_min_delta": .002},
            "test_rows": test_rows, "validation_seed": 8128, "test_seed": 9137,
            "comparison_note": "Matched pilot steps and sampled batches, not matched wall time or FLOPs.",
            "benchmark_note": "The fixed test sample was reported previously; it is not a new untouched benchmark.",
        },
        "pilots": [], "live_promoted": False,
    }
    store.atomic_json(output, report)
    progress(stage="protocol_saved", report=str(output))

    def compact_progress(**point):
        progress(stage=point["stage"], run_id=point["run_id"], step=point["step"],
                 validation_loss=point["validation"]["balanced_cross_entropy"],
                 card_accuracy=point["validation"]["card_accuracy_on_plays"],
                 weights=point["validation_weights"], plateau_checks=point["checks_without_improvement"])

    def summarize(run):
        return {k: run[k] for k in (
            "id", "status", "config", "step", "best_step", "best_validation_loss", "best_weights",
            "initial_validation", "capacity_transfer", "model_parameters", "elapsed_seconds",
            "sampled_decisions", "training_shards_visited", "training_shards",
            "stopped_early", "stop_reason", "early_stopping")}

    try:
        for (name, _), config in zip(pilot_specs, configs):
            progress(stage="pilot_started", name=name)
            run = train(config, compact_progress)
            report["pilots"].append({"name": name, **summarize(run)})
            store.atomic_json(output, report)
        pilot = min(report["pilots"], key=lambda r: r["best_validation_loss"])
        report["selected_pilot"] = pilot["name"]
        report["pilot_selection_frozen_at"] = store.utc()
        store.atomic_json(output, report)
        settings = dict(pilot["config"])
        settings.update(initialize=pilot["id"] + "/best.pt", allow_model_widening=False,
                        steps=steps, seed=seed + 1, learning_rate=.00003,
                        evaluate_every=min(5000, steps),
                        early_stopping_patience=5, early_stopping_min_delta=.002)
        progress(stage="long_run_started", selected_pilot=pilot["name"], config=settings)
        extended = train(Config(**settings), compact_progress)
        report["extended"] = summarize(extended)
        selected = extended["id"] + "/best.pt"
        report["selected_checkpoint"] = selected
        report["selection_frozen_at"] = store.utc()
        store.atomic_json(output, report)
        test, plan = evaluation_data(dataset_dir(dataset_id), manifest["splits"]["test"]["shards"],
                                     test_rows, 9137)
        report["test_sample"] = plan
        report["evaluations"] = {}
        references = [("previous_model", initialize)]
        references.extend((p["name"], p["id"] + "/best.pt") for p in report["pilots"])
        references.append(("extended", selected))
        for name, reference in references:
            model, checkpoint = load_checkpoint(reference, device)
            report["evaluations"][name] = {
                "checkpoint": reference, "checkpoint_sha256": store.sha256(checkpoint_path(reference)),
                "weights": checkpoint.get("weights", "raw"), "metrics": score(model, test, device),
            }
            del model, checkpoint
            store.atomic_json(output, report)
            progress(stage="test_evaluated", name=name,
                     metrics={k: v for k, v in report["evaluations"][name]["metrics"].items()
                              if not k.startswith("by_")})
        if store.sha256(checkpoint_path(initialize)) != parent_hash:
            raise ValueError("Parent checkpoint changed during experiments")
        report.update(status="completed", finished_at=store.utc(), parent_checkpoint_unchanged=True)
        store.atomic_json(output, report)
        progress(stage="complete", report=str(output), checkpoint=selected)
        return report
    except BaseException as exc:
        report.update(status="failed", error=str(exc), updated_at=store.utc())
        store.atomic_json(output, report)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--initialize", required=True)
    parser.add_argument("--pilot-steps", type=int, default=10000)
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    from royale.multideck import progress
    run_experiments(args.dataset, args.initialize, pilot_steps=args.pilot_steps, steps=args.steps,
                    batch_size=args.batch_size, seed=args.seed, device=args.device,
                    output=args.output, progress=progress)


if __name__ == "__main__":
    main()
