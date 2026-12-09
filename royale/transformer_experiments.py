"""75/25, 64-event Transformer pilots followed by a 500k-step selected lineage."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from royale import store
from royale.league_mixture import combine_validation
from royale.multideck_data import dataset_dir, load_manifest
from royale.multideck_learning import checkpoint_path, evaluation_data, load_checkpoint, score
from royale.transformer_policy import SCHEMA, transformer_batch
from royale.transformer_training import Config, score_transformer, train
from royale.vision import Profile


def evaluate_reference(reference, manifests, split, rows, device, batch_size):
    model, checkpoint = load_checkpoint(reference, device)
    transformer = checkpoint.get("schema") == SCHEMA
    metrics, plans = {}, {}
    for name, manifest in manifests.items():
        options = {"batch_builder": transformer_batch} if transformer else {}
        arrays, plans[name] = evaluation_data(
            dataset_dir(manifest["id"]), manifest["splits"][split]["shards"],
            rows, 8128 if split == "validation" else 9137, **options)
        scorer = score_transformer if transformer else score
        metrics[name] = scorer(model, arrays, device, batch_size)
    return {"checkpoint": reference, "sha256": store.sha256(checkpoint_path(reference)),
            "sample": plans, "metrics": combine_validation(metrics["ultimate"], metrics["royal"], .25)}


def run_experiments(dataset_id, royal_dataset_id, champion, profile_path, output, *,
                    steps=500000, pilot_steps=20000, batch_size=128, seed=91,
                    device="cuda:0", evaluation_rows=20000, test_rows=100000,
                    demonstrations=None, progress=lambda point: None):
    output = Path(output)
    if output.exists():
        raise ValueError("Report already exists; use a new path")
    if (type(pilot_steps) is not int or not 1 <= pilot_steps < steps
            or type(test_rows) is not int or not 1 <= test_rows <= 1000000):
        raise ValueError("Pilot budget must be below the total lineage cap")
    profile_path = Path(profile_path)
    profile = Profile.model_validate(store.read_json(profile_path))
    manifests = {"ultimate": load_manifest(dataset_id), "royal": load_manifest(royal_dataset_id)}
    model, original = load_checkpoint(champion, "cpu")
    del model
    if (original["config"]["dataset_id"] != dataset_id
            or original["dataset_manifest_sha256"] != store.sha256(dataset_dir(dataset_id) / "manifest.json")):
        raise ValueError("Champion must belong to the unchanged Ultimate dataset")
    common = dict(dataset_id=dataset_id, royal_dataset_id=royal_dataset_id,
                  schedule_steps=steps, batch_size=batch_size, seed=seed, device=device,
                  warmup_steps=min(2000, steps - 1), evaluation_rows=evaluation_rows,
                  evaluate_every=min(5000, pilot_steps), demonstrations=demonstrations,
                  target_deck=tuple(sorted(profile.deck)))
    for timing in (False, True):
        Config(**common, steps=pilot_steps, timing_head=timing, early_stopping_patience=0).validate()
    settings_path = store.WORKSPACE / "policy-settings.json"
    original_hash = store.sha256(checkpoint_path(champion))
    settings_hash = store.sha256(settings_path) if settings_path.exists() else None
    profile_hash = store.sha256(profile_path)
    report = {
        "status": "running", "created_at": store.utc(), "pilots": [], "live_promoted": False,
        "live_win_rate": None, "champion": champion, "champion_sha256": original_hash,
        "live_settings_sha256": settings_hash, "profile_sha256": profile_hash,
        "datasets": {"ultimate": dataset_id, "royal": royal_dataset_id},
        "dataset_manifest_sha256": {m["id"]: store.sha256(dataset_dir(m["id"]) / "manifest.json")
                                    for m in manifests.values()},
        "protocol": {
            "training_mixture": {"ultimate": .75, "royal": .25}, "history_events": 64,
            "architecture": {"type": "causal Transformer", "layers": 4, "width": 256, "heads": 8},
            "pilot_updates_each": pilot_steps, "selected_lineage_step_cap": steps,
            "common_settings": common,
            "timing_ablation": "Identical base initialization/data/augmentation seed; auxiliary head on versus off",
            "timing_labels": "Next recorded own card play, including now; absent future is censored",
            "selection": "75/25 cohort-balanced validation CE, never test loss or timing-head accuracy",
            "continuation": "Restore chosen best pilot weights, optimizer, RNGs and sampler; no warmup restart",
            "early_stopping": {"checks": 8, "min_delta": .002, "minimum_total_steps": min(100000, steps)},
            "test_rows_per_cohort": test_rows,
            "test_note": "Previously used battle-isolated test corpus; evaluated after all selection freezes",
            "budget_note": "500k is the selected model's total cap, including its retained pilot updates; "
                           "the unselected pilot and discarded pilot updates are extra experiment work.",
            "initialization": "New Transformer weights, not a shape-incompatible champion continuation",
        },
        "specialization": {"status": "enabled" if demonstrations else "awaiting_reviewed_human_demonstrations",
                           "dataset": demonstrations, "target_deck": sorted(profile.deck),
                           "reason": None if demonstrations else
                           "No reviewed human recordings supplied. Autoplay predictions are not expert labels."},
        "source_sha256": {name: store.sha256(Path(__file__).parent / name) for name in (
            "transformer_policy.py", "transformer_training.py", "transformer_experiments.py",
            "replay_demonstrations.py", "multideck_data.py", "multideck_learning.py", "league_mixture.py")},
    }
    store.atomic_json(output, report)

    def emit(**point):
        compact = {k: point[k] for k in (
            "stage", "run_id", "step", "total", "loss", "timing_loss", "elapsed_seconds",
            "best_validation_loss", "plateau_checks", "name") if k in point}
        if "validation" in point:
            metrics = point["validation"]
            compact.update(validation_loss=metrics["league_balanced_cross_entropy"],
                           ultimate_loss=metrics["balanced_cross_entropy"],
                           royal_loss=metrics["royal_champion"]["balanced_cross_entropy"],
                           timing=metrics.get("timing"))
        report.update(last_progress=compact, updated_at=store.utc())
        if point.get("run_id"):
            report["active_run"] = point["run_id"]
        store.atomic_json(output, report)
        progress(compact)

    def summarize(run):
        return {k: run[k] for k in (
            "id", "config", "status", "step", "best_step", "best_validation_loss", "best_validation",
            "updates_this_run", "model_parameters", "validation_plan", "specialization",
            "elapsed_seconds", "stop_reason", "optimizer_resumed")}

    try:
        emit(stage="champion_validation")
        report["champion_validation"] = evaluate_reference(
            champion, manifests, "validation", evaluation_rows, device, batch_size)
        for timing in (False, True):
            name = "transformer_with_timing" if timing else "transformer_policy_only"
            report["phase"] = name
            emit(stage="pilot_start", name=name)
            run = train(Config(**common, steps=pilot_steps, timing_head=timing,
                               early_stopping_patience=0), progress=emit)
            report["pilots"].append({"name": name, **summarize(run)})
            emit(stage="pilot_completed", name=name, step=run["step"])
        pilot = min(report["pilots"], key=lambda p: p["best_validation_loss"])
        report.update(selected_pilot=pilot["name"], pilot_selection_frozen_at=store.utc(),
                      phase="long_continuation")
        emit(stage="long_run_start", name=pilot["name"])
        extended = train(Config(
            **common, steps=steps, timing_head=pilot["config"]["timing_head"],
            initialize=pilot["id"] + "/best.pt", early_stopping_min_steps=min(100000, steps)),
            progress=emit)
        report["extended"] = summarize(extended)
        selected = extended["id"] + "/best.pt"
        baseline = report["champion_validation"]["metrics"]
        validation = extended["best_validation"]
        better = (validation["league_balanced_cross_entropy"] < baseline["league_balanced_cross_entropy"]
                  and validation["balanced_cross_entropy"] <= baseline["balanced_cross_entropy"] * 1.005)
        report.update(selected_checkpoint=selected, selection_frozen_at=store.utc(), phase="test_evaluation",
                      recommended_checkpoint=selected if better else champion,
                      total_optimizer_updates_executed=sum(r["updates_this_run"] for r in report["pilots"])
                      + extended["updates_this_run"])
        emit(stage="selection_frozen")
        report["evaluations"] = {}
        references = [("champion", champion),
                      *[(p["name"], p["id"] + "/best.pt") for p in report["pilots"]],
                      ("extended", selected)]
        for name, reference in references:
            report["evaluations"][name] = evaluate_reference(
                reference, manifests, "test", test_rows, device, batch_size)
            emit(stage="test_evaluated", name=name)
        if store.sha256(checkpoint_path(champion)) != original_hash:
            raise ValueError("Protected champion changed during training")
        for dataset, digest in report["dataset_manifest_sha256"].items():
            if store.sha256(dataset_dir(dataset) / "manifest.json") != digest:
                raise ValueError("Transformer campaign dataset changed")
        report.update(status="completed", finished_at=store.utc(), champion_unchanged=True,
                      live_settings_unchanged=(store.sha256(settings_path) if settings_path.exists() else None)
                      == settings_hash, profile_unchanged=store.sha256(profile_path) == profile_hash)
        emit(stage="complete")
        return report
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=str(exc), updated_at=store.utc())
        store.atomic_json(output, report)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ultimate-winners-20261208-052933-9282ac")
    parser.add_argument("--royal-dataset", default="royal-winners-20261208-233440-30f68c")
    parser.add_argument("--champion", default="all-bc-20261208-081758-800c88/best.pt")
    parser.add_argument("--profile", type=Path,
                        default=store.WORKSPACE / "profiles" / "mumu-starter-900x1600" / "profile.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument("--pilot-steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--demonstrations")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args(argv)
    print("64-event, 4x256 causal Transformer; 75/25 winners; live champion protected.", flush=True)
    print("No unreviewed recordings become expert labels. Ctrl+C saves and interrupts.", flush=True)
    run_experiments(args.dataset, args.royal_dataset, args.champion, args.profile, args.output,
                    steps=args.steps, pilot_steps=args.pilot_steps, batch_size=args.batch_size,
                    demonstrations=args.demonstrations, device=args.device,
                    progress=lambda point: print(json.dumps(point), flush=True))


if __name__ == "__main__":
    main()
