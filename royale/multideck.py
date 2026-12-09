"""Explicit entry point for the separate all-deck research pipeline."""
from __future__ import annotations

import argparse
import json

from royale import store


def progress(**details):
    print(json.dumps(details), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download")
    download.add_argument("--acknowledge-research", action="store_true")
    commands.add_parser("prepare")
    train = commands.add_parser("train")
    train.add_argument("--dataset", required=True)
    train.add_argument("--steps", type=int, default=10000)
    train.add_argument("--rl-steps", type=int, default=5000)
    train.add_argument("--batch-size", type=int, default=512)
    train.add_argument("--hidden", type=int, choices=(64, 128, 256, 512), default=256)
    train.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--algorithm", choices=("compare", "bc", "bc_cql"), default="compare")
    train.add_argument("--initialize", help="Compatible all-deck checkpoint for fine-tuning")
    train.add_argument("--allow-parent-initialize", action="store_true")
    train.add_argument("--quality-weighting", action="store_true")
    train.add_argument("--royal-dataset", help="Audited Royal-winner sibling corpus for league comparison")
    train.add_argument("--royal-fraction", type=float, default=0.0)
    train.add_argument("--validation-royal-fraction", type=float, default=0.3)
    train.add_argument("--winner-weight", type=float, default=1.5)
    train.add_argument("--expert-weight", type=float, default=3.0)
    train.add_argument("--mirror-probability", type=float, default=0.0)
    train.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    train.add_argument("--learning-rate", type=float, default=.0003)
    train.add_argument("--warmup-steps", type=int, default=200)
    train.add_argument("--card-loss-weight", type=float, default=0.0)
    train.add_argument("--allow-model-widening", action="store_true",
                       help="Expand a smaller compatible checkpoint without discarding its learned policy")
    train.add_argument("--widening-noise", type=float, default=.001)
    train.add_argument("--ema-decay", type=float, default=0.0,
                       help="Compare averaged weights with raw weights on validation; 0 disables (BC only)")
    train.add_argument("--tile-smoothing", type=float, default=0.0,
                       help="Training-only target mass assigned to adjacent tiles of the same card")
    train.add_argument("--spatial-placement", action="store_true",
                       help="Learn residual tile scores from causal deployment positions, not current units")
    train.add_argument("--evaluation-rows", type=int, default=20000)
    train.add_argument("--evaluate-every", type=int, default=1000)
    train.add_argument("--early-stopping-patience", type=int, default=0,
                       help="Stop after this many validation checks without meaningful improvement; 0 disables")
    train.add_argument("--early-stopping-min-delta", type=float, default=0.0,
                       help="Absolute cumulative validation-loss improvement needed to reset patience")
    train.add_argument("--test-rows", type=int, default=50000)
    train.add_argument("--validation-only", action="store_true",
                       help="Train and select without inspecting the test split")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("reference")
    evaluate.add_argument("--dataset", help="Evaluate an unchanged, verified parent on its enriched child")
    evaluate.add_argument("--limit", type=int, default=50000)
    evaluate.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args(argv)
    if args.command == "train" and args.algorithm == "compare" and args.ema_decay:
        parser.error("EMA checkpoint selection is BC-only; select --algorithm bc")
    if args.command == "download":
        from royale.replay_sources import SOURCE_IDS, fetch_bulk
        for source in SOURCE_IDS:
            fetch_bulk(source, args.acknowledge_research, progress)
    elif args.command == "prepare":
        from royale.multideck_data import prepare_all
        result = prepare_all(progress=progress)
        progress(dataset_id=result["id"], counts=result["counts"])
    elif args.command == "train":
        from royale.multideck_data import load_manifest, root
        from royale.multideck_learning import Config, evaluate, train
        manifest = load_manifest(args.dataset)
        configs = dict(dataset_id=args.dataset, steps=args.steps, batch_size=args.batch_size, hidden=args.hidden,
                       seed=args.seed, device=args.device, initialize=args.initialize,
                       allow_parent_initialize=args.allow_parent_initialize,
                       quality_weighting=args.quality_weighting, winner_weight=args.winner_weight,
                       royal_dataset_id=args.royal_dataset, royal_fraction=args.royal_fraction,
                       validation_royal_fraction=args.validation_royal_fraction,
                       expert_weight=args.expert_weight, mirror_probability=args.mirror_probability,
                       lr_schedule=args.lr_schedule, learning_rate=args.learning_rate,
                       warmup_steps=args.warmup_steps, card_loss_weight=args.card_loss_weight,
                       evaluation_rows=args.evaluation_rows, evaluate_every=args.evaluate_every,
                       early_stopping_patience=args.early_stopping_patience,
                       early_stopping_min_delta=args.early_stopping_min_delta,
                       allow_model_widening=args.allow_model_widening, widening_noise=args.widening_noise,
                       ema_decay=args.ema_decay, tile_smoothing=args.tile_smoothing,
                       spatial_placement=args.spatial_placement)
        first = train(Config(**configs, algorithm="bc" if args.algorithm == "compare" else args.algorithm),
                      progress=progress)
        runs = [first]
        if args.algorithm == "compare":
            configs.update(steps=args.rl_steps, initialize=first["id"] + "/best.pt", learning_rate=.0001)
            runs.append(train(Config(**configs, algorithm="bc_cql"), progress=progress))
        # Choose the candidate using validation only, before looking at either test result.
        best = min(runs, key=lambda r: r["best_validation_loss"])
        report = {
            "created_at": store.utc(), "dataset_id": args.dataset, "counts": manifest["counts"],
            "source_counts": manifest["source_counts"], "unique_decks": manifest["unique_decks"],
            "card_vocabulary_size": len(manifest["vocabulary"]), "runs": [],
            "validation_selected_checkpoint": best["id"] + "/best.pt",
            "selection_metric": best["selection_metric"],
            "live_promoted": False, "quality": manifest["quality"],
        }
        for run in runs:
            metrics = (None if args.validation_only else
                       evaluate(run["id"] + "/best.pt", limit=args.test_rows, device=args.device))
            report["runs"].append({"id": run["id"], "config": run["config"], "evaluation": metrics,
                                   "sampled_decisions": run["sampled_decisions"],
                                   "training_shards_visited": run["training_shards_visited"],
                                   "training_shards": run["training_shards"],
                                   "completed_steps": run["step"], "stopped_early": run["stopped_early"],
                                   "stop_reason": run["stop_reason"],
                                   "best_weights": run["best_weights"],
                                   "capacity_transfer": run["capacity_transfer"],
                                   "elapsed_seconds": run["elapsed_seconds"]})
            progress(stage="validation_selected" if args.validation_only else "evaluated",
                     run_id=run["id"], metrics=metrics["metrics"] if metrics else None,
                     best_step=run["best_step"], best_validation_loss=run["best_validation_loss"],
                     completed_steps=run["step"], stop_reason=run["stop_reason"])
        output = root() / "reports" / (store.identifier("comparison") + ".json")
        store.atomic_json(output, report)
        progress(stage="complete", report=str(output), candidate=report["validation_selected_checkpoint"])
    else:
        from royale.multideck_learning import evaluate
        progress(**evaluate(args.reference, limit=args.limit, device=args.device, dataset_id=args.dataset))


if __name__ == "__main__":
    main()
