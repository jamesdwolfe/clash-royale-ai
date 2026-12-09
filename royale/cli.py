from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="royale-oracle", description="Clash Royale terminal research tool")
    parser.add_argument("--json", action="store_true", help="Print complete machine-readable results")
    commands = parser.add_subparsers(dest="command")
    monitor = commands.add_parser("monitor", aliases=["ui"], help="Open the terminal monitor (default)")
    target = monitor.add_mutually_exclusive_group()
    target.add_argument("--instance", type=int, help="MuMu instance index (for example 0); no physical devices")
    target.add_argument("--serial", help="Advanced: local endpoint reported by MuMu")
    monitor.add_argument("--model", default="latest")
    monitor.add_argument("--profile")
    monitor.add_argument("--placement-mode", choices=("baseline", "shadow", "learned", "hybrid"))
    monitor.add_argument("--placement-checkpoint", help="Placement-only RUN/best.pt used alongside --model")
    monitor.add_argument("--preview", action="store_true")
    monitor.add_argument("--board-preview", action="store_true",
                         help="Show the compact inline CV board beside the log")
    monitor.add_argument("--practice", action="store_true",
                         help="Explicitly navigate to one built-in Training Camp match")
    monitor.add_argument("--preview-mode", choices=["native", "terminal"], default=None,
                         help="Preview inside the terminal by default")
    input_mode = monitor.add_mutually_exclusive_group()
    input_mode.add_argument("--dry-run", action="store_true", help="Start frozen-model decisions; never arm")
    input_mode.add_argument("--autoplay", action="store_true",
                            help="Continuously auto-start recognized permitted battles after runtime checks")
    commands.add_parser("status", help="Print one compact status snapshot")
    commands.add_parser("instances", help="List MuMu emulator instances only")
    commands.add_parser("diagnose")
    commands.add_parser("sources")
    combine = commands.add_parser("combine-models", help="Pin replay and board checkpoints in a research bundle")
    combine.add_argument("--replay", required=True)
    combine.add_argument("--board", required=True)
    combine.add_argument("--mode", choices=("shadow", "combined"), default="shadow")
    combine.add_argument("--board-weight", type=float, default=.25)
    combine.add_argument("--max-log-adjustment", type=float, default=2.)
    fetch = commands.add_parser("download")
    fetch.add_argument("--source", default="cochon")
    commands.add_parser("prepare")
    train = commands.add_parser("train")
    train.add_argument("--dataset")
    train.add_argument("--scope", choices=["all", "hog"], default="all")
    train.add_argument("--algorithm", choices=["bc", "bc_cql"], default="bc")
    train.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    train.add_argument("--steps", type=int, default=10000)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--resume")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("reference")
    evaluate.add_argument("--split", choices=["validation", "test"], default="test")
    compare = commands.add_parser("compare")
    compare.add_argument("--steps", type=int, default=2000)
    compare.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    benchmark = commands.add_parser("vision-benchmark")
    benchmark.add_argument("profile")
    benchmark.add_argument("labels")
    sequence = commands.add_parser("sequence-benchmark", help="Benchmark actual temporal board perception")
    sequence.add_argument("profile")
    sequence.add_argument("labels")
    expert = commands.add_parser("import-expert", help="Import reviewed authorized board demonstrations")
    expert.add_argument("manifest")
    review = commands.add_parser("export-review", help="Export difficult recorded frames for human correction")
    review.add_argument("session_id")
    review.add_argument("--limit", type=int, default=100)
    competitive = commands.add_parser("train-competitive", help="Train a research board policy with a self-play league")
    competitive.add_argument("--demonstrations")
    competitive.add_argument("--bc-steps", type=int, default=0)
    competitive.add_argument("--iterations", type=int, default=20)
    competitive.add_argument("--games-per-iteration", type=int, default=4)
    competitive.add_argument("--evaluation-games", type=int, default=10)
    competitive.add_argument("--duration", type=int, default=180)
    competitive.add_argument("--overtime", type=int, default=120)
    competitive.add_argument("--hidden", type=int, default=128)
    competitive.add_argument("--seed", type=int, default=42)
    competitive.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    competitive.add_argument("--algorithm", choices=["ppo", "a2c"], default="ppo")
    competitive.add_argument("--ppo-epochs", type=int, default=3)
    competitive.add_argument("--clip-ratio", type=float, default=.2)
    competitive.add_argument("--gae-lambda", type=float, default=.95)
    competitive.add_argument("--target-kl", type=float, default=.03)
    competitive.add_argument("--warmup-games", type=int, default=4)
    competitive.add_argument("--warmup-steps", type=int, default=20)
    competitive.add_argument("--decision-interval", type=float, default=1.)
    competitive.add_argument("--perception-dropout", type=float, default=.1)
    competitive.add_argument("--frame-drop", type=float, default=.05)
    competitive.add_argument("--timing-jitter", type=float, default=.25)
    competitive.add_argument("--rollout-batch-size", type=int, default=4)
    competitive.add_argument("--hud-dropout", type=float, default=.1)
    competitive.add_argument("--event-dropout", type=float, default=.15)
    competitive.add_argument("--event-delay", type=float, default=.5)
    competitive.add_argument("--confirmation-delay", type=float, default=2.25)
    competitive.add_argument("--evaluate-every", type=int, default=1)
    competitive.add_argument("--architecture", choices=["competitive-board-v4", "competitive-board-v3",
                                                       "competitive-board-v5-spatial"],
                             default="competitive-board-v4", help="v3 is retained for controlled ablations")
    competitive.add_argument("--early-stopping-patience", type=int, default=0)
    competitive.add_argument("--early-stopping-min-iterations", type=int, default=0)
    competitive.add_argument("--tactical-defense", choices=["capability", "allocated"], default="allocated",
                             help="Synthetic teacher/opponent coverage; independent of live profile defaults")
    competitive.add_argument("--auxiliary-weight", type=float, default=.1)
    competitive.add_argument("--initialize", help="Compatible competitive RUN/best.pt, with unchanged expert-data lineage")
    competitive.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=True)
    competitive.add_argument("--robust-evaluation", action=argparse.BooleanOptionalAction, default=True)
    competitive.add_argument("--mirror-augmentation", action=argparse.BooleanOptionalAction, default=True)
    registration = commands.add_parser("register-competition", help="Freeze a controlled match protocol")
    registration.add_argument("protocol")
    competition = commands.add_parser("evaluate-competition", help="Report all preregistered matches, including failures")
    competition.add_argument("protocol_id")
    competition.add_argument("results")
    calibration = commands.add_parser("calibrate")
    calibration_target = calibration.add_mutually_exclusive_group(required=True)
    calibration_target.add_argument("--instance", type=int)
    calibration_target.add_argument("--serial")
    calibration.add_argument("--cards", required=True, help="Four visible card IDs, comma-separated")
    args = parser.parse_args(argv)
    if getattr(args, "practice", False) and not getattr(args, "autoplay", False):
        parser.error("--practice requires an explicit --autoplay request")
    from royale.store import WORKSPACE, atomic_json, contained, init_workspace, utc
    init_workspace()
    if args.command in (None, "monitor", "ui"):
        from royale.terminal import run_terminal
        instance = getattr(args, "instance", None)
        selector = str(instance) if instance is not None else getattr(args, "serial", None)
        options = {}
        if getattr(args, "dry_run", False) or getattr(args, "autoplay", False):
            options["auto_start"] = True
        if getattr(args, "dry_run", False):
            options["automatic"] = False
        if getattr(args, "autoplay", False):
            options["auto_play"] = True
        if getattr(args, "practice", False):
            options["practice"] = True
        if getattr(args, "preview_mode", None):
            options["preview_mode"] = args.preview_mode
        if getattr(args, "board_preview", False):
            options["board_preview"] = True
        if getattr(args, "placement_mode", None):
            options["placement_mode"] = args.placement_mode
        if getattr(args, "placement_checkpoint", None):
            options["placement_checkpoint"] = args.placement_checkpoint
        run_terminal(serial=selector, model=getattr(args, "model", "latest"),
                     profile=getattr(args, "profile", None), preview=getattr(args, "preview", False), **options)
        return
    if args.command == "combine-models":
        from royale.combined_policy import Config, create_bundle
        result = create_bundle(args.replay, args.board, mode=args.mode,
                               config=Config(board_weight=args.board_weight,
                                             max_log_adjustment=args.max_log_adjustment))
    elif args.command == "import-expert":
        from royale.demonstrations import import_demonstrations
        result = import_demonstrations(args.manifest)
    elif args.command == "export-review":
        from royale.review_queue import export_review_queue
        result = export_review_queue(args.session_id, args.limit)
    elif args.command == "train-competitive":
        from royale.competitive_learning import Config, train
        options = {k: v for k, v in vars(args).items() if k not in ("command", "json")}
        result = train(Config(**options), progress=lambda **p: print(json.dumps(p), flush=True))
    elif args.command == "sequence-benchmark":
        from royale.competitive_benchmark import sequence_benchmark
        result = sequence_benchmark(contained(WORKSPACE / "profiles", args.profile), args.labels)
    elif args.command == "register-competition":
        from royale.competitive_benchmark import register_protocol
        result = register_protocol(args.protocol)
    elif args.command == "evaluate-competition":
        from royale.competitive_benchmark import evaluate_protocol
        result = evaluate_protocol(args.protocol_id, args.results)
    elif args.command == "diagnose":
        from royale.diagnostics import diagnostics
        result = diagnostics()
    elif args.command == "status":
        from royale.console_service import ConsoleService
        result = ConsoleService().snapshot()
    elif args.command == "sources":
        from royale.sources import catalog
        result = catalog()
    elif args.command == "instances":
        from royale.mumu import instances
        result = instances()
    elif args.command == "download":
        from royale.sources import fetch
        result = fetch(args.source)
    elif args.command == "prepare":
        from royale.multideck_data import prepare_all
        result = prepare_all()
    elif args.command == "train":
        from royale.console_service import ConsoleService
        if args.scope == "all":
            from royale.multideck_learning import Config as TrainConfig, train
            if args.resume:
                parser.error("All-card optimizer resume is not implemented; use royale.multideck --initialize for fine-tuning")
        else:
            from royale.learning import TrainConfig, train
        datasets = [d for d in ConsoleService().datasets() if d["scope"] == args.scope]
        if args.scope == "all":
            datasets.sort(key=lambda d: d.get("counts", {}).get("accepted_battles", 0), reverse=True)
        dataset = args.dataset or (datasets[0]["id"] if datasets else None)
        if not dataset:
            parser.error("Download and prepare a dataset first")
        options = {"resume": args.resume} if args.scope == "hog" else {}
        result = train(TrainConfig(dataset_id=dataset, algorithm=args.algorithm, device=args.device,
                                   steps=args.steps, batch_size=args.batch_size, seed=args.seed,
                                   **options),
                       progress=lambda **d: print(
                           json.dumps(d) if args.json else
                           f"[train] step={d.get('step', 0)} loss={d.get('loss', 0):.3f} "
                           f"rate={d.get('decisions_per_second', 0):.0f}/s", flush=True))
    elif args.command == "evaluate":
        if args.reference.startswith("all/"):
            from royale.multideck_learning import evaluate
            result = evaluate(args.reference[4:], args.split)
        else:
            from royale.learning import evaluate
            result = evaluate(args.reference, args.split)
    elif args.command == "compare":
        from royale.data import list_prepared
        from royale.learning import TrainConfig, evaluate, train
        datasets = list_prepared()
        if not datasets:
            parser.error("Download and prepare a dataset first")
        result = {"created_at": utc(), "dataset": datasets[0]["id"], "runs": [],
                  "note": "Fixed hyperparameters and seeds. No test-tuned thresholds; no win-rate claim."}
        for algorithm in ("bc", "bc_cql"):
            for seed in args.seeds:
                print(f"Training {algorithm}, seed {seed}, device cuda:0", flush=True)
                run = train(TrainConfig(dataset_id=datasets[0]["id"], algorithm=algorithm,
                                         seed=seed, steps=args.steps))
                report = evaluate(run["id"] + "/best.pt")
                result["runs"].append({"run_id": run["id"], "algorithm": algorithm, "seed": seed,
                                       "metrics": report["metrics"], "device": run["device_name"],
                                       "elapsed_seconds": run["elapsed_seconds"]})
                atomic_json(WORKSPACE / "exports" / "comparison.json", result)
                print(json.dumps(result["runs"][-1]) if args.json else
                      f"[eval] {run['id']} play-recall={report['metrics']['play_recall']:.1%}", flush=True)
    elif args.command == "vision-benchmark":
        from royale.benchmark import validate_vision
        result = validate_vision(contained(WORKSPACE / "profiles", args.profile), Path(args.labels).resolve())
    elif args.command == "calibrate":
        from royale.calibration import calibrate
        result = calibrate(str(args.instance) if args.instance is not None else args.serial,
                           args.cards.split(","))
    if args.json:
        print(json.dumps(result, indent=2))
    elif args.command == "status":
        d, c = result["diagnostics"], result["controller"]
        print(f"Clash Royale AI | Oracle\n[{c['state']}] inputs disarmed")
        print(f"[gpu] {d['gpu']['name'] if d['gpu'] else 'none'} CUDA={d['cuda_available']}")
        print(f"[data] {len(result['datasets'])} prepared  [model] {len(result['runs'])} runs")
    elif args.command == "diagnose":
        print(f"[gpu] {result['gpu']['name'] if result['gpu'] else 'none'} CUDA={result['cuda_available']}")
        print(f"[env] Python {result['python']} Torch {result['torch']} disk={result['disk_free_gb']}GiB")
        print(f"[adb] {result['adb_path'] or 'not found'}")
    elif args.command == "sources":
        for source in result:
            print(f"{source['id']:15} {source['status']}")
    elif args.command == "instances":
        for instance in result:
            status = "running" if instance["status"] == "device" else instance["status"]
            print(f"MuMu #{instance['index']}  {instance['name']}  {status}  "
                  f"{instance['serial'] or '--'}")
        if not result:
            print("[mumu] no emulator instance")
    elif args.command == "evaluate":
        m = result["metrics"]
        print(f"[eval] exact={m['exact_accuracy']:.1%} play-P={m['play_precision']:.1%} "
              f"play-R={m['play_recall']:.1%} card={m['card_accuracy_on_plays']:.1%}")
    else:
        print(f"[{args.command}] {result.get('id', result.get('status', 'done'))}")


if __name__ == "__main__":
    main()
