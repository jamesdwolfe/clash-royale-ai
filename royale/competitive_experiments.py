"""Matched-budget, multi-seed offline architecture comparisons. Never selects a live model."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from royale import store
from royale.competitive_learning import Config, train
from royale.competitive_policy import SCHEMA, V3_SCHEMA


def summarize(runs):
    groups = {}
    for architecture in dict.fromkeys(run["schema"] for run in runs):
        members = [run for run in runs if run["schema"] == architecture]
        groups[architecture] = {"seeds": [run["config"]["seed"] for run in members]}
        for key in ("test", "robust_test"):
            reports = [run[key] for run in members if key in run]
            if not reports:
                continue
            groups[architecture][key] = {
                "games": sum(r["games"] for r in reports),
                "wins": sum(r["wins"] for r in reports),
                "draws": sum(r["draws"] for r in reports),
                "losses": sum(r["losses"] for r in reports),
                "mean_seed_score": float(np.mean([r["score"] for r in reports])),
                "mean_strong_opponent_score": float(np.mean([r["strong_opponent_score"] for r in reports])),
            }
    differences = {}
    by_key = {(run["schema"], run["config"]["seed"]): run for run in runs}
    common = sorted({seed for architecture, seed in by_key if architecture == SCHEMA
                     and (V3_SCHEMA, seed) in by_key})
    for key in ("test", "robust_test"):
        pairs = [(seed, by_key[(SCHEMA, seed)][key]["strong_opponent_score"]
                  - by_key[(V3_SCHEMA, seed)][key]["strong_opponent_score"])
                 for seed in common if key in by_key[(SCHEMA, seed)] and key in by_key[(V3_SCHEMA, seed)]]
        if pairs:
            differences[key] = {"paired_seeds": [seed for seed, _ in pairs],
                                "strong_score_deltas": [delta for _, delta in pairs],
                                "mean_delta": float(np.mean([delta for _, delta in pairs]))}
    return {"architectures": groups, "v4_minus_v3": differences,
            "note": "Descriptive paired training-seed comparisons, not a live win rate or significance claim. "
                    "Strong scripted opponents are shared; frozen-initial opponents differ by architecture."}


def compare(config, seeds, output, *, progress=None):
    config.validate()
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or not 0 <= seed < 1000000 for seed in seeds)
            or config.initialize):
        raise ValueError("Comparison requires unique valid seeds and no parent checkpoint")
    output = Path(output)
    if output.exists():
        raise ValueError("Comparison output already exists; choose a new report path")
    report = {"created_at": store.utc(), "scope": "approximate simulator only", "live_win_rate": None,
              "config": asdict(config), "seeds": list(seeds), "runs": [], "status": "running",
              "protocol": "Same recipe, train/validation/test seed schedules, and budgets for v3 and v4. "
                          "Selection uses validation only. All seeds are retained; no best-test-seed selection."}
    store.atomic_json(output, report)
    try:
        for seed in seeds:
            for architecture in (V3_SCHEMA, SCHEMA):
                run = train(replace(config, seed=seed, architecture=architecture), progress=progress)
                report["runs"].append(run)
                report["summary"] = summarize(report["runs"])
                store.atomic_json(output, report)
        report["status"] = "completed"
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        store.atomic_json(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--games-per-iteration", type=int, default=8)
    parser.add_argument("--evaluation-games", type=int, default=20)
    parser.add_argument("--evaluate-every", type=int, default=2)
    parser.add_argument("--warmup-games", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--overtime", type=int, default=120)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or store.WORKSPACE / "exports" / (store.identifier("v4-comparison") + ".json")
    config = Config(**{k: v for k, v in vars(args).items() if k not in ("seeds", "output")})
    report = compare(config, args.seeds, output, progress=lambda **p: print(json.dumps(p), flush=True))
    print(json.dumps({"output": str(output), "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
