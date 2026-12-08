"""Paired offline defense ablation. Synthetic boards and outcomes only; no emulator."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from royale import board_tactics, store
from royale.curriculum import SCENARIOS, apply_scenario
from royale.simulator import Sandbox, scripted_action


def legacy_coverage(defenders, threats, **kwargs):
    return np.array([sum(e.get("card") != "giant"
                         and board_tactics.distance(e["tile"], threat["tile"]) < 5 for e in defenders)
                     for threat in threats], dtype=float)


def match(seed, side, scenario, opponent, *, legacy=False, duration=180, overtime=120, delay=2.25,
          defense="capability", tactical_strategy="basic", tower_priority=False):
    env = Sandbox(seed, duration=duration, overtime=overtime, variation=.1)
    env.profile.defense_strategy = defense
    env.profile.tactical_strategy = tactical_strategy
    env.profile.tower_priority = tower_priority
    apply_scenario(env, scenario, side)
    ready = [0., 0.]
    plays, first_action = 0, None
    # The ablation changes coverage only; all other tactics and simulator rules match.
    context = patch.object(board_tactics, "defensive_coverage", legacy_coverage) if legacy else nullcontext()
    with context:
        while not env.done:
            action = 0
            if env.elapsed >= ready[side]:
                action = board_tactics.select(env.observe(side), env.profile,
                                              env.legal_mask(side), np.zeros(4610))[0]
            other = scripted_action(env, 1 - side, opponent) if env.elapsed >= ready[1 - side] else 0
            if first_action is None:
                first_action = action
            for player, chosen in ((side, action), (1 - side, other)):
                env.play(chosen, player)
                if chosen >= 2:
                    ready[player] = env.elapsed + delay
            plays += action >= 2
            env.advance(1.)
    return {"seed": seed, "side": side, "scenario": scenario, "opponent": opponent,
            "outcome": env.outcome(side), "plays": plays, "first_action": first_action,
            "elapsed": env.elapsed,
            "tower_hp_difference": sum((1 if t.side == side else -1) * t.hp for t in env.towers)}


def compare(games=40, seed=7000000, scenarios=("opening", "air_with_ground_defenders",
                                             "low_health_defense", "split_pressure"),
            *, duration=180, overtime=120, defense="capability"):
    if (type(games) is not int or not 2 <= games <= 1000 or games % 2
            or not scenarios or any(scene not in SCENARIOS for scene in scenarios)
            or defense not in ("capability", "allocated")):
        raise ValueError("Use an even game count and supported scenarios")
    results = {"legacy_count": [], defense: []}
    for i in range(games):
        scene = scenarios[(i // 2) % len(scenarios)]
        opponent = ("balanced", "pressure")[(i // (2 * len(scenarios))) % 2]
        for label, legacy in (("legacy_count", True), (defense, False)):
            results[label].append(match(seed + i // 2, i % 2, scene, opponent, legacy=legacy,
                                        duration=duration, overtime=overtime, defense=defense))
    summary = {}
    for label, rows in results.items():
        summary[label] = {}
        for scene in ("all", *scenarios):
            selected = rows if scene == "all" else [r for r in rows if r["scenario"] == scene]
            if not selected:
                continue
            summary[label][scene] = {"games": len(selected),
                                    "wins": sum(r["outcome"] == 1 for r in selected),
                                    "draws": sum(r["outcome"] == 0 for r in selected),
                                    "losses": sum(r["outcome"] == -1 for r in selected),
                                    "score": float(np.mean([(r["outcome"] + 1) / 2 for r in selected]))}
    return {"created_at": store.utc(), "scope": "paired synthetic tactical coverage ablation",
            "games_per_policy": games, "seed": seed, "scenarios": list(scenarios),
            "duration": duration, "overtime": overtime, "confirmation_delay": 2.25,
            "defense_strategy": defense,
            "summary": summary, "matches": results, "live_win_rate": None, "live_inputs_sent": 0,
            "note": "Same public-state tactics with only defender coverage changed. No neural prior. "
                    "Includes synthetic mid-battle starts; not a live win rate or an independent-match interval."}


def compare_priorities(games=16, seed=7100000, *, duration=120, overtime=60):
    if type(games) is not int or not 2 <= games <= 1000 or games % 2:
        raise ValueError("Use an even game count from 2 to 1000")
    scenarios = ("ground_defense", "split_pressure", "low_health_defense", "air_defense")
    variants = {"basic": ("basic", False), "matchups": ("matchups", False),
                "tower_priority": ("basic", True), "both": ("matchups", True)}
    matches = {label: [] for label in variants}
    for i in range(games):
        scenario = scenarios[(i // 2) % len(scenarios)]
        opponent = ("balanced", "pressure")[(i // (2 * len(scenarios))) % 2]
        for label, (strategy, priority) in variants.items():
            matches[label].append(match(seed + i // 2, i % 2, scenario, opponent,
                                        duration=duration, overtime=overtime,
                                        tactical_strategy=strategy, tower_priority=priority))
    summary = {label: {"games": len(rows), "wins": sum(r["outcome"] == 1 for r in rows),
                       "draws": sum(r["outcome"] == 0 for r in rows),
                       "losses": sum(r["outcome"] == -1 for r in rows),
                       "mean_tower_hp_difference": float(np.mean([r["tower_hp_difference"] for r in rows]))}
               for label, rows in matches.items()}
    return {"created_at": store.utc(), "scope": "paired synthetic tactical priority ablation",
            "seed": seed, "games_per_variant": games, "duration": duration, "overtime": overtime,
            "summary": summary, "matches": matches, "live_win_rate": None, "live_inputs_sent": 0,
            "note": "Same seeds, sides and opponents for all variants; no neural prior. "
                    "Sandbox uses its limited starter-card catalog and unchanged legacy geometry. "
                    "This isolates priority changes, not the full live policy or actual win rate."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7000000)
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--overtime", type=int, default=120)
    parser.add_argument("--defense", choices=["capability", "allocated"], default="capability")
    parser.add_argument("--experiment", choices=["coverage", "priorities"], default="coverage")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or store.WORKSPACE / "exports" / (store.identifier("defense-ablation") + ".json")
    if output.exists():
        parser.error("Output exists; choose a new report path")
    report = (compare_priorities(args.games, args.seed, duration=args.duration, overtime=args.overtime)
              if args.experiment == "priorities" else
              compare(args.games, args.seed, duration=args.duration, overtime=args.overtime, defense=args.defense))
    store.atomic_json(output, report)
    print(json.dumps({"output": str(output), "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
