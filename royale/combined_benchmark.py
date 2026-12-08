"""Fixed paired simulator comparison of each expert, existing tactics and the combination."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from royale import store
from royale.combined_policy import CombinedPolicy, bundle_path
from royale.competitive_benchmark import wilson
from royale.competitive_learning import Config as TrainingConfig, observed, scripted_choice
from royale.opponent import OpponentBelief
from royale.simulator import Sandbox
from royale.training_observation import ObservationNoise

POLICIES = ("replay", "board", "baseline", "combined")
OPPONENTS = ("balanced", "pressure", "tactical")


def match(policy, condition, seed, side, opponent, *, noisy=False, duration=180, overtime=120):
    env = Sandbox(seed, duration=duration, overtime=overtime, variation=.1)
    env.profile.policy_strategy = "board_assisted"
    env.profile.defense_strategy = "capability"
    policy.reset()
    belief = OpponentBelief(env.profile.costs)
    noise = ObservationNoise(np.random.default_rng(seed + 10000000)) if noisy else None
    ready_at = [0., 0.]
    decisions = plays = disagreements = overrides = fallbacks = illegal = 0
    latency = []
    initial_hp = [sum(max(0., t.hp) for t in env.towers if t.side == player) for player in (0, 1)]
    while not env.done:
        _, observation = observed(env, side, belief, noise=noise, return_observation=True)
        own = 0
        if env.elapsed >= ready_at[side]:
            start = time.perf_counter()
            result = policy.predict(observation, env.profile)
            latency.append((time.perf_counter() - start) * 1000)
            details = result.get("combination", {})
            proposal = details.get(condition)
            own = proposal["action_id"] if proposal else 0
            mask = env.legal_mask(side)
            if not mask[own]:
                illegal += 1
                own = 0
            decisions += 1
            plays += own >= 2
            overrides += details.get("would_override_baseline", False)
            fallbacks += bool(details.get("fallback"))
            if details.get("board") and details.get("replay"):
                disagreements += details["board"]["action_id"] != details["replay"]["action_id"]
        other = scripted_choice(env, 1 - side, opponent) if env.elapsed >= ready_at[1 - side] else 0
        # Both actions are chosen before either one alters the public state.
        env.play(own, side)
        env.play(other, 1 - side)
        if own >= 2:
            ready_at[side] = env.elapsed + 2.25
        if other >= 2:
            ready_at[1 - side] = env.elapsed + 2.25
        env.advance(1.)
    final_hp = [sum(max(0., t.hp) for t in env.towers if t.side == player) for player in (0, 1)]
    return {"seed": seed, "side": side, "opponent": opponent, "noisy": noisy,
            "outcome": env.outcome(side), "decisions": decisions, "plays": plays,
            "expert_disagreements": disagreements, "candidate_overrides": overrides,
            "fallbacks": fallbacks, "illegal_proposals": illegal,
            "tower_damage_dealt": initial_hp[1 - side] - final_hp[1 - side],
            "tower_damage_taken": initial_hp[side] - final_hp[side],
            "tower_hp_difference": final_hp[side] - final_hp[1 - side],
            "joint_inference_p50_ms": float(np.median(latency)),
            "joint_inference_p95_ms": float(np.quantile(latency, .95))}


def summarize(rows):
    wins, draws = sum(r["outcome"] == 1 for r in rows), sum(r["outcome"] == 0 for r in rows)
    return {"games": len(rows), "wins": wins, "draws": draws, "losses": len(rows) - wins - draws,
            "win_rate": wins / len(rows), "score": (wins + .5 * draws) / len(rows),
            "wilson_95": wilson(wins, len(rows)),
            "tower_hp_difference": float(np.mean([r["tower_hp_difference"] for r in rows])),
            "illegal_proposals": sum(r["illegal_proposals"] for r in rows),
            "fallbacks": sum(r["fallbacks"] for r in rows),
            "decision_count": sum(r["decisions"] for r in rows),
            "candidate_overrides": sum(r["candidate_overrides"] for r in rows)}


def compare(reference, output, *, games=12, seed=9100000, duration=180, overtime=120,
            progress=lambda **kw: None):
    if (type(games) is not int or not 6 <= games <= 600 or games % 6
            or type(seed) is not int or not 9000000 <= seed < 20000000):
        raise ValueError("Use a multiple of six games and a separate evaluation seed range")
    TrainingConfig(duration=duration, overtime=overtime).validate()
    path = Path(output)
    if path.exists():
        raise ValueError("Comparison report already exists")
    policy = CombinedPolicy(reference)
    report = {"created_at": store.utc(), "status": "running", "reference": reference,
              "bundle_sha256": store.sha256(bundle_path(reference)), "bundle": policy.metadata,
              "protocol_frozen_at": store.utc(),
              "protocol": {"games_per_policy_per_condition": games, "seed": seed,
                           "duration": duration, "overtime": overtime, "decision_interval": 1.,
                           "confirmation_delay": 2.25, "policies": list(POLICIES),
                           "opponents": list(OPPONENTS), "conditions": ["clean", "noisy"]},
              "source_sha256": {name: store.sha256(Path(__file__).parent / name) for name in (
                  "combined_policy.py", "combined_benchmark.py", "live_policy.py", "competitive_policy.py")},
              "matches": {mode: {name: [] for name in POLICIES} for mode in ("clean", "noisy")},
              "live_inputs_sent": 0, "live_promoted": False, "live_win_rate": None,
              "notes": ["Approximate starter mirror-match simulator, not a live strength test.",
                        "Same seed/side/opponent schedule for every policy. Clean/noisy starts are paired.",
                        "Baseline means newest replay checkpoint with existing engineered board tactics.",
                        "Fixed reranking configuration; this comparison does not fit or choose weights.",
                        "Wilson intervals are descriptive; paired starts are not independent matches.",
                        "All arms compute joint proposals; timing measures both experts, not isolated inference."]}
    store.atomic_json(path, report)
    try:
        for mode in ("clean", "noisy"):
            for i in range(games):
                opponent = OPPONENTS[(i // 2) % len(OPPONENTS)]
                for name in POLICIES:
                    result = match(policy, name, seed + i // 2, i % 2, opponent, noisy=mode == "noisy",
                                   duration=duration, overtime=overtime)
                    report["matches"][mode][name].append(result)
                    report["last_progress"] = {"condition": mode, "policy": name, "game": i + 1,
                                               "games": games, "outcome": result["outcome"]}
                    report["updated_at"] = store.utc()
                    store.atomic_json(path, report)
                    progress(**report["last_progress"])
        report["summary"] = {mode: {name: {**summarize(rows),
            "by_opponent": {op: summarize([r for r in rows if r["opponent"] == op]) for op in OPPONENTS}}
            for name, rows in conditions.items()} for mode, conditions in report["matches"].items()}
        report.update(status="completed", finished_at=store.utc())
        store.atomic_json(path, report)
        return report
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        store.atomic_json(path, report)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--seed", type=int, default=9100000)
    args = parser.parse_args(argv)
    result = compare(args.reference, args.output, games=args.games, seed=args.seed,
                     progress=lambda **point: print(json.dumps(point), flush=True))
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
