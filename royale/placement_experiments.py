"""Audits, reviewed-data import, training and pre-registered placement comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from royale import store

SOURCES = ("board_tactics.py", "tactical_priorities.py", "positioning.py", "live_policy.py",
           "placement_model.py", "placement_diagnostics.py", "emulator.py", "spell_targeting.py",
           "board_state.py", "vision.py", "cards.py", "placement_specialist.py", "transformer_policy.py",
           "spell_finishing.py", "decision_timing.py", "action_confirmation.py", "outcomes.py",
           "placement_long_training.py", "board_tracking.py", "board_vision.py", "learned_vision.py")


def profile_fingerprint(profile):
    if not hasattr(profile, "model_dump"):
        return None
    value = profile.model_dump()
    for name in ("placement_mode", "placement_checkpoint"):
        value.pop(name, None)
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def trial_plan(profile, replay, placement, games_per_arm=30, seed=57):
    from royale.multideck_learning import checkpoint_path
    from royale.placement_model import load_placement_predictor
    from royale.vision import Profile
    profile = Profile.model_validate(profile)
    if profile.policy_strategy != "board_assisted" or profile.positioning_strategy != "threat_aware":
        raise ValueError("Trials require the existing board-assisted, threat-aware controller")
    predictor = load_placement_predictor(placement)
    event_specialist = getattr(predictor, "uses_replay_context", False)
    if not event_specialist and not set(profile.deck) <= predictor.supported:
        raise ValueError("Every tested deck card needs at least 20 reviewed training examples")
    replay_hash = store.sha256(checkpoint_path(replay.removeprefix("all/")))
    if event_specialist and (not set(profile.deck) & predictor.supported or replay_hash != predictor.parent_hash):
        raise ValueError("Tandem trial requires supported cards and the exact frozen parent")
    if not 1 <= games_per_arm <= 1000:
        raise ValueError("Use 1..1000 games per arm")
    rng = np.random.default_rng(seed)
    schedule = []
    for block in range(games_per_arm):
        for mode in rng.permutation(["baseline", "learned", "hybrid"]):
            schedule.append({"index": len(schedule) + 1, "block": block, "mode": str(mode), "session": None})
    return {"schema": "placement-live-trial-v1", "created_at": store.utc(), "seed": seed,
            "replay_model": "all/" + replay.removeprefix("all/"),
            "replay_sha256": store.sha256(checkpoint_path(replay.removeprefix("all/"))),
            "placement_checkpoint": placement, "placement_sha256": predictor.digest,
            "baseline_fallback_cards": sorted(set(profile.deck) - predictor.supported),
            "profile_sha256": profile_fingerprint(profile),
            "source_sha256": {n: store.sha256(store.ROOT / "royale" / n) for n in SOURCES},
            "schedule": schedule, "live_promoted": False,
            "protocol": ["Permitted test environment only; no input is started by this command.",
                         "Same deck, levels, patch, device, perception and replay model across arms.",
                         "Randomized three-game blocks. Assign each session before reading its result.",
                         "Start from match beginning; stop all arms on a safety regression.",
                         "Never replace failed or unknown-result games. Report them in the denominator.",
                         "Review failure frames and safety vetoes before any promotion.",
                         "A small pilot estimates feasibility, not statistical superiority."]}


def wilson(wins, games):
    if not games:
        return None
    z, p = 1.96, wins / games
    center = (p + z * z / (2 * games)) / (1 + z * z / games)
    margin = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / (1 + z * z / games)
    return [center - margin, center + margin]


def trial_report(plan):
    from royale.scorecards import session_scorecard
    if plan.get("schema") != "placement-live-trial-v1":
        raise ValueError("Expected a pre-registered placement trial")
    seen, groups, cases = set(), {m: Counter() for m in ("baseline", "learned", "hybrid")}, []
    for assignment in plan["schedule"]:
        mode, session_id = assignment["mode"], assignment.get("session")
        groups[mode]["scheduled"] += 1
        if not session_id:
            groups[mode]["unassigned"] += 1
            continue
        if session_id in seen:
            raise ValueError("A session cannot fill two trial assignments")
        seen.add(session_id)
        directory = store.contained(store.WORKSPACE / "sessions", session_id)
        session = store.read_json(directory / "session.json", {})
        settings = session.get("decision_settings") or {}
        matched = (session.get("model") == plan["replay_model"]
                   and session.get("replay_checkpoint_sha256") == plan["replay_sha256"]
                   and session.get("placement_profile_sha256") == plan["profile_sha256"]
                   and all(session.get("source_files_at_start_sha256", {}).get(k) == v
                           for k, v in plan["source_sha256"].items())
                   and settings.get("placement_mode", "baseline") == mode
                   and (mode == "baseline" or session.get("placement_checkpoint_sha256") == plan["placement_sha256"]))
        elapsed = session.get("first_arm_elapsed")
        matched = matched and type(elapsed) in (int, float) and 0 <= elapsed <= 10
        scorecard = session_scorecard(directory)
        outcome = scorecard["observed_outcome"] if matched else None
        groups[mode][outcome or ("unknown" if matched else "protocol_mismatch")] += 1
        cases.append({"assignment": assignment, "protocol_matched": bool(matched), "scorecard": scorecard})
    arms = {}
    for mode, counts in groups.items():
        known = sum(counts[k] for k in ("win", "draw", "loss"))
        arms[mode] = {**dict(counts), "verified_games": known,
                      "win_fraction_among_verified": counts["win"] / known if known else None,
                      "wilson_95_among_verified": wilson(counts["win"], known)}
    return {"arms": arms, "cases": cases, "live_promoted": False,
            "note": "Unknown/mismatched games remain visible; result recognition is not human adjudication."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--dataset", required=True)
    summary = sub.add_parser("summarize")
    summary.add_argument("--sessions", type=Path, default=store.WORKSPACE / "sessions")
    importer = sub.add_parser("import")
    importer.add_argument("--manifest", type=Path, required=True)
    importer.add_argument("--profile", type=Path, required=True)
    trainer = sub.add_parser("train")
    trainer.add_argument("--dataset", required=True)
    trainer.add_argument("--steps", type=int, default=20000)
    trainer.add_argument("--evaluate-every", type=int, default=500)
    trainer.add_argument("--hidden", type=int, default=64)
    trainer.add_argument("--batch-size", type=int, default=64)
    trainer.add_argument("--role-weight", type=float, default=.1)
    trainer.add_argument("--patience", type=int, default=6)
    trainer.add_argument("--focus-card", action="append", default=[],
                         help="Extra sampling for a reviewed card, e.g. musketeer; repeatable")
    trainer.add_argument("--seed", type=int, default=57)
    trainer.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    comparison = sub.add_parser("compare")
    comparison.add_argument("--dataset", required=True)
    comparison.add_argument("--checkpoint", required=True)
    comparison.add_argument("--replay-checkpoint")
    comparison.add_argument("--split", choices=("validation", "test"), default="test")
    trial = sub.add_parser("trial-plan")
    trial.add_argument("--profile", type=Path, required=True)
    trial.add_argument("--replay-checkpoint", required=True)
    trial.add_argument("--checkpoint", required=True)
    trial.add_argument("--games-per-arm", type=int, default=30)
    trial.add_argument("--seed", type=int, default=57)
    report = sub.add_parser("trial-report")
    report.add_argument("--plan", type=Path, required=True)
    for command in (audit, summary, importer, trainer, comparison, trial, report):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; preserve previous evidence")
    if args.command == "audit":
        from royale.placement_data import audit_replay
        result = audit_replay(args.dataset)
    elif args.command == "summarize":
        from royale.placement_diagnostics import summarize_sessions
        result = summarize_sessions(args.sessions)
    elif args.command == "import":
        from royale.placement_data import import_examples
        result = import_examples(args.manifest, store.read_json(args.profile))
    elif args.command == "train":
        from royale.placement_training import Config, train
        result = train(Config(dataset=args.dataset, steps=args.steps, evaluate_every=args.evaluate_every,
                              hidden=args.hidden, seed=args.seed, device=args.device,
                              batch_size=args.batch_size, role_weight=args.role_weight, patience=args.patience,
                              focus_cards=tuple(args.focus_card)),
                       progress=lambda **p: print(json.dumps(p), flush=True))
    elif args.command == "compare":
        from royale.placement_training import compare
        result = compare(args.checkpoint, args.dataset, args.split, args.replay_checkpoint)
    elif args.command == "trial-plan":
        result = trial_plan(store.read_json(args.profile), args.replay_checkpoint, args.checkpoint,
                            args.games_per_arm, args.seed)
    else:
        result = trial_report(store.read_json(args.plan))
    store.atomic_json(args.output, result)
    print(json.dumps({"output": str(args.output), "status": result.get("status"),
                      "board_training_ready": result.get("board_training_ready")}), flush=True)


if __name__ == "__main__":
    main()
