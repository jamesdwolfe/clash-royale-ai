"""Read-only session scorecards. Missing result evidence is never a win or loss."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from royale import store


def session_scorecard(directory):
    directory = Path(directory)
    session = store.read_json(directory / "session.json", {}) or {}
    result = session.get("result")
    result = result if isinstance(result, dict) else {}
    outcome = None
    evidence_ok = False
    image_name = result.get("result_image")
    if isinstance(image_name, str) and image_name:
        try:
            image = Path(image_name)
            image = (image if image.is_absolute() else directory / image).resolve()
            evidence_ok = (image.is_relative_to(directory.resolve()) and image.is_file()
                           and store.sha256(image) == result.get("image_sha256"))
        except (OSError, ValueError):
            evidence_ok = False
    frames = result.get("frame_ids") or []
    score = result.get("score")
    if (session.get("outcome") in ("win", "loss", "draw")
            and session["outcome"] == result.get("outcome") and evidence_ok
            and isinstance(frames, list) and len(frames) >= 2 and all(type(f) is int for f in frames)
            and len(set(frames)) >= 2
            and result.get("source") in ("visible_result_ocr", "reviewed_result_templates")
            and type(score) in (int, float) and math.isfinite(score) and .9 <= score <= 1.):
        outcome = session["outcome"]
    dispatched, confirmed, rejected, waits, damaged_lines = {}, set(), set(), Counter(), 0
    events = directory / "events.jsonl"
    if events.exists():
        with events.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    damaged_lines += 1
                    continue
                if not isinstance(event, dict) or not isinstance(event.get("decision", {}), dict):
                    damaged_lines += 1
                    continue
                decision = event.get("decision") or {}
                identity = decision.get("id")
                if not isinstance(identity, str) or not identity:
                    continue
                if event.get("kind") == "execution" and decision.get("state") == "dispatched_unconfirmed":
                    dispatched[identity] = decision.get("card") or "ability/unknown"
                if event.get("kind") == "confirmation" and decision.get("state") == "confirmed":
                    confirmed.add(identity)
                if event.get("kind") == "positioning" and decision.get("state") == "blocked":
                    rejected.add(identity)
                if event.get("kind") == "decision" and decision.get("action_id") == 0:
                    waits[decision.get("reason") or "unspecified"] += 1
    return {"session": session.get("id", directory.name), "model": session.get("model"),
            "decision_settings": session.get("decision_settings"),
            "source_files_at_start_sha256": session.get("source_files_at_start_sha256"),
            "observed_outcome": outcome, "outcome_evidence_verified": outcome is not None,
            "outcome_claim": session.get("outcome"),
            "plays_dispatched": len(dispatched), "plays_confirmed": len(confirmed & dispatched.keys()),
            "unconfirmed_dispatches": len(dispatched.keys() - confirmed),
            "cards_dispatched": dict(Counter(dispatched.values())),
            "ranged_dispatch_vetoes": len(rejected), "wait_reasons": dict(waits),
            "decision_timing": session.get("decision_timing", {}),
            "latency": session.get("latency", {}), "malformed_event_lines": damaged_lines}


def report(limit=20):
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("Use a session limit from 1 to 1000")
    directories = sorted((store.WORKSPACE / "sessions").glob("session-*"),
                         key=lambda p: p.name, reverse=True)[:limit]
    rows = [session_scorecard(p) for p in directories if (p / "session.json").exists()]
    outcomes = Counter(r["observed_outcome"] or "unknown" for r in rows)
    known = sum(outcomes[k] for k in ("win", "loss", "draw"))
    return {"created_at": store.utc(), "sessions": rows, "counts": dict(outcomes),
            "recognized_matches": known,
            "observed_win_fraction": outcomes["win"] / known if known else None,
            "live_win_rate_verified": None,
            "note": "Outcome images, hashes and two-frame recognition are required; unknowns stay unknown. "
                    "Recognition is not human review. These sessions are not a controlled win-rate experiment."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("Output exists; preserve earlier scorecards")
    result = report(args.limit)
    if args.output:
        store.atomic_json(args.output, result)
    print(json.dumps(result if args.output is None else
                     {"output": str(args.output), "counts": result["counts"],
                      "observed_win_fraction": result["observed_win_fraction"]}, indent=2))


if __name__ == "__main__":
    main()
