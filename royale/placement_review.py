"""Collect real placement failure contexts for expert review, never self-label autoplay."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from royale import store
from royale.cards import CARDS, base_card
from royale.placement_model import BOARD_V2_SCHEMA


def readiness():
    datasets = []
    for path in (store.WORKSPACE / "placement-datasets").glob("*/manifest.json"):
        meta = store.read_json(path, {})
        if meta.get("schema") == "reviewed-ultimate-placement-v1":
            datasets.append({"id": meta["id"], "feature_schema": meta.get("feature_schema"),
                             "splits": {k: {"rows": v["rows"], "by_card": v.get("by_card", {})}
                                        for k, v in meta["splits"].items()}})
    return {"board_training_ready": bool(datasets), "reviewed_datasets": datasets,
            "preferred_feature_schema": BOARD_V2_SCHEMA,
            "reason": None if datasets else "No reviewed pre-play board/action corpus has been imported.",
            "autoplay_is_expert_demonstration": False}


def export(cards=("musketeer",), limit=80, sessions=12):
    if (not cards or any(c not in CARDS for c in cards) or not 1 <= limit <= 500
            or not 1 <= sessions <= 100):
        raise ValueError("Select known cards, 1..500 cases and 1..100 sessions")
    candidates, seen = [], set()
    directories = sorted((store.WORKSPACE / "sessions").glob("session-*"), reverse=True)
    used = 0
    for directory in directories:
        session = store.read_json(directory / "session.json", {})
        if not session.get("authorization"):
            continue
        local = []
        before = sorted((directory / "observations").glob("*-before.json"))
        for path in before:
            record = store.read_json(path, {})
            obs, decision = record.get("observation") or {}, record.get("decision") or {}
            if not obs.get("battle") or not (obs.get("clock") or {}).get("valid"):
                continue
            wanted = [c for c in cards if decision.get("card") == c or c in obs.get("hand", [])]
            if not wanted:
                continue
            entities = [e for e in obs.get("entities", []) if e.get("visible")]
            enemies = [e for e in entities if e.get("team") == "enemy" and e["tile"][1] >= 16]
            allies = [e for e in entities if e.get("team") == "own"]
            contexts = []
            if enemies:
                contexts.append("approaching_threat")
            if any(base_card(e.get("card") or "") not in cards for e in allies):
                contexts.append("possible_friendly_screen")
            if any(base_card(e.get("card") or "") in cards for e in allies):
                contexts.append("friendly_ranged_spacing")
            if any(e.get("motion_samples", 0) < 2 for e in enemies):
                contexts.append("unknown_threat_motion")
            if not contexts:
                contexts.append("quiet_board")
            image = store.contained(directory / "observations", record["image"])
            digest = store.sha256(image)
            if digest != record["image_sha256"]:
                raise ValueError("Placement review frame integrity failure")
            if digest in seen:
                continue
            seen.add(digest)
            local.append((3 * bool(enemies) + 2 * (decision.get("card") in cards) + len(contexts),
                          {"session": directory.name, "source": str(path), "frame_id": record["frame_id"],
                           "source_image": str(image), "image_sha256": digest,
                           "captured": record.get("captured"), "time": obs["clock"]["elapsed"],
                           "focus_cards": wanted, "contexts": contexts,
                           "predicted_observation": obs, "model_action": decision,
                           "source_controller": "autoplay", "source_league_verified": False,
                           "review_status": "unreviewed", "reviewer": None, "reviewed_observation": None,
                           "expert_action": None, "pre_play_timing_verified": False,
                           "battle_id": None, "notes": ""}))
        if local:
            # A single match must not fill the entire review queue.
            candidates.extend(sorted(local, key=lambda pair: -pair[0])[:max(4, limit // sessions + 1)])
            used += 1
        if used >= sessions:
            break
    chosen = sorted(candidates, key=lambda pair: -pair[0])[:limit]
    if not chosen:
        raise ValueError("No compatible authorized before-frames available")
    target = store.WORKSPACE / "review-queues" / store.identifier("placement-review")
    target.mkdir(parents=True)
    rows = []
    for priority, item in chosen:
        image = Path(item.pop("source_image"))
        filename = f"{item['session']}-{image.name}"
        shutil.copyfile(image, target / filename)
        item.update(image=filename, priority=priority)
        # Neighboring captured frames let a reviewer check motion and label timing.
        frames = sorted(image.parent.glob("*.jpg"))
        index = frames.index(image)
        item["context_frames"] = []
        for neighbor in frames[max(0, index - 2):index + 4]:
            name = f"{item['session']}-{neighbor.name}"
            if not (target / name).exists():
                shutil.copyfile(neighbor, target / name)
            item["context_frames"].append({"image": name, "sha256": store.sha256(neighbor)})
        rows.append(item)
    result = {
        "id": target.name, "schema": "unreviewed-placement-cases-v1", "created_at": store.utc(),
        "training_eligible": False, "focus_cards": list(cards), "cases": rows,
        "contexts": dict(Counter(context for row in rows for context in row["contexts"])),
        "source_sessions": sorted({r["session"] for r in rows}),
        "review_requirements": [
            "Correct unit/team/motion/tower/resource observations against the frames.",
            "Mark actual battle boundaries; keep every recording/battle in one split.",
            "Provide expert action and reviewer provenance independently of the model proposal.",
            "Confirm capture preceded the decision; do not label a post-play board as pre-play.",
            "These are autoplay correction cases, not Ultimate Champion human demonstrations.",
            "Counterfactual expert actions have no observed match outcome; do not attach a win label.",
        ], "readiness": readiness()}
    store.atomic_json(target / "review.json", result)
    return {"id": result["id"], "cases": len(rows), "contexts": result["contexts"],
            "path": str(target / "review.json"), "training_eligible": False, "readiness": result["readiness"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", nargs="+", default=["musketeer"])
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--sessions", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output exists; preserve the previous review queue")
    result = export(tuple(args.cards), args.limit, args.sessions)
    store.atomic_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
