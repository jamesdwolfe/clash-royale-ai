"""Select difficult authorized observations for human review, never automatic labels."""
from __future__ import annotations

import math
import shutil

from royale import store


def export_review_queue(session_id, limit=100):
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("Review limit must be between 1 and 1000")
    directory = store.contained(store.WORKSPACE / "sessions", session_id)
    session = store.read_json(directory / "session.json", {})
    if not session.get("authorization"):
        raise ValueError("Review export requires an authorized recorded session")
    candidates = {}
    for path in sorted((directory / "observations").glob("*.json")):
        record = store.read_json(path, {})
        observation, decision = record.get("observation") or {}, record.get("decision") or {}
        frame, clock = record.get("frame_id"), observation.get("clock") or {}
        if type(frame) is not int or not clock.get("valid") or not observation.get("battle"):
            continue
        elapsed = clock.get("elapsed")
        if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed):
            continue
        image = store.contained(directory / "observations", record.get("image", ""))
        if not image.is_file() or store.sha256(image) != record.get("image_sha256"):
            raise ValueError("Review source frame checksum mismatch")
        entities = [e for e in observation.get("entities", []) if e.get("visible")]
        unclear = sum(e.get("card") is None or e.get("confidence", 0) < .75 for e in entities)
        threats = sum(e.get("team") == "enemy" and e["tile"][1] >= 18 for e in entities)
        priority = min(4, unclear) + min(4, threats) + 2 * (not observation.get("board_ready"))
        if decision.get("state") in ("blocked", "dispatched_unconfirmed"):
            priority += 2
        item = {"frame_id": frame, "elapsed": elapsed, "priority": priority,
                "source_file": path.name, "image": image.name, "image_sha256": record["image_sha256"],
                "predicted_observation": observation, "proposed_decision": decision,
                "review_status": "unreviewed", "reviewed_observation": None, "reviewed_action": None,
                "reviewer": None, "notes": ""}
        if frame not in candidates or priority > candidates[frame]["priority"]:
            candidates[frame] = item
    if not candidates:
        raise ValueError("No synchronized battle frames available for review")
    selected = sorted(candidates.values(), key=lambda row: (-row["priority"], row["frame_id"]))[:limit]
    selected.sort(key=lambda row: row["frame_id"])
    queue_id = store.identifier("review")
    output = store.WORKSPACE / "review-queues" / queue_id
    output.mkdir(parents=True)
    for item in selected:
        shutil.copyfile(directory / "observations" / item["image"], output / item["image"])
    manifest = {"id": queue_id, "schema": "unreviewed-correction-queue-v1", "created_at": store.utc(),
                "session_id": session_id, "session_sha256": store.sha256(directory / "session.json"),
                "authorization": session["authorization"], "frames": selected,
                "training_eligible": False,
                "note": "Predictions and proposals are not expert labels. Human review and the separate "
                        "demonstration import contract are required; no outcome is attached to a counterfactual action."}
    store.atomic_json(output / "review.json", manifest)
    return {"id": queue_id, "frames": len(selected), "path": str(output / "review.json"),
            "training_eligible": False}
