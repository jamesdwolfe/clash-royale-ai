"""Held-out real-frame validation. Synthetic tests never authorize real inputs."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from royale.store import atomic_json, contained, read_json, sha256, utc
from royale.vision import Profile, perceive


def validate_vision(profile_dir: Path, labels: Path):
    profile = Profile(**read_json(profile_dir / "profile.json"))
    manifest = read_json(labels)
    if manifest.get("provenance") != "authorized-real-recordings":
        raise ValueError("Only authorized real recordings can satisfy the live input gate")
    if not manifest.get("authorization") or not manifest.get("annotation_review"):
        raise ValueError("Record frame collection authorization and human annotation review")
    training_ids = set(manifest.get("template_recording_ids", []))
    if not training_ids:
        raise ValueError("Declare template recording IDs to check held-out separation")
    results, seen = [], set()
    for row in manifest["frames"]:
        if not row.get("recording_id") or row["recording_id"] in training_ids:
            raise ValueError("Held-out recordings overlap calibration/template recordings")
        path = contained(labels.parent, row["path"])
        checksum = sha256(path)
        if checksum in seen:
            raise ValueError("Duplicate validation frame")
        seen.add(checksum)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Unreadable validation frame")
        detected = perceive(image, profile, profile_dir)
        results.append({"battle": bool(row["battle"]), "accepted": detected["valid"],
                        "hand_correct": row.get("hand") == detected["hand"],
                        "elixir_correct": row.get("elixir") is not None and detected["elixir"] is not None
                        and abs(row["elixir"] - detected["elixir"]) <= 1,
                        "sha256": checksum, "recording_id": row["recording_id"]})
    battle = [r for r in results if r["battle"]]
    nonbattle = [r for r in results if not r["battle"]]
    accepted = [r for r in battle if r["accepted"]]
    accuracy = sum(r["hand_correct"] for r in accepted) / max(1, len(accepted))
    elixir_accuracy = sum(r["elixir_correct"] for r in battle) / max(1, len(battle))
    false_inputs = sum(r["accepted"] for r in nonbattle)
    coverage = len(accepted) / max(1, len(battle))
    passed = (len(battle) >= 100 and len(nonbattle) >= 20 and accuracy >= .99
              and elixir_accuracy >= .95 and false_inputs == 0 and coverage >= .8
              and len({r["recording_id"] for r in results}) >= 3)
    report = {"passed": passed, "created_at": utc(), "provenance": manifest["provenance"],
              "labels_sha256": sha256(labels), "profile_sha256": sha256(profile_dir / "profile.json"),
              "template_hashes": {p.name: sha256(p) for p in profile_dir.glob("*.png")},
              "battle_frames": len(battle), "nonbattle_frames": len(nonbattle),
              "hand_accuracy_accepted": accuracy, "elixir_within_one": elixir_accuracy,
              "false_inputs": false_inputs, "accepted_coverage": coverage,
              "frames": results}
    atomic_json(profile_dir / "validation.json", report)
    return report
