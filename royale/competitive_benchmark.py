"""Sequence perception metrics and preregistered, failure-inclusive match evaluation."""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

from royale import store
from royale.matching import associate


def wilson(wins, total, z=1.96):
    if not total:
        return None
    p, z2 = wins / total, z * z
    center = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / (1 + z2 / total)
    return [max(0., center - half), min(1., center + half)]


def percentiles(values):
    return ({"samples": len(values), "p50": float(np.percentile(values, 50)),
             "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)),
             "max": float(max(values))} if values else {"samples": 0})


def sequence_benchmark(profile_dir, labels, perception_factory=None):
    from royale.board_vision import BoardPerception
    from royale.vision import Profile
    profile_dir, labels = Path(profile_dir), Path(labels).resolve()
    manifest = store.read_json(labels, {})
    if (manifest.get("provenance") != "authorized-real-recordings"
            or not manifest.get("authorization") or not manifest.get("annotation_review")
            or not manifest.get("training_recording_ids")):
        raise ValueError("Reviewed held-out real sequences and training recording IDs are required")
    p = Profile(**store.read_json(profile_dir / "profile.json"))
    factory = perception_factory or BoardPerception
    seen, recording_ids = set(), set()
    tp = fp = fn = switches = threats = missed_threats = frames = battle = accepted = false_accepts = 0
    hand_correct = elixir_correct = 0
    distances, health_errors, tower_errors, calibration, latencies = [], [], [], [], []
    for sequence in manifest.get("sequences", []):
        recording = sequence.get("recording_id")
        if not recording or recording in recording_ids or recording in manifest["training_recording_ids"]:
            raise ValueError("Duplicate or training-overlapping sequence")
        recording_ids.add(recording)
        reader, previous, identities = factory(p, profile_dir), -float("inf"), {}
        for frame_id, row in enumerate(sequence["frames"]):
            stamp = row["timestamp"]
            if not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or stamp <= previous:
                raise ValueError("Sequence timestamps must increase")
            image_path = store.contained(labels.parent, row["path"])
            checksum = store.sha256(image_path)
            if checksum in seen:
                raise ValueError("Duplicate benchmark frame")
            seen.add(checksum)
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError("Unreadable benchmark image")
            start = time.perf_counter()
            pred = reader.process(image, frame_id, stamp)
            latencies.append((time.perf_counter() - start) * 1000)
            previous, frames = stamp, frames + 1
            if type(row.get("battle")) is not bool or "entities" not in row:
                raise ValueError("Explicit battle and complete entity annotations required")
            battle += row["battle"]
            accepted += bool(row["battle"] and pred.get("valid"))
            false_accepts += bool(not row["battle"] and pred.get("valid"))
            hand_correct += bool(row["battle"] and row.get("hand") == pred.get("hand"))
            elixir_correct += bool(row["battle"] and row.get("elixir") is not None
                                   and pred.get("elixir") is not None
                                   and abs(row["elixir"] - pred["elixir"]) <= .5)
            actual, detected = row["entities"], pred.get("entities", [])
            cost = np.full((len(actual), len(detected)), np.inf)
            for i, truth in enumerate(actual):
                for j, entity in enumerate(detected):
                    if truth["team"] == entity["team"] and truth["card"] == entity.get("card"):
                        distance = math.dist(truth["tile"], entity["tile"])
                        if distance <= 2:
                            cost[i, j] = distance
            pairs = associate(cost, 2.01)
            tp += len(pairs)
            fp += len(detected) - len(pairs)
            fn += len(actual) - len(pairs)
            matched_actual, matched_pred = {i for i, _ in pairs}, {j for _, j in pairs}
            for i, truth in enumerate(actual):
                threat = truth["team"] == "enemy" and truth["tile"][1] >= 18
                threats += threat
                missed_threats += bool(threat and i not in matched_actual)
            for i, j in pairs:
                truth, entity = actual[i], detected[j]
                distances.append(cost[i, j])
                identity = truth.get("id")
                track = entity.get("track_id")
                if identity is not None and track is not None:
                    switches += identity in identities and identities[identity] != track
                    identities[identity] = track
                if truth.get("health_fraction") is not None and entity.get("health_fraction") is not None:
                    health_errors.append(abs(truth["health_fraction"] - entity["health_fraction"]))
            for j, entity in enumerate(detected):
                calibration.append((float(np.clip(entity.get("confidence", 0), 0, 1)), int(j in matched_pred)))
            for name, truth in row.get("towers", {}).items():
                observed = pred.get("towers", {}).get(name, {})
                if observed.get("valid"):
                    tower_errors.append(abs(truth["hp"] - observed["hp"]))
    if not frames:
        raise ValueError("No benchmark frames")
    bins = []
    for index in range(10):
        pool = [(score, correct) for score, correct in calibration
                if min(9, int(score * 10)) == index]
        if pool:
            bins.append({"count": len(pool), "mean_score": float(np.mean([s for s, _ in pool])),
                         "empirical_precision": float(np.mean([c for _, c in pool]))})
    report = {"schema": "sequence-perception-v1", "created_at": store.utc(), "frames": frames,
              "recordings": len(recording_ids), "labels_sha256": store.sha256(labels),
              "profile_sha256": store.sha256(profile_dir / "profile.json"),
              "profile_assets": {f.name: store.sha256(f) for f in profile_dir.iterdir()
                                 if f.suffix in (".png", ".json") and "validation" not in f.name},
              "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
              "tp": tp, "fp": fp, "fn": fn, "identity_switches": switches,
              "missed_threats": missed_threats, "annotated_threats": threats,
              "position_error_tiles": percentiles(distances), "health_error": percentiles(health_errors),
              "tower_hp_error": percentiles(tower_errors), "perception_ms": percentiles(latencies),
              "hand_accuracy_all_battle_frames": hand_correct / max(1, battle),
              "elixir_accuracy_all_battle_frames": elixir_correct / max(1, battle),
              "coverage": accepted / max(1, battle), "false_nonbattle_accepts": false_accepts,
              "confidence_bins": bins, "authorizes_inputs": False,
              "detection_brier_score": float(np.mean([(s - c)**2 for s, c in calibration])) if calibration else None,
              "limitations": ["No strength claim; this diagnostic does not replace the input gate",
                              "HP error is conditional on available readings"]}
    if p.vision_backend == "learned":
        from royale.learned_vision import FILES, REVISION
        report["vision_models"] = {"revision": REVISION, "sha256": FILES}
    store.atomic_json(store.WORKSPACE / "exports" / "sequence-perception.json", report)
    return report


def register_protocol(path):
    protocol = store.read_json(Path(path), {})
    slots = protocol.get("matches", [])
    if (protocol.get("schema") != "competitive-protocol-v1" or not protocol.get("rules")
            or not protocol.get("permitted_environment") or not protocol.get("patch")
            or not protocol.get("level_rules") or not slots):
        raise ValueError("A fixed patch, level rules, permitted environment and match schedule are required")
    ids = set()
    for slot in slots:
        if (not slot.get("id") or slot["id"] in ids or not slot.get("opponent")
                or not slot.get("consent") or not slot.get("skill_evidence") or not slot.get("matchup")
                or slot.get("side") not in (0, 1) or not slot.get("policy_sha256")
                or len(slot["policy_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in slot["policy_sha256"])):
            raise ValueError("Each unique scheduled match needs opponent evidence, side and frozen policy hash")
        ids.add(slot["id"])
    protocol_id = store.identifier("protocol")
    directory = store.WORKSPACE / "competitive-evaluations" / protocol_id
    store.atomic_json(directory / "protocol.json", protocol)
    registration = {"id": protocol_id, "registered_at": store.utc(),
                    "sha256": store.sha256(directory / "protocol.json")}
    store.atomic_json(directory / "registration.json", registration)
    return registration


def evaluate_protocol(protocol_id, results_path):
    directory = store.contained(store.WORKSPACE / "competitive-evaluations", protocol_id)
    registration = store.read_json(directory / "registration.json", {})
    if store.sha256(directory / "protocol.json") != registration.get("sha256"):
        raise ValueError("Registered protocol changed")
    protocol = store.read_json(directory / "protocol.json")
    path = Path(results_path).resolve()
    results = store.read_json(path, {})
    rows, known = {}, {s["id"]: s for s in protocol["matches"]}
    for row in results.get("matches", []):
        identity = row.get("id")
        if identity not in known or identity in rows or row.get("policy_sha256") != known[identity]["policy_sha256"]:
            raise ValueError("Duplicate, unscheduled or changed-policy result")
        if (row.get("outcome") not in ("win", "loss", "draw", "unknown")
                or type(row.get("interrupted")) is not bool or not row.get("reviewed")
                or not row.get("started_at")):
            raise ValueError("Reviewed post-registration outcome and interruption status required")
        try:
            started = datetime.fromisoformat(row["started_at"])
            registered = datetime.fromisoformat(registration["registered_at"])
            if started.tzinfo is None or started <= registered:
                raise ValueError("Match started before registration")
        except (TypeError, ValueError) as exc:
            raise ValueError("Valid post-registration timestamp required") from exc
        evidence = store.contained(path.parent, row["evidence"])
        if store.sha256(evidence) != row.get("evidence_sha256"):
            raise ValueError("Result evidence checksum mismatch")
        rows[identity] = row
    grouped, matchups = {}, {}
    for slot in protocol["matches"]:
        row = rows.get(slot["id"], {})
        for collection, key in ((grouped, slot["policy_sha256"]),
                                (matchups, slot["policy_sha256"] + ":" + slot["matchup"])):
            bucket = collection.setdefault(key, {"scheduled": 0, "wins": 0, "losses": 0,
                                                  "draws": 0, "interrupted": 0, "missing": 0})
            bucket["scheduled"] += 1
            bucket["missing"] += not row or row.get("outcome") == "unknown"
            bucket["interrupted"] += bool(row.get("interrupted"))
            # An interrupted win is not successful autonomous play.
            if row and not row["interrupted"] and row["outcome"] in ("win", "loss", "draw"):
                bucket[{"win": "wins", "loss": "losses", "draw": "draws"}[row["outcome"]]] += 1
    for bucket in [*grouped.values(), *matchups.values()]:
        bucket["failure_inclusive_win_rate"] = bucket["wins"] / bucket["scheduled"]
        bucket["wilson_95"] = wilson(bucket["wins"], bucket["scheduled"])
    report = {"protocol": protocol_id, "protocol_sha256": registration["sha256"],
              "results_sha256": store.sha256(path), "policies": grouped, "matchups": matchups,
              "complete": len(rows) == len(known) and all(r["outcome"] != "unknown" for r in rows.values()),
              "note": "All scheduled matches remain in the denominator; descriptive intervals assume independent games"}
    store.atomic_json(directory / "report.json", report)
    return report
