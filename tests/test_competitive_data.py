import copy
from datetime import datetime, timedelta, timezone
import json

import cv2
import numpy as np
import pytest

from royale import store
from royale.competitive_benchmark import evaluate_protocol, register_protocol, sequence_benchmark, wilson
from royale.demonstrations import SCHEMA, import_demonstrations, load_split
from royale.simulator import Sandbox
from test_live_general import general_profile


def demo_manifest(tmp_path):
    manifest = {"schema": SCHEMA, "provenance": "authorized-real-recordings",
                "authorization": "Synthetic isolated validation fixture, not a real expert recording",
                "annotation_review": "Test fixture only", "episodes": []}
    for i, split in enumerate(("train", "validation", "test")):
        env = Sandbox(i)
        image = tmp_path / f"demo-{i}.png"
        cv2.imwrite(str(image), np.full((30, 30, 3), 50 + i, np.uint8))
        manifest["episodes"].append({
            "split": split, "battle_id": f"fixture-{i}", "recording_id": f"recording-{i}",
            "perspective": 0, "patch": "synthetic-fixture", "player_id": f"fixture-player-{i}",
            "skill_evidence": "synthetic test only", "consent": "fixture",
            "deck": list(env.profile.deck), "costs": env.profile.costs,
            "result": {"outcome": 1, "time": 10, "reviewed": True},
            "samples": [{"time": 0, "action_time": .1, "action": 0, "observation": env.observe(),
                         "image": image.name, "image_sha256": store.sha256(image), "label_source": "human-reviewed"}]})
    path = tmp_path / "manifest.json"
    store.atomic_json(path, manifest)
    return path, manifest


def test_reviewed_import_preserves_split_lineage_and_ignores_supplied_beliefs(tmp_path):
    path, manifest = demo_manifest(tmp_path)
    manifest["episodes"][0]["samples"][0]["observation"]["opponent_belief"] = {"enemy_hand": ["giant"]}
    store.atomic_json(path, manifest)
    result = import_demonstrations(path)
    assert result["splits"]["train"]["episodes"] == 1
    rows = load_split(result["id"], "train")
    belief = rows[0]["samples"][0]["observation"]["opponent_belief"]
    assert "enemy_hand" not in belief and not belief["events_complete"]
    split_path = store.WORKSPACE / "demonstrations" / result["id"] / "test.json"
    split_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        load_split(result["id"], "test")


@pytest.mark.parametrize("problem", ["split", "future", "prediction", "checksum", "private", "illegal", "nonfinite"])
def test_demo_import_rejects_leakage_unreviewed_and_invalid_inputs(tmp_path, problem):
    path, manifest = demo_manifest(tmp_path)
    sample = manifest["episodes"][0]["samples"][0]
    if problem == "split":
        manifest["episodes"][1]["battle_id"] = manifest["episodes"][0]["battle_id"]
    elif problem == "future":
        sample["observation"]["events"] = [{"side": "own", "card": "knight", "time": 1}]
    elif problem == "prediction":
        sample["label_source"] = "perception predictions"
    elif problem == "checksum":
        sample["image_sha256"] = "0" * 64
    elif problem == "private":
        sample["observation"]["enemy_elixir"] = 5
    elif problem == "illegal":
        sample["action"] = 1
    else:
        sample["observation"]["entities"] = [{"visible": True, "tile": [float("nan"), 2],
                                              "confidence": 1, "team": "enemy", "card": "giant"}]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        import_demonstrations(path)


def test_protocol_counts_interruption_and_missing_match_as_nonwins(tmp_path):
    policy = "a" * 64
    protocol = {"schema": "competitive-protocol-v1", "rules": "friendly fixture",
                "permitted_environment": "isolated synthetic test", "patch": "fixture", "level_rules": "equal",
                "matches": [{"id": str(i), "opponent": "fixture", "consent": "test",
                             "skill_evidence": "fixture", "matchup": "mirror", "side": i % 2,
                             "policy_sha256": policy} for i in range(3)]}
    path = tmp_path / "protocol.json"
    store.atomic_json(path, protocol)
    registered = register_protocol(path)
    evidence = tmp_path / "result.txt"
    evidence.write_text("synthetic result evidence", encoding="utf-8")
    result = {"matches": [{"id": str(i), "policy_sha256": policy, "outcome": "win",
                           "interrupted": bool(i), "reviewed": True,
                           "started_at": (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat(),
                           "evidence": evidence.name, "evidence_sha256": store.sha256(evidence)}
                          for i in range(2)]}
    results = tmp_path / "results.json"
    store.atomic_json(results, result)
    report = evaluate_protocol(registered["id"], results)
    assert report["policies"][policy]["failure_inclusive_win_rate"] == pytest.approx(1 / 3)
    assert report["policies"][policy]["interrupted"] == 1
    assert report["policies"][policy]["missing"] == 1 and not report["complete"]
    result["matches"][0]["started_at"] = "invalid"
    store.atomic_json(results, result)
    with pytest.raises(ValueError, match="timestamp"):
        evaluate_protocol(registered["id"], results)
    protocol_path = store.WORKSPACE / "competitive-evaluations" / registered["id"] / "protocol.json"
    protocol_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        evaluate_protocol(registered["id"], results)
    assert wilson(0, 0) is None
    assert wilson(0, 10)[1] > 0 and wilson(10, 10)[0] < 1


def test_sequence_metrics_include_false_positives_missed_threats_and_id_switches(tmp_path):
    directory = tmp_path / "profile"
    directory.mkdir()
    p = general_profile()
    store.atomic_json(directory / "profile.json", p.model_dump())
    truth = {"id": "target", "card": "giant", "team": "enemy", "tile": [3, 22], "health_fraction": .5}
    rows = []
    for i in range(3):
        image = tmp_path / f"frame-{i}.png"
        cv2.imwrite(str(image), np.full((600, 300, 3), i, np.uint8))
        rows.append({"path": image.name, "timestamp": i + 1, "battle": True,
                     "hand": p.cards, "elixir": 5, "entities": [truth]})
    manifest = {"provenance": "authorized-real-recordings", "authorization": "synthetic fixture",
                "annotation_review": "fixture", "training_recording_ids": ["train"],
                "sequences": [{"recording_id": "held-out", "frames": rows}]}
    labels = tmp_path / "labels.json"
    store.atomic_json(labels, manifest)

    class Reader:
        def __init__(self, *args):
            self.calls = 0

        def process(self, frame, frame_id, timestamp):
            self.calls += 1
            detected = [{**truth, "track_id": self.calls, "confidence": .9}] if self.calls < 3 else []
            return {"valid": True, "entities": detected + [{"team": "own", "card": "knight",
                     "tile": [10, 24], "confidence": .6}], "hand": p.cards, "elixir": 5}

    report = sequence_benchmark(directory, labels, Reader)
    assert report["tp"] == 2 and report["fp"] == 3 and report["fn"] == 1
    assert report["identity_switches"] == 1 and report["missed_threats"] == 1
    assert report["hand_accuracy_all_battle_frames"] == 1
    assert report["authorizes_inputs"] is False and report["perception_ms"]["samples"] == 3
    manifest["sequences"][0]["recording_id"] = "train"
    store.atomic_json(labels, manifest)
    with pytest.raises(ValueError, match="overlapping"):
        sequence_benchmark(directory, labels, Reader)
