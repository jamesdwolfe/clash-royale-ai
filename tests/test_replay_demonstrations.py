import copy

import cv2
import numpy as np
import pytest

from royale import replay_demonstrations as demos, store, transformer_training as training
from royale.multideck_learning import load_checkpoint
from test_league_mixture import league_pair
from test_ultimate_winners import winner_parent
from test_live_general import general_profile
from test_transformer_training import small_config


def fixture_manifest(tmp_path, vocabulary):
    p = general_profile().with_deck(sorted(c for c in vocabulary if not c.startswith("<")))
    manifest = {"schema": demos.SCHEMA, "provenance": "authorized-real-recordings",
                "authorization": "Synthetic test fixture, not real recordings",
                "annotation_review": "Synthetic fixture", "episodes": []}
    for i, split in enumerate(("train", "validation", "test")):
        image = tmp_path / f"reviewed-{split}.png"
        cv2.imwrite(str(image), np.full((20, 20, 3), i * 20, np.uint8))
        manifest["episodes"].append({
            "split": split, "battle_id": f"fixture-battle-{i}", "recording_id": f"fixture-recording-{i}",
            "perspective": 0, "player_id": f"fixture-player-{i}", "patch": "fixture", "consent": "fixture",
            "skill_evidence": "synthetic fixture only", "corpus_overlap_review": "isolated fixture",
            "controller": "human", "recording_origin": "new-human-session",
            "recorded_at": "2026-12-09T00:00:00+00:00", "deck": p.deck,
            "levels": {c: 1 for c in p.deck},
            "samples": [{"time": 1., "action_time": 1.1, "action": 0, "reviewer": "fixture",
                         "label_source": "human-reviewed", "image": image.name,
                         "image_sha256": store.sha256(image),
                         "observation": {"valid": True, "battle": True, "confidence": 1.,
                                         "hand": p.cards, "elixir": 5.,
                                         "clock": {"valid": True, "elapsed": 1.}, "events": []}}]})
    path = tmp_path / "reviewed.json"
    store.atomic_json(path, manifest)
    return path, manifest, p


@pytest.mark.parametrize("problem", [
    "unreviewed", "autoplay", "deck", "future", "private", "leakage", "checksum",
    "unreadable_hand", "bad_timing", "missing_split",
])
def test_import_rejects_unreviewed_or_leaking_examples(league_pair, tmp_path, problem):
    vocabulary = league_pair[0]["vocabulary"]
    path, manifest, p = fixture_manifest(tmp_path, vocabulary)
    episode = manifest["episodes"][0]
    sample = episode["samples"][0]
    if problem == "unreviewed":
        sample["reviewer"] = None
    elif problem == "autoplay":
        episode["controller"] = "model"
    elif problem == "deck":
        episode["deck"] = p.deck[:-1]
    elif problem == "future":
        sample["observation"]["events"] = [{"side": "enemy", "card": p.deck[0], "kind": "play",
                                            "time": 1., "tile": [2, 20]}]
    elif problem == "private":
        sample["observation"]["opponent_elixir"] = 5.
    elif problem == "leakage":
        manifest["episodes"][1]["recording_id"] = episode["recording_id"]
    elif problem == "checksum":
        sample["image_sha256"] = "0" * 64
    elif problem == "unreadable_hand":
        sample["observation"]["hand"] = []
    elif problem == "bad_timing":
        sample.update(delay_reviewed=True, delay_seconds=-1., timing_reviewer="fixture")
    else:
        manifest["episodes"].pop()
    store.atomic_json(path, manifest)
    with pytest.raises(ValueError):
        demos.import_demonstrations(path, vocabulary, p)


def test_exact_deck_reviewed_data_import_training_and_integrity(league_pair, tmp_path):
    vocabulary = league_pair[0]["vocabulary"]
    path, manifest, p = fixture_manifest(tmp_path, vocabulary)
    metadata = demos.import_demonstrations(path, vocabulary, p)
    loaded, splits = demos.load_demonstrations(metadata["id"], vocabulary, p.deck)
    assert loaded["deck"] == sorted(p.deck)
    assert splits["train"]["history"].shape == (1, 64, 7)
    assert not splits["train"]["delay_known"].any()
    config = small_config(league_pair, demonstrations=metadata["id"], target_deck=tuple(sorted(p.deck)))
    run = training.train(config)
    assert run["specialization"]["status"] == "enabled"
    assert run["specialization"]["training_rows"] == 1
    assert "reviewed_deck" in run["best_validation"]
    _, checkpoint = load_checkpoint(run["id"] + "/latest.pt")
    assert checkpoint["demonstration_manifest_sha256"] == store.sha256(
        demos.directory(metadata["id"]) / "manifest.json")
    (demos.directory(metadata["id"]) / "train.npz").write_bytes(b"broken fixture")
    with pytest.raises(ValueError, match="integrity"):
        demos.load_demonstrations(metadata["id"], vocabulary, p.deck)
