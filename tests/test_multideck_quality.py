import copy

import numpy as np
import pytest
import torch

from royale import multideck_data as data, multideck_learning as learning, store
from royale.multideck_quality import demonstration_weights, prepare_quality, replay_tier
from royale.replay_adapters import validate


@pytest.fixture
def quality_corpus(battles):
    records = []
    for i, battle in enumerate(battles):
        deck = sorted(battle["decks"]["team"])
        records.append(validate({
            "id": battle["id"], "source": "il-1115", "decks": [deck, deck],
            "levels": [[16] * 8, [16] * 8], "crowns": [0, 1],
            "outcome": None if i % 3 == 0 else -1, "forms_known": True,
            "quality_tier": i % 5,
            "events": [
                {"tick": 20 + i, "side": 0, "kind": 2, "card": deck[0],
                 "x": 2500, "y": 5500, "order": 0},
                {"tick": 350, "side": 1, "kind": 2, "card": deck[1],
                 "x": 14500, "y": 24500, "order": 1},
            ],
        }))
    manifest = data.prepare_all(
        sources=("il-1115",), iterators={"il-1115": iter((b, None) for b in records)},
        source_manifests=[{"id": "il-1115", "license": "synthetic-test-only"}], shard_battles=16)
    child = prepare_quality(manifest["id"], battles=iter((b, None) for b in records))
    return manifest, child, records


def test_quality_requires_supported_consistent_metadata():
    row = {"game_mode": "Ranked", "ranked_league": "Ultimate Champion"}
    payload = {"collection_battle": {"league": "Ultimate Champion"}}
    assert replay_tier(row, payload) == 3
    assert replay_tier(row, {}) == 0
    assert replay_tier(row, {"collection_battle": {"league": "Royal Champion"}}) == 0
    assert replay_tier({"game_mode": "Ladder", "rating": 10000}, {}) == 0
    row = {"game_mode": "Grand Challenge", "challenge_wins_after": 11}
    payload = {"collection_battle": {"challenge_type": "grand", "challenge_wins_after": 11}}
    assert replay_tier(row, payload) == 4
    row["challenge_wins_after"] = 9
    assert replay_tier(row, payload) == 0


def test_bounded_weights_keep_losers_unknowns_and_lower_leagues():
    arrays = {"perspective_outcome": np.array([1, 1, 1, -1, 0, 2, -1]),
              "quality_tier": np.array([3, 0, 1, 3, 3, 3, 0])}
    np.testing.assert_array_equal(demonstration_weights(arrays), [3, 1.5, 1.5, 1, 1, 1, 1])


def test_enrichment_preserves_all_data_and_split_lineage(quality_corpus):
    parent, child, _ = quality_corpus
    assert parent["counts"] == child["counts"]
    assert parent["unique_decks"] == child["unique_decks"]
    assert parent["vocabulary"] == child["vocabulary"]
    for split in parent["splits"]:
        assert parent["splits"][split]["hash"] == child["splits"][split]["hash"]
        for original, enriched in zip(parent["splits"][split]["shards"], child["splits"][split]["shards"]):
            assert original["sha256"] == enriched["sha256"]
            loaded = data.load_shard(data.dataset_dir(child["id"]), enriched)
            assert len(loaded["battle_quality"]) == len(loaded["decks"])
    counts = child["demonstration_quality"]["coverage"]["train"]
    assert counts["high_league_winner_perspectives"] > 0
    assert 0 < counts["row_weight_effective_sample_size"] <= counts["rows"]


def test_quality_metadata_integrity_is_checked(quality_corpus):
    _, child, _ = quality_corpus
    descriptor = child["splits"]["train"]["shards"][0]
    directory = data.dataset_dir(child["id"])
    (directory / descriptor["quality_file"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="quality metadata"):
        data.load_shard(directory, descriptor)
    with pytest.raises(ValueError, match="quality metadata"):
        learning.CorpusSampler(directory, child["splits"]["train"]["shards"], 42)


def test_winner_perspective_and_metadata_never_enter_policy(quality_corpus):
    _, child, _ = quality_corpus
    shard = data.load_shard(data.dataset_dir(child["id"]), child["splits"]["train"]["shards"][0])
    arrays = data.batch_arrays(shard, np.arange(len(shard["rows"])), False)
    rows = shard["rows"]
    for b in range(len(shard["decks"])):
        for side in (0, 1):
            values = arrays["perspective_outcome"][(rows[:, 0] == b) & (rows[:, 1] == side)]
            assert len(set(values)) == 1
            assert values[0] == (-1 * (1 - 2 * side) if shard["outcome_known"][b] else 2)
    model = learning.DeckPolicy(len(child["vocabulary"]), 64).eval()
    changed = copy.deepcopy(arrays)
    changed["perspective_outcome"][:] = 1
    changed["quality_tier"][:] = 4
    with torch.inference_mode():
        torch.testing.assert_close(model(learning.tensors(arrays, "cpu"))[0],
                                   model(learning.tensors(changed, "cpu"))[0])


def test_mirror_is_consistent_involution_and_keeps_padding(quality_corpus):
    _, child, _ = quality_corpus
    shard = data.load_shard(data.dataset_dir(child["id"]), child["splits"]["train"]["shards"][0])
    arrays = data.batch_arrays(shard, np.arange(len(shard["rows"])))
    original = copy.deepcopy(arrays)
    selected = np.ones(len(arrays["action"]), dtype=bool)
    mirrored = learning.mirror_batch(arrays, selected)
    restored = learning.mirror_batch(mirrored, selected)
    for key in arrays:
        np.testing.assert_allclose(restored[key], arrays[key], atol=1e-7)
        np.testing.assert_array_equal(original[key], arrays[key])
    plays = arrays["action"] >= 2
    np.testing.assert_array_equal((arrays["action"][plays] - 2) // 576,
                                  (mirrored["action"][plays] - 2) // 576)
    np.testing.assert_array_equal(mirrored["action"][plays] - arrays["action"][plays],
                                  17 - 2 * ((arrays["action"][plays] - 2) % 18))
    assert not mirrored["history"][mirrored["history"][:, :, -1] == 0].any()


def test_cosine_schedule_and_invalid_settings():
    cfg = learning.Config("synthetic", device="cpu", steps=100, warmup_steps=10, lr_schedule="cosine")
    assert learning.learning_rate_at(cfg, 1) == pytest.approx(cfg.learning_rate / 10)
    assert learning.learning_rate_at(cfg, 10) == pytest.approx(cfg.learning_rate)
    assert learning.learning_rate_at(cfg, 100) == pytest.approx(cfg.learning_rate * .1)
    for settings in ({"expert_weight": float("nan")}, {"expert_weight": 9},
                     {"mirror_probability": -1}, {"card_loss_weight": float("nan")},
                     {"lr_schedule": "invalid"}, {"warmup_steps": -1}):
        with pytest.raises(ValueError):
            learning.Config("synthetic", device="cpu", **settings).validate()


def test_quality_training_and_parent_comparison_round_trip(quality_corpus):
    parent, child, _ = quality_corpus
    common = dict(device="cpu", steps=2, batch_size=8, hidden=64,
                  evaluation_rows=60, evaluate_every=1)
    base = learning.train(learning.Config(parent["id"], **common))
    reference = base["id"] + "/best.pt"
    before = store.sha256(learning.checkpoint_path(reference))
    run = learning.train(learning.Config(
        child["id"], **common, initialize=reference, allow_parent_initialize=True,
        quality_weighting=True, mirror_probability=.5, lr_schedule="cosine", card_loss_weight=.25))
    assert run["selection_metric"] == "quality_balanced_cross_entropy"
    model, checkpoint = learning.load_checkpoint(run["id"] + "/best.pt")
    assert checkpoint["step"] == run["best_step"]
    assert checkpoint["best_loss"] <= run["initial_validation"]["quality_balanced_cross_entropy"]
    report = learning.evaluate(run["id"] + "/best.pt", limit=100, device="cpu")
    baseline = learning.evaluate(reference, limit=100, device="cpu", dataset_id=child["id"])
    assert baseline["sample"] == report["sample"]
    assert report["metrics"]["by_quality"]["high_league_winners"]["decisions"] > 0
    assert report["metrics"]["win_rate"] is None
    assert store.sha256(learning.checkpoint_path(reference)) == before


def test_missing_quality_matches_fail_closed(quality_corpus):
    parent, _, records = quality_corpus
    with pytest.raises(ValueError, match="match every"):
        prepare_quality(parent["id"], battles=iter((b, None) for b in records[:1]))
