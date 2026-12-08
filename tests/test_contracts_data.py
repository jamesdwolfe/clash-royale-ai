import copy
import json

import numpy as np
import pytest

from royale import data
from royale.contracts import (COSTS, DECK, FEATURES, N_ACTIONS, History, decode_action,
                              encode_action, legal_mask, source_tile)
from royale.store import contained, sha256


def test_all_4609_actions_round_trip():
    assert decode_action(0) is None
    for action in range(1, N_ACTIONS):
        assert encode_action(*decode_action(action)) == action


@pytest.mark.parametrize("values", [(-1, 0, 0), (0, 18, 0), (0, 0, 32), (8, 0, 0), (0, 1.1, 1)])
def test_invalid_actions(values):
    with pytest.raises(ValueError):
        encode_action(*values)


def test_perspective_edges():
    assert source_tile(500, 500, "team") == (0, 31)
    assert source_tile(17500, 31500, "opponent") == (0, 31)
    assert source_tile(17500, 31500, "team") == (17, 0)
    with pytest.raises(ValueError):
        source_tile(0, float("nan"), "team")


def test_history_causal_parity_and_missingness():
    replay = History([(1., 0), (4., 2)], [3.])
    live = History([(1., 0), (4., 2)], [3.])
    np.testing.assert_array_equal(replay.features(5), live.features(5))
    assert replay.features(5).shape == (FEATURES,)
    with pytest.raises(ValueError):
        replay.features(2)
    unknown = History(enemy_known=False).features(5, False)
    assert np.all(unknown[[0, 2, 4, 13, 15, 17]] == 0)


@pytest.mark.parametrize("elixir", [None, float("nan"), -1, 0, .9])
def test_uncertain_or_unaffordable_state_allows_only_wait(elixir):
    mask = legal_mask(list(DECK[:4]), elixir)
    assert mask[0] and mask.sum() == 1


def test_legal_mask_exhaustive():
    hand = [DECK[i] for i in (0, 2, 3, 5)]
    for amount in range(11):
        mask = legal_mask(hand, amount)
        for action in np.flatnonzero(mask)[1:]:
            card, x, y = decode_action(int(action))
            assert DECK[card] in hand and COSTS[card] <= amount
            if card not in (3, 4):
                assert y >= 18
    assert legal_mask(hand, 10, confidence=.98).sum() == 1
    assert legal_mask([DECK[0]] * 4, 10).sum() == 1
    assert legal_mask(hand, 10, battle=False).sum() == 1


def test_group_splits_and_integrity(prepared):
    groups = [set(s["ids"]) for s in prepared["splits"].values()]
    assert all(groups)
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    assert prepared["counts"]["perspectives"] == prepared["counts"]["accepted_battles"] * 2
    split = data.load_split(prepared["id"], "train")
    assert np.isfinite(split["obs"]).all()
    assert split["obs"].shape[1] == FEATURES
    shard = prepared["splits"]["train"]["shards"][0]["file"]
    path = data.WORKSPACE / "prepared" / prepared["id"] / shard
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="integrity"):
        data.load_split(prepared["id"], "train")


def test_deduplication_and_quarantine(tmp_path, battles):
    duplicate = copy.deepcopy(battles[0])
    duplicate["id"] = "different-id-same-battle"
    bad = copy.deepcopy(battles[1])
    bad["events"][0]["time"] = -1
    path = tmp_path / "battles.jsonl"
    path.write_text("\n".join(json.dumps(b) for b in [*battles, duplicate, bad]), encoding="utf-8")
    manifest = data.prepare((), imports=[(path, {"license": "test", "usage_review": "synthetic fixtures"})])
    assert manifest["exclusions"]["duplicate_battle"] == 1
    assert manifest["exclusions"]["invalid_event_time"] == 1


def test_trajectory_outcome_and_no_label_leak(battles):
    own = list(data.trajectory(battles[0], "team"))
    enemy = list(data.trajectory(battles[0], "opponent"))
    assert own[-1][2] == -enemy[-1][2]
    play = next(row for row in own if row[1] > 0)
    assert play[0][1] == 0  # Own count excludes the current supervised action.
    assert sum(bool(row[4]) for row in own) == 1
    assert all(row[5] > 0 for row in own)


def test_empty_data_fails_visibly(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty"):
        data.prepare((), imports=[(path, {"license": "test", "usage_review": "synthetic fixtures"})])


def test_paths_stay_inside_workspace(tmp_path):
    with pytest.raises(ValueError):
        contained(tmp_path, "../outside")
    with pytest.raises(ValueError):
        contained(tmp_path, str(tmp_path.parent))
