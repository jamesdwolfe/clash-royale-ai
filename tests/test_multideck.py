import copy
import hashlib

import httpx
import numpy as np
import pytest
import torch

from royale import multideck_data as data, multideck_learning as learning, store
from royale.replay_adapters import (battle_fingerprint, card_slot, cochon_battle, il_battle,
                                    native_coordinates, outcome, validate)
from royale.replay_sources import download_file, fetch_bulk


@pytest.fixture
def all_deck_battles(battles):
    result = []
    for i, b in enumerate(battles):
        decks = [sorted(b["decks"][s]) for s in ("team", "opponent")]
        if i % 2:
            decks = [[c.replace("hog-rider", "giant") for c in d] for d in decks]
        events = [{"tick": 20 + i * 2, "side": 0, "kind": 2, "card": decks[0][i % 8],
                   "x": 2500, "y": 5500, "order": 0},
                  {"tick": 350, "side": 1, "kind": 2, "card": decks[1][2],
                   "x": 14500, "y": 24500, "order": 1},
                  {"tick": 450, "side": 0, "kind": 1, "card": "<ability>",
                   "x": -1, "y": -1, "order": 2}]
        result.append(validate({"id": b["id"], "source": "il-1115", "decks": decks,
                                "levels": [[16] * 8, [16] * 8], "events": events,
                                "crowns": [0, 1], "outcome": -1 if i % 3 else None, "forms_known": True}))
    return result


@pytest.fixture
def all_prepared(all_deck_battles):
    return data.prepare_all(
        sources=("il-1115",), iterators={"il-1115": iter((b, None) for b in all_deck_battles)},
        source_manifests=[{"id": "il-1115", "license": "synthetic-test-only"}], shard_battles=16)


def test_coordinates_honor_inversion_not_side():
    assert native_coordinates(8499, 500, 1) == (9501, 500)
    assert native_coordinates(8499, 500, 0) == (8499, 31500)
    assert data.encode_play(0, 500, 500, 0) == 2 + 31 * 18
    assert data.encode_play(0, 17500, 31500, 1) == 2 + 31 * 18
    with pytest.raises(ValueError):
        native_coordinates(8500, 8500, 2)


def test_forms_and_unknown_tiebreaks():
    assert card_slot("skeletons", ["skeletons-ev1", "giant"]) == 0
    assert card_slot("mini-pekka", ["giant", "mini-pekka-hero"]) == 1
    with pytest.raises(ValueError):
        card_slot("skeletons", ["skeletons", "skeletons-ev1"])
    assert outcome(None, [1, 1]) is None
    assert outcome("victory", [1, 1]) == 1
    assert outcome("draw", [0, 0]) == 0


def test_mirrored_cross_source_dedup(all_deck_battles):
    first = all_deck_battles[0]
    mirror = copy.deepcopy(first)
    mirror["id"] = "release-local-id"
    mirror["source"] = "il-replay"
    mirror["decks"].reverse()
    for e in mirror["events"]:
        e["side"] = 1 - e["side"]
    assert battle_fingerprint(first) == battle_fingerprint(mirror)
    m = data.prepare_all(
        sources=("il-1115", "il-replay"),
        iterators={"il-1115": iter((b, None) for b in all_deck_battles),
                   "il-replay": iter([(mirror, None), (None, "bad-record")])},
        source_manifests=[{"license": "synthetic-test-only"}])
    assert m["counts"]["duplicate_battles"] == 1
    assert m["rejections"]["bad-record"] == 1
    groups = []
    for split in m["splits"].values():
        groups.append(set(fp for s in split["shards"]
                          for fp in data.load_shard(data.dataset_dir(m["id"]), s)["fingerprints"]))
    assert all(groups) and not groups[0] & groups[1] and not groups[0] & groups[2]


def test_causal_observations_and_transition_boundaries(all_deck_battles):
    b = all_deck_battles[1]
    b["fingerprint"] = battle_fingerprint(b)
    shard = data.make_shard([b], {"<pad>": 0, "<ability>": 1, "<unknown>": 2})
    rows = shard["rows"]
    first_play = np.flatnonzero(rows[:, 4] >= 2)[0]
    before = data.batch_arrays(shard, [first_play])
    assert not before["history"].any()
    assert not before["cards"].any()
    assert before["next_cards"].any()
    ids = np.arange(len(rows))
    batch = data.batch_arrays(shard, ids)
    assert batch["done"].sum() == 2
    assert sorted(batch["reward"][batch["done"] == 1]) == [-1, 1]
    assert np.all(rows[rows[:, 5], 0:2] == rows[:, 0:2])
    assert np.all(batch["dt"] > 0)


def test_research_acknowledgement_is_explicit():
    with pytest.raises(ValueError, match="acknowledge"):
        fetch_bulk("il-replay")
    with pytest.raises(ValueError):
        fetch_bulk("tv-royale", True)


def test_raw_parser_keeps_unknown_ability():
    deck = ["giant", "knight", "archers", "arrows", "zap", "cannon", "goblins", "skeletons"]
    html = "".join(f'<img data-card="{c}" data-s="{s}">' for s in ("blue", "red") for c in deck)
    html += '<a href="/replay?team_crowns=1&amp;opponent_crowns=0">result</a>'
    for tick, side, color, card, ability, y in [(20, "t", "blue", "giant", 0, 500),
                                              (40, "o", "red", "knight", 0, 31500),
                                              (60, "t", "blue", "_invalid", 1, "")]:
        html += f'<img data-card="{card}" data-s="{color}" data-t="{tick}" data-ability="{ability}">'
        html += f'<div data-c="{card}" data-s="{side}" data-t="{tick}" data-i="1" data-x="8500" data-y="{y}"></div>'
    b = cochon_battle({"payload": {"html": html}}, "synthetic")
    assert len(b["events"]) == 3 and b["events"][-1]["card"] == "<ability>"
    assert b["outcome"] == 1 and not b["forms_known"]


def test_factorized_policy_is_normalized(all_prepared):
    d = data.load_shard(data.dataset_dir(all_prepared["id"]), all_prepared["splits"]["train"]["shards"][0])
    arrays = data.batch_arrays(d, np.arange(8))
    model = learning.DeckPolicy(len(all_prepared["vocabulary"]), 64)
    log_prob, q = model(learning.tensors(arrays, "cpu"))
    torch.testing.assert_close(log_prob.exp().sum(-1), torch.ones(8))
    assert q.shape == log_prob.shape == (8, data.N_ACTIONS)
    assert (learning.choose(log_prob) < data.N_ACTIONS).all()


def test_cpu_bc_cql_round_trip_and_integrity(all_prepared):
    cfg = dict(dataset_id=all_prepared["id"], device="cpu", steps=2, batch_size=8,
               hidden=64, evaluation_rows=40, evaluate_every=2)
    bc = learning.train(learning.Config(**cfg))
    ref = bc["id"] + "/best.pt"
    model, ck = learning.load_checkpoint(ref)
    assert ck["step"] == 2 and ck["schema"] == data.SCHEMA
    rl = learning.train(learning.Config(**cfg, algorithm="bc_cql", initialize=ref))
    assert np.isfinite(rl["history"][-1]["td_loss"])
    report = learning.evaluate(rl["id"] + "/best.pt", limit=80, device="cpu")
    assert report["metrics"]["win_rate"] is None
    assert report["sample"]["evaluated_rows"] == 80
    assert report["split_hash"] == all_prepared["splits"]["test"]["hash"]
    learning.checkpoint_path(ref).write_bytes(b"broken")
    with pytest.raises(ValueError, match="integrity"):
        learning.load_checkpoint(ref)


def test_unknown_outcomes_are_flagged_for_bc_only(all_deck_battles):
    b = all_deck_battles[0]
    b["fingerprint"] = battle_fingerprint(b)
    shard = data.make_shard([b], {"<pad>": 0, "<ability>": 1, "<unknown>": 2})
    batch = data.batch_arrays(shard, np.arange(len(shard["rows"])))
    assert not batch["reward_known"].any()


def test_sample_is_fixed_and_sampler_visits_all_shards(all_prepared):
    directory = data.dataset_dir(all_prepared["id"])
    shards = all_prepared["splits"]["train"]["shards"]
    _, plan1 = learning.evaluation_data(directory, shards, 30, 123)
    _, plan2 = learning.evaluation_data(directory, shards, 30, 123)
    assert plan1 == plan2
    sampler = learning.CorpusSampler(directory, shards, 123, block_steps=1)
    for _ in shards:
        sampler.batch(8, False)
    assert len(sampler.visited) == len(shards)


def test_bounded_download_resumes_and_verifies(tmp_path):
    body = b"0123456789" * 100
    target = tmp_path / "shard.parquet"
    target.with_name(target.name + ".partial").write_bytes(body[:400])
    requested = []

    def handler(request):
        start, end = map(int, request.headers["range"].removeprefix("bytes=").split("-"))
        requested.append((start, end))
        return httpx.Response(206, content=body[start:end + 1],
                              headers={"Content-Range": f"bytes {start}-{end}/{len(body)}"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_file(client, "https://example.test/shard", target,
                               hashlib.sha256(body).hexdigest(), len(body))
    assert target.read_bytes() == body and result["bytes"] == len(body)
    assert requested == [(400, 999)]


def test_bad_download_does_not_replace_existing_file(tmp_path):
    target = tmp_path / "shard"
    target.write_bytes(b"previous")
    with httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(206, content=b"bad", headers={"Content-Range": "bytes 0-2/3"}))) as client:
        with pytest.raises(ValueError, match="hash"):
            download_file(client, "https://example.test/shard", target, "0" * 64, 3)
    assert target.read_bytes() == b"previous"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware unavailable")
def test_all_deck_cuda_checkpoint_and_cpu_parity(all_prepared):
    run = learning.train(learning.Config(all_prepared["id"], steps=2, batch_size=8, hidden=64,
                                        evaluation_rows=40, evaluate_every=2))
    cpu, _ = learning.load_checkpoint(run["id"] + "/best.pt", "cpu")
    gpu, _ = learning.load_checkpoint(run["id"] + "/best.pt", "cuda:0")
    shard = data.load_shard(data.dataset_dir(all_prepared["id"]),
                           all_prepared["splits"]["train"]["shards"][0])
    arrays = data.batch_arrays(shard, np.arange(8), False)
    with torch.inference_mode():
        torch.testing.assert_close(cpu(learning.tensors(arrays, "cpu"))[0],
                                   gpu(learning.tensors(arrays, "cuda:0"))[0].cpu(),
                                   rtol=1e-4, atol=1e-5)
    assert "NVIDIA" in run["device_name"]
