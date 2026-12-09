import copy
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from royale import multideck_data as data, multideck_learning as legacy, store
from royale import transformer_experiments as experiments, transformer_training as training
from royale.league_mixture import LeagueSampler
from royale.live_policy import AllDeckPreview, _history_tensors
from royale.transformer_policy import (AGE_SECONDS, SCHEMA, EventTransformer, model_from_checkpoint,
                                      timing_labels, timing_loss, transformer_batch)
from test_league_mixture import league_pair
from test_ultimate_winners import winner_parent
from test_live_general import general_profile


def inputs(size=2):
    history = torch.zeros(size, 64, 7)
    history[:, -10:, :] = torch.rand(size, 10, 7)
    history[:, -10:, 6] = 1
    return {"deck": torch.randint(3, 20, (size, 8)), "levels": torch.ones(size, 8),
            "clock": torch.ones(size, 1) / 2, "cards": torch.randint(3, 20, (size, 64)),
            "history": history, "position_known": history[..., 5].clone(),
            "action": torch.zeros(size, dtype=torch.long),
            "delay_bin": torch.ones(size, dtype=torch.long),
            "delay_known": torch.ones(size, dtype=torch.bool)}


def test_policy_heads_normalize_and_optional_head_keeps_identical_initial_policy():
    torch.manual_seed(90)
    plain = EventTransformer(20).eval()
    torch.manual_seed(90)
    timed = EventTransformer(20, timing_head=True).eval()
    batch = inputs()
    with torch.no_grad():
        a, _ = plain(batch)
        b, aux = timed(batch)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(a.exp().sum(-1), torch.ones(2))
    assert a.shape == (2, 4610) and aux["delay_logits"].shape == (2, 12)
    assert torch.isfinite(a).all()


def test_padding_and_future_tokens_do_not_change_earlier_encoded_positions():
    torch.manual_seed(2)
    model, batch = EventTransformer(20).eval(), inputs()
    changed = copy.deepcopy(batch)
    changed["history"][:, :54, :6] = float("nan")
    changed["cards"][:, :54] = 999999
    changed["position_known"][:, :54] = float("nan")
    with torch.no_grad():
        original = model(batch)[0]
        padded = model(changed)[0]
        torch.testing.assert_close(padded, original, atol=0, rtol=0)
        before, _ = model.encode(batch)
        changed = copy.deepcopy(batch)
        changed["history"][:, -1, :6] += .5
        after, _ = model.encode(changed)
        torch.testing.assert_close(before[:, :-2], after[:, :-2], atol=0, rtol=0)
        assert not torch.equal(before[:, -1], after[:, -1])
        empty = copy.deepcopy(batch)
        empty["history"].zero_()
        empty["position_known"].zero_()
        assert torch.isfinite(model(empty)[0]).all()


def test_timing_head_trains_and_excludes_censored_targets():
    model, batch = EventTransformer(20, timing_head=True), inputs()
    logits, aux = model(batch)
    loss = -logits[:, 0].mean() + timing_loss(aux, batch)
    loss.backward()
    assert model.timing.weight.grad.abs().sum() > 0
    assert model.blocks[0].qkv.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    batch["delay_known"].zero_()
    assert timing_loss(aux, batch).item() == 0


def test_delay_targets_stop_at_perspective_boundaries_and_skip_abilities():
    rows = np.array([[0, 0, 0, 0, 0, 1], [0, 0, 20, 0, 1, 2],
                     [0, 0, 60, 0, 2, 3], [0, 0, 80, 0, 0, 3],
                     [0, 1, 0, 0, 2, 4], [1, 0, 0, 0, 0, 5]], dtype=np.int32)
    labels = timing_labels({"rows": rows}, np.arange(len(rows)))
    assert labels["delay_seconds"].tolist() == [3, 2, 0, 0, 0, 0]
    assert labels["delay_known"].tolist() == [True, True, True, False, True, False]
    assert labels["delay_bin"][2] == 0


def test_64_events_are_recovered_from_full_shard_and_current_action_is_excluded():
    deck = list(range(3, 11))
    events = np.array([[i * 20, i % 2, deck[i % 8], 2, i % 18, i % 32]
                       for i in range(90)], dtype=np.int32)
    shard = {"rows": np.array([[0, 0, 80 * 20, 80, 2, 0]], dtype=np.int32),
             "event_start": np.array([0]), "events": events,
             "decks": np.array([[deck, deck]]), "levels": np.ones((1, 2, 8)) * 16,
             "outcomes": np.array([1]), "outcome_known": np.array([True]),
             "battle_quality": np.array([3])}
    arrays = transformer_batch(shard, np.array([0]))
    assert arrays["history"].shape == (1, 64, 7)
    assert arrays["history"][0, :, 6].sum() == 64
    assert arrays["history"][0, -1, 1] == pytest.approx(1 / AGE_SECONDS)
    assert arrays["cards"][0, 0] == events[16, 2]
    changed = copy.deepcopy(shard)
    changed["events"][80:, 2:] = 0
    for key in ("cards", "history", "deck", "clock"):
        np.testing.assert_array_equal(transformer_batch(changed, [0])[key], arrays[key])


def test_extended_live_history_matches_new_length_age_and_strict_time():
    obs = {"clock": {"valid": True, "elapsed": 100},
           "events": [{"time": i, "side": "enemy", "card": "knight", "tile": [3, 20], "kind": "play"}
                      for i in range(101)]}
    arrays = _history_tensors(obs, {"knight": 3}, history_length=64,
                             age_seconds=180, strictly_before=True)
    assert arrays["history"][0, :, 6].sum() == 64
    assert arrays["history"][0, -1, 1] == pytest.approx(1 / 180)


def test_sampler_restores_exact_batches_and_75_25_counts(league_pair):
    sampler = LeagueSampler(*league_pair, 91, .25, batch_builder=transformer_batch)
    sampler.batch(128, False)
    state = json.loads(json.dumps(sampler.state()))
    expected = sampler.batch(128, False)
    restored = LeagueSampler(*league_pair, 91, .25, batch_builder=transformer_batch)
    restored.restore(state)
    actual = restored.batch(128, False)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    assert (actual["quality_tier"] == 3).sum() == 96
    assert (actual["quality_tier"] == 2).sum() == 32
    assert actual["history"].shape[1] == 64


def small_config(pair, **options):
    settings = dict(dataset_id=pair[0]["id"], royal_dataset_id=pair[1]["id"],
                    device="cpu", steps=1, schedule_steps=4, batch_size=8, warmup_steps=0,
                    evaluation_rows=20, evaluate_every=1, dropout=0., bf16=False)
    return training.Config(**(settings | options))


def test_training_reload_live_inputs_and_exact_optimizer_continuation(league_pair):
    config = small_config(league_pair, timing_head=True)
    first = training.train(config)
    checkpoint = first["id"] + "/latest.pt"
    digest = store.sha256(legacy.checkpoint_path(checkpoint))
    continued = training.train(replace(config, steps=3, initialize=checkpoint))
    whole = training.train(replace(config, steps=3))
    _, a = legacy.load_checkpoint(continued["id"] + "/latest.pt")
    _, b = legacy.load_checkpoint(whole["id"] + "/latest.pt")
    assert a["step"] == b["step"] == 3
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], atol=1e-6, rtol=1e-5)
    assert continued["optimizer_resumed"]
    assert continued["updates_this_run"] == 2
    assert store.sha256(legacy.checkpoint_path(checkpoint)) == digest
    p = general_profile().with_deck(sorted(c for c in league_pair[0]["vocabulary"] if not c.startswith("<")))
    preview = AllDeckPreview(continued["id"] + "/best.pt")
    assert preview.inputs(p)["history"].shape == (1, 64, 7)
    result = legacy.evaluate(continued["id"] + "/best.pt", device="cpu", limit=20)
    assert result["metrics"]["timing"]["observed_next_plays"] > 0
    assert result["metrics"]["win_rate"] is None
    malformed = copy.deepcopy(a)
    malformed["config"]["age_seconds"] = 60.
    with pytest.raises(ValueError, match="contract"):
        model_from_checkpoint(malformed)
    with pytest.raises(ValueError, match="Transformer trainer"):
        legacy.validate_initialization(legacy.Config(league_pair[0]["id"]), league_pair[0], a)


def test_validation_stopping_keeps_the_best_checkpoint(league_pair, monkeypatch):
    losses = iter([3., 3., 2.9, 2.9, 2.91, 2.91, 2.92, 2.92])
    monkeypatch.setattr(training, "score_transformer",
                        lambda *a, **kw: {"balanced_cross_entropy": next(losses)})
    run = training.train(small_config(
        league_pair, steps=5, schedule_steps=5, early_stopping_patience=2,
        early_stopping_min_steps=1, early_stopping_min_delta=.01))
    assert run["step"] == 3 and run["best_step"] == 1
    assert run["stop_reason"] == "validation_plateau"
    _, best = legacy.load_checkpoint(run["id"] + "/best.pt")
    assert best["step"] == 1


@pytest.mark.parametrize("options", [
    {"hidden": 512}, {"layers": 3}, {"history_length": 16}, {"royal_fraction": .3},
    {"timing_loss_weight": float("nan")}, {"early_stopping_min_delta": float("nan")},
    {"steps": 500001}, {"dropout": 1.}, {"batch_size": 500},
])
def test_invalid_transformer_settings(options):
    with pytest.raises(ValueError):
        training.Config("uc", "rc", device="cpu", **options).validate()


def test_campaign_freezes_before_test_and_keeps_champion(league_pair, tmp_path, monkeypatch):
    ultimate, royal = league_pair
    base = legacy.train(legacy.Config(ultimate["id"], steps=1, hidden=64, batch_size=8,
                                     device="cpu", evaluation_rows=20, evaluate_every=1))
    reference = base["id"] + "/best.pt"
    store.atomic_json(store.WORKSPACE / "policy-settings.json", {"default_model": reference})
    p = general_profile().with_deck(sorted(c for c in ultimate["vocabulary"] if not c.startswith("<")))
    profile = tmp_path / "profile.json"
    store.atomic_json(profile, p.model_dump())
    output = tmp_path / "transformer.json"
    original = experiments.evaluate_reference

    def guarded(reference, manifests, split, *args):
        if split == "test":
            report = store.read_json(output)
            assert report["selection_frozen_at"] and len(report["pilots"]) == 2
            assert report["extended"]["status"] == "completed"
        return original(reference, manifests, split, *args)

    monkeypatch.setattr(experiments, "evaluate_reference", guarded)
    report = experiments.run_experiments(
        ultimate["id"], royal["id"], reference, profile, output, steps=2, pilot_steps=1,
        batch_size=8, device="cpu", evaluation_rows=20, test_rows=20)
    assert report["status"] == "completed"
    assert report["extended"]["step"] == 2 and report["extended"]["optimizer_resumed"]
    assert report["champion_unchanged"] and report["live_settings_unchanged"] and report["profile_unchanged"]
    assert not report["live_promoted"] and len(report["evaluations"]) == 4
    assert report["specialization"]["status"] == "awaiting_reviewed_human_demonstrations"
    for evaluation in report["evaluations"].values():
        for name in ("ultimate", "royal"):
            assert evaluation["sample"][name]["sample_hash"] == report["evaluations"]["champion"]["sample"][name]["sample_hash"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_parity_and_bfloat16_training_gradients():
    torch.manual_seed(7)
    cpu = EventTransformer(20, timing_head=True).eval()
    gpu = copy.deepcopy(cpu).cuda()
    batch = inputs()
    cuda = {k: v.cuda() for k, v in batch.items()}
    with torch.no_grad():
        torch.testing.assert_close(cpu(batch)[0], gpu(cuda)[0].cpu(), atol=2e-5, rtol=1e-5)
    gpu.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logp, aux = gpu(cuda)
        loss = -logp[:, 0].mean() + timing_loss(aux, cuda)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in gpu.parameters() if p.grad is not None)
