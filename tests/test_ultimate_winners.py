import copy
import hashlib

import numpy as np
import pytest
import torch

from royale import multideck_data as data, multideck_learning as learning, store
from royale.multideck_quality import prepare_quality
from royale.replay_adapters import validate
from royale.ultimate_winners import prepare_winners, winner_perspectives


@pytest.fixture
def winner_parent(battles):
    records = []
    for i, battle in enumerate(battles):
        deck = sorted(battle["decks"]["team"])
        records.append(validate({
            "id": battle["id"], "source": "il-1115", "decks": [deck, deck],
            "levels": [[16] * 8, [16] * 8], "crowns": [1, 1], "forms_known": True,
            "outcome": [1, -1, 0, None, 1, -1][i % 6],
            "quality_tier": [3, 3, 3, 3, 2, 4][i % 6],
            "events": [
                {"tick": 20 + i, "side": 0, "kind": 2, "card": deck[0],
                 "x": 2500, "y": 5500, "order": 0},
                {"tick": 350, "side": 1, "kind": 2, "card": deck[1],
                 "x": 14500, "y": 24500, "order": 1},
                {"tick": 400, "side": 0, "kind": 2, "card": deck[2],
                 "x": 4500, "y": 7500, "order": 2},
            ],
        }))
    parent = data.prepare_all(
        sources=("il-1115",), iterators={"il-1115": iter((b, None) for b in records)},
        source_manifests=[{"id": "il-1115", "license": "synthetic-test-only"}], shard_battles=16)
    return prepare_quality(parent["id"], battles=iter((b, None) for b in records))


def test_strict_tier_source_and_actor_selection():
    shard = {
        "decks": np.zeros((9, 2, 8)),
        "battle_quality": np.array([3, 3, 3, 3, 2, 4, 0, 3, 3], dtype=np.uint8),
        "outcomes": np.array([1, -1, 0, 1, 1, 1, 1, 1, -1], dtype=np.int8),
        "outcome_known": np.array([True, True, True, False, True, True, True, True, True]),
        "sources": np.array([0, 0, 0, 0, 0, 0, 0, 1, 2]),
    }
    assert np.argwhere(winner_perspectives(shard)).tolist() == [[0, 0], [1, 1]]
    shard["outcomes"][0] = 2
    with pytest.raises(ValueError, match="outcome"):
        winner_perspectives(shard)
    del shard["battle_quality"]
    with pytest.raises(ValueError, match="quality"):
        winner_perspectives(shard)


def test_preparation_keeps_only_whole_winners_without_changing_observations(winner_parent):
    parent = winner_parent
    before = store.sha256(data.dataset_dir(parent["id"]) / "manifest.json")
    child = prepare_winners(parent["id"])
    assert child["vocabulary"] == parent["vocabulary"]
    assert child["counts"]["accepted_battles"] == child["counts"]["perspectives"] == 40
    assert child["selection"]["excluded_battles"]["draw"] == 20
    assert child["selection"]["excluded_battles"]["unknown_outcome"] == 20
    assert child["selection"]["excluded_battles"]["other_or_unknown_league"] == 40
    assert child["demonstration_quality"]["version"] == "ultimate-champion-winners-v1"
    seen, sides = set(), set()
    for split in child["splits"]:
        originals = {s["file"]: s for s in parent["splits"][split]["shards"]}
        for descriptor in child["splits"][split]["shards"]:
            original = data.load_shard(data.dataset_dir(parent["id"]), originals[descriptor["parent_file"]])
            selected = winner_perspectives(original)
            old_ids = np.flatnonzero(selected[original["rows"][:, 0], original["rows"][:, 1]])
            projected = data.load_shard(data.dataset_dir(child["id"]), descriptor)
            old_arrays = data.batch_arrays(original, old_ids)
            new_arrays = data.batch_arrays(projected, np.arange(len(projected["rows"])))
            for key in old_arrays:
                np.testing.assert_array_equal(new_arrays[key], old_arrays[key])
            assert np.all(new_arrays["perspective_outcome"] == 1)
            assert np.all(new_arrays["quality_tier"] == 3)
            assert "sampling_weight" not in projected and "cohort" not in projected
            rows = projected["rows"]
            np.testing.assert_array_equal(rows[rows[:, 5], :2], rows[:, :2])
            assert new_arrays["done"].sum() == len(projected["decks"])
            assert set(new_arrays["reward"][new_arrays["done"] == 1]) == {1}
            history = new_arrays["history"]
            assert ((history[:, :, 0] == 0) & (history[:, :, -1] > 0)).any()
            assert set(projected["events"][:, 1]) == {0, 1}
            fingerprints = set(projected["fingerprints"].tolist())
            assert not seen & fingerprints
            seen.update(fingerprints)
            sides.update(rows[:, 1].tolist())
    assert sides == {0, 1}
    assert len(seen) == 40
    assert store.sha256(data.dataset_dir(parent["id"]) / "manifest.json") == before
    audit = store.read_json(data.dataset_dir(child["id"]) / "lineage-audit.json")
    assert audit["status"] == "PASS"
    with pytest.raises(ValueError, match="broad corpus"):
        prepare_winners(child["id"])


def test_corrupt_quality_sidecar_is_rejected(winner_parent):
    descriptor = winner_parent["splits"]["train"]["shards"][0]
    path = data.dataset_dir(winner_parent["id"]) / descriptor["quality_file"]
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="quality metadata"):
        prepare_winners(winner_parent["id"])


def test_wrong_parent_split_hash_is_rejected(winner_parent):
    parent = copy.deepcopy(winner_parent)
    parent["splits"]["train"]["hash"] = "0" * 64
    store.atomic_json(data.dataset_dir(parent["id"]) / "manifest.json", parent)
    with pytest.raises(ValueError, match="split hash"):
        prepare_winners(parent["id"])


def test_empty_winner_split_is_rejected(winner_parent):
    parent = copy.deepcopy(winner_parent)
    parent["splits"]["validation"]["shards"] = []
    parent["splits"]["validation"]["hash"] = hashlib.sha256(b"").hexdigest()
    store.atomic_json(data.dataset_dir(parent["id"]) / "manifest.json", parent)
    with pytest.raises(ValueError, match="nonempty"):
        prepare_winners(parent["id"])


def test_overlapping_parent_splits_are_rejected(winner_parent):
    parent = copy.deepcopy(winner_parent)
    parent["splits"]["test"] = copy.deepcopy(parent["splits"]["train"])
    store.atomic_json(data.dataset_dir(parent["id"]) / "manifest.json", parent)
    with pytest.raises(ValueError, match="overlapping"):
        prepare_winners(parent["id"])


def test_winner_only_training_and_reload(winner_parent):
    child = prepare_winners(winner_parent["id"])
    run = learning.train(learning.Config(
        child["id"], steps=2, batch_size=8, hidden=64, device="cpu",
        evaluation_rows=100, evaluate_every=1, mirror_probability=.5))
    _, checkpoint = learning.load_checkpoint(run["id"] + "/best.pt")
    assert run["initialization"] == "random"
    assert checkpoint["step"] == run["best_step"]
    report = learning.evaluate(run["id"] + "/best.pt", device="cpu", limit=100)
    metrics = report["metrics"]
    assert metrics["by_quality"]["winners"]["decisions"] == metrics["decisions"]
    assert metrics["by_quality"]["ultimate_champion_winners"]["decisions"] == metrics["decisions"]
    assert metrics["win_rate"] is None and not checkpoint["live_compatible"]
    assert checkpoint["dataset_selection"]["league"] == "Ultimate Champion"


@pytest.mark.parametrize("losses,patience,delta,steps,expected_step,best_step", [
    ([3.0, 2.98, 2.981, 2.979], 2, .01, 10, 3, 3),
    ([3.0, 2.994, 2.988, 2.987, 2.986], 2, .01, 10, 4, 4),
    ([3.0, 3.01, 3.02], 2, .01, 10, 2, 0),
    ([3.0, 2.98, 2.99, 2.985], 2, .01, 10, 3, 1),
    ([3.0, 2.99, 2.98, 2.97], 0, .01, 3, 3, 3),
    ([3.0, 2.99, 2.98, 2.97], 1, 0.0, 3, 3, 3),
])
def test_validation_stopping_keeps_best_winner_checkpoint(
        winner_parent, monkeypatch, losses, patience, delta, steps, expected_step, best_step):
    child = prepare_winners(winner_parent["id"])
    settings = dict(dataset_id=child["id"], batch_size=8, hidden=64, device="cpu",
                    evaluation_rows=40, evaluate_every=1)
    base = learning.train(learning.Config(**settings, steps=1))
    reference = base["id"] + "/best.pt"
    before = store.sha256(learning.checkpoint_path(reference))
    sequence = iter(losses)
    monkeypatch.setattr(learning, "score", lambda *a, **kw: {"balanced_cross_entropy": next(sequence)})
    run = learning.train(learning.Config(
        **settings, steps=steps, initialize=reference,
        early_stopping_patience=patience, early_stopping_min_delta=delta))
    assert run["step"] == expected_step
    assert run["best_step"] == best_step
    assert run["status"] == "completed"
    assert run["stopped_early"] == (expected_step < steps)
    assert run["stop_reason"] == ("validation_plateau" if expected_step < steps else "step_limit")
    assert run["sampled_decisions"] == expected_step * 8
    _, best = learning.load_checkpoint(run["id"] + "/best.pt")
    _, latest = learning.load_checkpoint(run["id"] + "/latest.pt")
    assert best["step"] == best_step and latest["step"] == expected_step
    assert best["best_loss"] == min(losses)
    if expected_step < steps:
        assert latest["early_stopping"]["checks_without_improvement"] == patience
    if best_step == 0:
        _, original = learning.load_checkpoint(reference)
        for key in original["model"]:
            np.testing.assert_array_equal(best["model"][key].numpy(), original["model"][key].numpy())
    assert store.sha256(learning.checkpoint_path(reference)) == before


@pytest.mark.parametrize("settings", [
    {"early_stopping_patience": -1}, {"early_stopping_patience": 1.5},
    {"early_stopping_patience": True}, {"early_stopping_patience": 1001},
    {"early_stopping_min_delta": -1}, {"early_stopping_min_delta": float("nan")},
    {"early_stopping_min_delta": float("inf")},
])
def test_invalid_stopping_controls_are_rejected(settings):
    with pytest.raises(ValueError, match="early-stopping"):
        learning.Config("synthetic", device="cpu", **settings).validate()


def test_nonfinite_validation_does_not_look_like_a_plateau(winner_parent, monkeypatch):
    child = prepare_winners(winner_parent["id"])
    monkeypatch.setattr(learning, "score", lambda *a, **kw: {"balanced_cross_entropy": float("nan")})
    with pytest.raises(ValueError, match="Nonfinite validation"):
        learning.train(learning.Config(
            child["id"], steps=2, batch_size=8, hidden=64, device="cpu",
            evaluation_rows=40, evaluate_every=1, early_stopping_patience=1))


def policy_inputs():
    return {"deck": torch.randint(3, 20, (8, 8)), "levels": torch.rand(8, 8),
            "clock": torch.rand(8, 1), "cards": torch.randint(0, 20, (8, data.HISTORY)),
            "history": torch.rand(8, data.HISTORY, 7)}


@pytest.mark.parametrize("hidden,noise", [(128, 0.), (128, .001), (256, .001)])
def test_widening_preserves_policy_values_and_parent(hidden, noise):
    torch.manual_seed(42)
    model = learning.DeckPolicy(20, 64).eval()
    original = {k: v.clone() for k, v in model.state_dict().items()}
    batch = policy_inputs()
    widened = learning.widen_policy(model, hidden, noise, seed=44)
    repeated = learning.widen_policy(model, hidden, noise, seed=44)
    with torch.inference_mode():
        expected, expected_q = model(batch)
        actual, actual_q = widened(batch)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(actual_q, expected_q, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(actual.exp().sum(-1), torch.ones(8))
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], atol=0, rtol=0)
    for name, value in widened.state_dict().items():
        torch.testing.assert_close(value, repeated.state_dict()[name], atol=0, rtol=0)
    assert sum(p.numel() for p in widened.parameters()) > sum(p.numel() for p in model.parameters())
    if noise:
        loss = -widened(batch)[0][:, 1000].mean()
        loss.backward()
        gradient = widened.encoder[0].weight.grad
        assert not torch.equal(gradient[:64], gradient[64:128])


@pytest.mark.parametrize("hidden,noise", [(64, .001), (32, .001), (96, .001), (128, float("nan"))])
def test_invalid_widening_is_rejected(hidden, noise):
    with pytest.raises(ValueError, match="Widening"):
        learning.widen_policy(learning.DeckPolicy(20, 64), hidden, noise)


def test_tile_smoothing_stays_with_the_same_card_and_inside_arena():
    torch.manual_seed(41)
    actions = torch.tensor([0, 1, 2 + 2 * 576, 2 + 3 * 576 + 575])
    scores = torch.randn(4, data.N_ACTIONS, requires_grad=True).log_softmax(-1)
    hard = torch.nn.functional.nll_loss(scores, actions, reduction="none")
    smoothed = learning.imitation_losses(scores, actions, tile_smoothing=.1)
    torch.testing.assert_close(smoothed[:2], hard[:2])
    torch.testing.assert_close(smoothed[2], .9 * hard[2] - .1 * scores[2, actions[2] + torch.tensor([1, 18])].mean())
    torch.testing.assert_close(smoothed[3], .9 * hard[3] - .1 * scores[3, actions[3] - torch.tensor([1, 18])].mean())
    torch.testing.assert_close(learning.imitation_losses(scores, actions), hard, atol=0, rtol=0)
    assert torch.isfinite(torch.autograd.grad(smoothed.sum(), scores)[0]).all()


def test_smoothed_loss_is_consistent_under_horizontal_reflection():
    actions = torch.tensor([0, 1, 2, 593, 461])
    scores = torch.randn(5, data.N_ACTIONS).log_softmax(-1)
    mirrored_scores = torch.cat((scores[:, :2], scores[:, 2:].reshape(-1, 8, 32, 18).flip(-1).flatten(1)), 1)
    mirrored_actions = actions.clone()
    plays = actions >= 2
    mirrored_actions[plays] += 17 - 2 * ((actions[plays] - 2) % 18)
    torch.testing.assert_close(
        learning.imitation_losses(scores, actions, .25, .05),
        learning.imitation_losses(mirrored_scores, mirrored_actions, .25, .05))


def test_ema_updates_only_averaged_weights():
    model = learning.DeckPolicy(20, 64)
    average = copy.deepcopy(model).requires_grad_(False)
    old = {k: v.clone() for k, v in average.state_dict().items()}
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(.3)
    current = {k: v.clone() for k, v in model.state_dict().items()}
    learning.update_ema(average, model, .9)
    for key, value in average.state_dict().items():
        torch.testing.assert_close(value, old[key] * .9 + current[key] * .1)
        torch.testing.assert_close(model.state_dict()[key], current[key], atol=0, rtol=0)
    assert all(p.grad is None for p in average.parameters())


@pytest.mark.parametrize("losses,best_weights,best_step", [
    ([3., 3.01, 2.98, 3., 2.99], "ema", 1),
    ([3., 3.01, 2.98, 2.97, 2.99], "raw", 2),
])
def test_ema_checkpoint_contains_validation_selected_weights(
        winner_parent, monkeypatch, losses, best_weights, best_step):
    child = prepare_winners(winner_parent["id"])
    settings = dict(dataset_id=child["id"], batch_size=8, hidden=64, device="cpu",
                    evaluation_rows=40, evaluate_every=1)
    base = learning.train(learning.Config(**settings, steps=1))
    sequence = iter(losses)
    monkeypatch.setattr(learning, "score", lambda *a, **kw: {"balanced_cross_entropy": next(sequence)})
    run = learning.train(learning.Config(
        **settings, steps=2, initialize=base["id"] + "/best.pt", ema_decay=.9, tile_smoothing=.05))
    assert run["best_weights"] == best_weights and run["best_step"] == best_step
    _, best = learning.load_checkpoint(run["id"] + "/best.pt")
    _, latest = learning.load_checkpoint(run["id"] + "/latest.pt")
    assert best["weights"] == best_weights and best["step"] == best_step
    assert latest["weights"] == latest["optimizer_model"] == best["optimizer_model"] == "raw"
    expected = best["ema"] if best_weights == "ema" else latest["model"]
    for key, value in best["model"].items():
        torch.testing.assert_close(value, expected[key], atol=0, rtol=0)
    assert latest["step"] == 2


def test_widened_training_reload_and_size_guard(winner_parent):
    child = prepare_winners(winner_parent["id"])
    settings = dict(dataset_id=child["id"], batch_size=8, device="cpu", steps=2,
                    evaluation_rows=40, evaluate_every=1)
    base = learning.train(learning.Config(**settings, hidden=64))
    reference = base["id"] + "/best.pt"
    before = store.sha256(learning.checkpoint_path(reference))
    with pytest.raises(ValueError, match="model-size"):
        learning.train(learning.Config(**settings, hidden=128, initialize=reference))
    run = learning.train(learning.Config(
        **settings, hidden=128, initialize=reference, allow_model_widening=True, ema_decay=.9))
    model, checkpoint = learning.load_checkpoint(run["id"] + "/best.pt")
    assert model.encoder[0].out_features == checkpoint["config"]["hidden"] == 128
    assert run["capacity_transfer"]["from_hidden"] == 64
    assert run["initial_validation"]["balanced_cross_entropy"] == pytest.approx(base["best_validation_loss"], abs=1e-5)
    assert store.sha256(learning.checkpoint_path(reference)) == before


@pytest.mark.parametrize("settings", [
    {"ema_decay": 1.}, {"ema_decay": -1.}, {"ema_decay": float("nan")},
    {"ema_decay": .99, "algorithm": "bc_cql"}, {"tile_smoothing": .3},
    {"tile_smoothing": float("nan")}, {"widening_noise": float("inf")},
    {"allow_model_widening": 1},
])
def test_invalid_upgrade_settings(settings):
    with pytest.raises(ValueError):
        learning.Config("synthetic", device="cpu", **settings).validate()


def test_upgrade_campaign_freezes_selection_before_test(winner_parent, monkeypatch, tmp_path):
    from royale import winner_experiments
    child = prepare_winners(winner_parent["id"])
    base = learning.train(learning.Config(
        child["id"], steps=1, batch_size=8, hidden=256, device="cpu",
        evaluation_rows=40, evaluate_every=1))
    output = tmp_path / "campaign.json"
    original = winner_experiments.evaluation_data

    def guarded_test_data(*args, **kwargs):
        saved = store.read_json(output)
        assert saved["selection_frozen_at"] and saved["selected_checkpoint"]
        assert saved["extended"]["status"] == "completed"
        assert len(saved["pilots"]) == 3
        return original(*args, **kwargs)

    monkeypatch.setattr(winner_experiments, "evaluation_data", guarded_test_data)
    settings = dict(pilot_steps=1, steps=1, batch_size=8, device="cpu",
                    evaluation_rows=40, test_rows=40, output=output)
    result = winner_experiments.run_experiments(child["id"], base["id"] + "/best.pt", **settings)
    assert result["status"] == "completed" and not result["live_promoted"]
    assert result["parent_checkpoint_unchanged"]
    assert result["selected_pilot"] == min(result["pilots"], key=lambda p: p["best_validation_loss"])["name"]
    assert len(result["evaluations"]) == 5
    assert {p["config"]["seed"] for p in result["pilots"]} == {45}
    assert {p["sampled_decisions"] for p in result["pilots"]} == {8}
    with pytest.raises(ValueError, match="prior experiment"):
        winner_experiments.run_experiments(child["id"], base["id"] + "/best.pt", **settings)
