import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from royale import multideck_learning as replay, store
from royale.competitive_learning import Config, evaluate, frozen_copy, rollout, train
from royale.competitive_policy import SPATIAL_SCHEMA, features, load_model, make_model, tensor_sequence
from royale.decision_metrics import DecisionMetrics
from royale.live_policy import _history_tensors
from royale.simulator import DECK, Sandbox, Unit
from royale.spatial import SpatialPlacement
from royale.ultimate_winners import prepare_winners
from test_ultimate_winners import winner_parent, policy_inputs


def test_spatial_adapter_preserves_parent_and_backpropagates():
    torch.manual_seed(51)
    parent = replay.DeckPolicy(20, 64).eval()
    original = copy.deepcopy(parent.state_dict())
    upgraded = replay.add_spatial_placement(parent)
    x = policy_inputs()
    expected, _ = parent(x)
    actual, _ = upgraded(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    (-actual[:, 900].mean()).backward()
    assert torch.isfinite(upgraded.spatial.gain.grad) and upgraded.spatial.gain.grad.abs() > 0
    assert all(torch.equal(original[k], v) for k, v in parent.state_dict().items())
    with pytest.raises(ValueError, match="before adding"):
        replay.widen_policy(upgraded, 128)


def test_rasterization_preserves_mass_and_ignores_padding():
    model = SpatialPlacement(3, 4, 4)
    token = torch.randn(2, 3, 3)
    positions = torch.tensor([[[0., 0.], [1., 1.], [.33, .54]]] * 2)
    weights = torch.tensor([[1., .4, 0.], [1., .4, 0.]])
    grid = model.rasterize(token, positions, weights)
    torch.testing.assert_close(grid.sum((-2, -1)), (model.tokens(token) * weights[..., None]).sum(1))
    altered = token.clone()
    altered[:, 2] = 99
    torch.testing.assert_close(grid, model.rasterize(altered, positions, weights), atol=0, rtol=0)
    assert not model.rasterize(token, positions, weights * 0).any()


def test_local_scores_change_when_enemy_moves_with_identical_query():
    torch.manual_seed(7)
    model = SpatialPlacement(3, 4, 8)
    with torch.no_grad():
        model.gain.fill_(1)
    tokens, queries = torch.randn(2, 1, 3).repeat(1, 1, 1), torch.randn(1, 8, 4).repeat(2, 1, 1)
    tokens[1] = tokens[0]
    positions = torch.tensor([[[3 / 17, 22 / 31]], [[14 / 17, 22 / 31]]])
    scores = model(tokens, positions, torch.ones(2, 1), queries)
    assert (scores[0] - scores[1]).abs().max() > 1e-5
    scores.square().mean().backward()
    assert model.tokens[0].weight.grad.abs().sum() > 0


def test_local_layer_can_learn_counterfactual_placement():
    torch.manual_seed(3)
    model = SpatialPlacement(3, 4, 8)
    tokens, queries = torch.ones(2, 1, 3), torch.ones(2, 1, 4)
    xy = torch.tensor([[[3 / 17, 22 / 31]], [[14 / 17, 22 / 31]]])
    targets = torch.tensor([23 * 18 + 3, 23 * 18 + 14])
    optimizer = torch.optim.Adam(model.parameters(), lr=.03)
    for _ in range(80):
        scores = model(tokens, xy, torch.ones(2, 1), queries)[:, 0]
        loss = torch.nn.functional.cross_entropy(scores, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert scores.argmax(-1).tolist() == targets.tolist()


def test_spatial_live_history_rejects_future_and_missing_positions():
    vocabulary = {"<unknown>": 2, "knight": 3}
    base = {"card": "knight", "side": "enemy", "time": 5, "kind": "play", "tile": [3, 20]}
    obs = {"clock": {"valid": True, "elapsed": 10},
           "events": [dict(base, time=20), dict(base, time=8, tile=None), base]}
    history = _history_tensors(obs, vocabulary)
    assert history["history"][0, :, 6].sum() == 2
    assert history["position_known"][0, -2:].tolist() == [1, 0]
    assert history["history"][0, -2, 1].item() == pytest.approx(5 / 60)
    assert _history_tensors(dict(obs, clock={}), vocabulary)["history"].sum() == 0


def test_replay_spatial_training_reload_and_parent_retention(winner_parent):
    child = prepare_winners(winner_parent["id"])
    config = replay.Config(child["id"], hidden=64, steps=2, batch_size=8, device="cpu",
                           evaluate_every=1, evaluation_rows=40)
    parent = replay.train(config)
    reference = parent["id"] + "/best.pt"
    digest = store.sha256(replay.checkpoint_path(reference))
    events = []
    run = replay.train(replace(config, spatial_placement=True, initialize=reference),
                       heartbeat=lambda **point: events.append(point))
    model, checkpoint = replay.load_checkpoint(run["id"] + "/best.pt")
    assert model.spatial is not None and checkpoint["config"]["spatial_placement"]
    assert events[0]["stage"] == "initial_validation"
    assert run["initial_validation"]["balanced_cross_entropy"] == pytest.approx(parent["best_validation_loss"])
    assert store.sha256(replay.checkpoint_path(reference)) == digest
    report = replay.evaluate(run["id"] + "/best.pt", device="cpu", limit=100)
    metrics = report["metrics"]
    assert 0 <= metrics["placement"]["true_card_within_2_tiles"] <= 1
    assert 0 <= metrics["play_brier_score"] <= 1
    assert metrics["win_rate"] is None
    with pytest.raises(ValueError, match="discard"):
        replay.train(replace(config, initialize=run["id"] + "/best.pt"))


def test_spatial_board_policy_masks_padding_and_has_finite_gradients():
    torch.manual_seed(51)
    env = Sandbox(3)
    env.units = [Unit(1, "giant", 1, 3, 22, 2400, 2400, 0)]
    row = features(env.observe(), env.profile)
    model = make_model(64, schema=SPATIAL_SCHEMA).eval()
    with torch.no_grad():
        model.spatial.gain.fill_(1)
    scores, _, _ = model(tensor_sequence([row]))
    assert scores.exp().sum().item() == pytest.approx(1)
    assert not scores.exp()[0, 0, ~row["legal"]].any()
    other = copy.deepcopy(row)
    other["entities"][1:, :8] = 99
    other["entity_cards"][1:] = 5
    restored, _, _ = model(tensor_sequence([other]))
    torch.testing.assert_close(scores, restored, atol=1e-6, rtol=1e-6)
    (-scores[0, 0, np.flatnonzero(row["legal"])[-1]]).backward()
    assert model.spatial.tokens[0].weight.grad.abs().sum() > 0


def test_board_metrics_distinguish_air_coverage_and_forced_wait():
    env = Sandbox(3)
    env.elixir[0] = 10
    env.hands[0] = ["knight", "musketeer", "giant", "fireball"]
    env.units = [Unit(1, "minions", 1, 3, 22, 190, 190, 0)]
    metrics, legal = DecisionMetrics(), env.legal_mask()
    action = lambda c: 2 + DECK.index(c) * 576 + 23 * 18 + 4
    metrics.observe(env.observe(), legal, action("knight"), action("knight"))
    metrics.observe(env.observe(), legal, action("musketeer"), action("musketeer"))
    metrics.observe(env.observe(), legal, 0, 0)
    legal[1:] = False
    metrics.observe(env.observe(), legal, action("musketeer"), 0)
    summary = metrics.summary()
    assert summary["threat_opportunities"] == 3 and summary["waits_under_actionable_threat"] == 1
    assert summary["compatible_plays_within_6_tiles"] == 1 and summary["illegal_proposals"] == 1
    assert summary["elixir_spent"] == 7


def test_board_evaluation_metrics_match_recorded_matches():
    config = Config(hidden=64, duration=10, overtime=0, evaluation_games=2)
    model = make_model(64, schema=SPATIAL_SCHEMA)
    report = evaluate(model, frozen_copy(model), config, 500)
    assert report["win_rate"] == report["wins"] / report["games"]
    metrics = report["diagnostics"]
    assert metrics["decision_count"] == sum(m["decisions"] for m in report["matches"])
    assert metrics["illegal_proposal_rate"] == 0
    assert metrics["mean_tower_damage_dealt"] >= 0 and metrics["mean_tower_damage_taken"] >= 0
    assert metrics["mean_discounted_return_mse"] >= 0 and report["live_win_rate"] is None


def test_board_training_saves_during_run_and_freezes_before_test(monkeypatch):
    import royale.competitive_learning as learning
    original = learning.evaluate
    calls = []

    def checked(*args, **kwargs):
        paths = list((store.WORKSPACE / "competitive-runs").glob("*/run.json"))
        run = store.read_json(paths[0])
        if len(calls) >= 2:
            assert (paths[0].parent / "best.pt").exists()
        if args[3] == 42 + 4000000:
            assert run["selection_frozen_at"]
        calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(learning, "evaluate", checked)
    run = train(Config(hidden=64, architecture=SPATIAL_SCHEMA, duration=10, overtime=0,
                       evaluation_games=2, iterations=1, games_per_iteration=1,
                       warmup_games=1, warmup_steps=1))
    model, checkpoint = load_model(run["id"] + "/best.pt")
    assert model.spatial is not None and checkpoint["schema"] == SPATIAL_SCHEMA
    assert run["status"] == "completed" and not run["live_compatible"]
    assert run["selection_frozen_at"] and run["stop_reason"] == "iteration_limit"


@pytest.mark.parametrize("kwargs", [{"early_stopping_patience": -1},
                                   {"early_stopping_min_iterations": 21},
                                   {"early_stopping_patience": True}])
def test_invalid_board_stopping_settings(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()


def test_board_plateau_stops_only_after_minimum_iterations(monkeypatch):
    import royale.competitive_learning as learning
    metrics = {"strong_opponent_score": .2, "score": .2,
               "diagnostics": {"mean_tower_hp_difference": -10}}
    monkeypatch.setattr(learning, "evaluate", lambda *a, **kw: copy.deepcopy(metrics))
    run = train(Config(hidden=64, duration=10, overtime=0, iterations=5, games_per_iteration=1,
                       evaluation_games=2, warmup_steps=0, early_stopping_patience=1,
                       early_stopping_min_iterations=3))
    assert run["step"] == 3 and run["stopped_early"] and run["stop_reason"] == "validation_plateau"
    assert run["best_step"] == -1
    assert load_model(run["id"] + "/best.pt")[1]["step"] == -1


def test_interruption_preserves_best_board_checkpoint(monkeypatch):
    import royale.competitive_learning as learning
    metrics = {"strong_opponent_score": .2, "score": .2}
    monkeypatch.setattr(learning, "evaluate", lambda *a, **kw: copy.deepcopy(metrics))

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(learning, "rollout", interrupt)
    with pytest.raises(KeyboardInterrupt):
        train(Config(hidden=64, duration=10, overtime=0, warmup_steps=0, iterations=1))
    directory = next((store.WORKSPACE / "competitive-runs").iterdir())
    assert store.read_json(directory / "run.json")["status"] == "interrupted"
    assert store.sha256(directory / "best.pt") == store.read_json(directory / "best.sha256.json")["sha256"]


def test_replay_campaign_freezes_selection_before_any_test(winner_parent, tmp_path, monkeypatch):
    from royale.position_experiments import run_replay
    child = prepare_winners(winner_parent["id"])
    parent = replay.train(replay.Config(child["id"], hidden=64, steps=1, batch_size=8,
                                       device="cpu", evaluation_rows=40, evaluate_every=1))
    output = tmp_path / "position-results.json"
    original = replay.evaluation_data

    def guarded(directory, shards, *args, **kwargs):
        if shards[0]["file"].startswith("test-"):
            report = store.read_json(output)
            assert report["selection_frozen_at"] and report["pilot_selection_frozen_at"]
            assert report["extended"]["status"] == "completed"
        return original(directory, shards, *args, **kwargs)

    monkeypatch.setattr(replay, "evaluation_data", guarded)
    options = dict(pilot_steps=1, steps=1, batch_size=8, evaluation_rows=40, test_rows=40,
                   device="cpu", progress=lambda **point: None)
    result = run_replay(child["id"], parent["id"] + "/best.pt", output, **options)
    assert result["status"] == "completed" and not result["live_promoted"]
    assert result["parent_checkpoint_unchanged"] and len(result["evaluations"]) == 4
    assert result["selected_pilot"] == min(result["pilots"], key=lambda p: p["best_validation_loss"])["name"]
    with pytest.raises(ValueError, match="already exists"):
        run_replay(child["id"], parent["id"] + "/best.pt", output, **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_spatial_cuda_parity():
    torch.manual_seed(8)
    cpu = replay.DeckPolicy(20, 64, True).eval()
    with torch.no_grad():
        cpu.spatial.gain.fill_(.5)
    gpu = copy.deepcopy(cpu).cuda()
    x = policy_inputs()
    with torch.no_grad():
        expected = cpu(x)[0]
        actual = gpu({k: v.cuda() for k, v in x.items()})[0].cpu()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_spatial_board_cuda_training_and_checkpoint_reload():
    run = train(Config(hidden=64, architecture=SPATIAL_SCHEMA, device="cuda:0",
                       duration=10, overtime=0, evaluation_games=2, iterations=1,
                       games_per_iteration=2, rollout_batch_size=2, warmup_games=1, warmup_steps=2))
    cpu, _ = load_model(run["id"] + "/best.pt")
    gpu, _ = load_model(run["id"] + "/best.pt", "cuda:0")
    env = Sandbox()
    row = features(env.observe(), env.profile)
    with torch.no_grad():
        expected = cpu(tensor_sequence([row]))
        actual = gpu(tensor_sequence([row], "cuda:0"))
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b.cpu(), atol=2e-5, rtol=1e-5)
    assert run["test"]["diagnostics"]["illegal_proposal_rate"] == 0
