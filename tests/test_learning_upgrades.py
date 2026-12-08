import copy
from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch

from royale import store
from royale.archetypes import ARCHETYPES, infer_archetype
from royale.competitive_learning import Config, evaluate, frozen_copy, rollout, train, update
from royale.competitive_model import hierarchical_log_probs
from royale.competitive_policy import (BoardLivePolicy, LEGACY_SCHEMA, features, load_model,
                                       make_model, tensor_sequence)
from royale.curriculum import OpponentPool, SCENARIOS, apply_scenario
from royale.demonstrations import import_demonstrations
from royale.learning import save_checkpoint
from royale.opponent import OpponentBelief
from royale.planning import plan, search_worthwhile
from royale.policy_optimization import (clipped_objective, generalized_advantage, mirror_episode,
                                         return_distribution)
from royale.review_queue import export_review_queue
from royale.simulator import DECK, RULES_HASH, VOCABULARY, Sandbox, Unit
from test_competitive_data import demo_manifest


def test_legal_conditioning_preserves_play_gate_mass_and_has_finite_gradients():
    gate = torch.tensor([[[0., 2.]]], requires_grad=True)
    slots = torch.zeros(1, 1, 8, requires_grad=True)
    tiles = torch.zeros(1, 1, 8, 576, requires_grad=True)
    mask = torch.zeros(1, 1, 4610, dtype=torch.bool)
    mask[..., 0], mask[..., 200] = True, True
    scores = hierarchical_log_probs(gate, slots, tiles, mask)
    assert scores.exp().sum().item() == pytest.approx(1)
    assert scores[..., 200].exp().item() == pytest.approx(gate.softmax(-1)[..., 1].item())
    (-scores[..., 200]).sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in (gate, slots, tiles))
    mask[..., 200] = False
    only_wait = hierarchical_log_probs(gate, slots, tiles, mask)
    assert only_wait[..., 0].item() == 0 and torch.isfinite(only_wait).all()


def test_archetype_hypotheses_are_uncertain_and_duplicate_reveals_do_not_compound():
    unknown = infer_archetype([])
    assert unknown["unknown"] == 1 and unknown["best_hypothesis"] is None
    result = infer_archetype(["goblin-barrel", "princess"])
    assert result["best_hypothesis"] == "bait" and not result["calibrated"]
    assert result == infer_archetype(["goblin-barrel", "princess", "princess"])
    assert sum(result["probabilities"].values()) + result["unknown"] == pytest.approx(1)
    assert result["unknown"] > 0
    assert infer_archetype(["golem", "night-witch"])["best_hypothesis"] == "beatdown"


def test_event_encoder_ignores_future_and_private_events_but_uses_public_timing():
    env = Sandbox()
    obs = env.observe()
    obs["clock"]["elapsed"] = 10
    base = features(obs, env.profile)
    obs["events"] = [{"side": "enemy", "time": 12, "card": "giant", "tile": [3, 8], "kind": "play"}]
    future = features(obs, env.profile)
    assert all(np.array_equal(base[k], future[k]) for k in base)
    obs["events"][0]["time"] = 9
    changed = features(obs, env.profile)
    assert changed["events"][-1, -1] == 1 and changed["events"][-1, 1] == pytest.approx(1 / 60)
    model = make_model(64).eval()
    with torch.no_grad():
        a, _, _ = model(tensor_sequence([base]))
        b, _, _ = model(tensor_sequence([changed]))
    assert not torch.allclose(a, b)


def test_distribution_and_auxiliary_heads_train_and_entity_padding_is_masked():
    torch.manual_seed(5)
    env = Sandbox()
    row, model = features(env.observe(), env.profile), make_model(64).eval()
    with torch.no_grad():
        scores, value, _, auxiliary = model(tensor_sequence([row]), auxiliary=True)
        assert auxiliary["outcome_logits"].shape == (1, 1, 3)
        assert -1 <= value.item() <= 1
        changed = copy.deepcopy(row)
        changed["entities"][:, :8] = 99
        changed["entity_cards"][:] = VOCABULARY["giant"]
        other, _, _ = model(tensor_sequence([changed]))
        assert torch.allclose(scores, other, atol=1e-6)
    scores, value, _, auxiliary = model(tensor_sequence([row]), auxiliary=True)
    prediction = model.predict_next(auxiliary["memory"], torch.zeros((1, 1), dtype=torch.long),
                                    tensor_sequence([row])["deck"])
    (prediction.square().mean() - scores[..., 0].mean() + value.square().mean()).backward()
    assert model.future_board.weight.grad.abs().sum() > 0
    assert model.outcome.weight.grad is not None
    assert model.entity_relations.in_proj_weight.grad is not None


def test_time_aware_gae_matches_terminal_monte_carlo_at_lambda_one():
    dt, gamma = [1., .5, 2.], .9
    rewards = [0., 0., gamma ** 2]
    advantage, targets = generalized_advantage(rewards, [.2, -.1, .3], dt, gamma, 1.)
    assert targets == pytest.approx([gamma**3.5, gamma**2.5, gamma**2])
    assert targets - advantage == pytest.approx([.2, -.1, .3])
    with pytest.raises(ValueError):
        generalized_advantage([1], [0], [0])
    probabilities = return_distribution(torch.tensor([-1., -.4, 0., .3, 1.]))
    assert torch.allclose(probabilities.sum(-1), torch.ones(5))
    assert (probabilities * torch.tensor([-1., 0., 1.])).sum(-1).tolist() == pytest.approx([-1, -.4, 0, .3, 1])


def test_ppo_clip_stops_positive_advantage_from_chasing_large_ratios():
    logp = torch.tensor([np.log(2.)], requires_grad=True)
    loss = clipped_objective(logp, torch.zeros(1), torch.ones(1), .2)
    assert loss.item() == pytest.approx(-1.2)
    loss.backward()
    assert logp.grad.item() == 0


def test_mirroring_is_legal_involutive_and_does_not_mutate_source():
    env = Sandbox(3)
    env.units = [Unit(1, "giant", 1, 3, 20, 2400, 2400, 0)]
    obs = env.observe()
    obs["events"] = [{"side": "enemy", "card": "giant", "time": 0, "tile": [3, 20], "kind": "play"}]
    row = features(obs, env.profile)
    action = int(np.flatnonzero(row["legal"])[-1])
    episode = {"rows": [row], "actions": [action], "times": [0], "end": 1, "outcome": 1}
    mirrored = mirror_episode(episode)
    assert mirrored["rows"][0]["entities"][0, 0] == pytest.approx(1 - 3 / 17)
    assert episode["rows"][0]["entities"][0, 0] == pytest.approx(3 / 17)
    restored = mirror_episode(mirrored)
    for key in row:
        assert np.allclose(row[key], restored["rows"][0][key])
    assert restored["actions"] == episode["actions"]


def test_prioritized_league_keeps_exploration_and_favors_hard_opponents():
    pool = OpponentPool(["easy", "hard", "unseen"])
    for _ in range(10):
        pool.record("easy", 1)
        pool.record("hard", -1)
    p = pool.probabilities()
    assert p[1] > p[2] > p[0] > 0 and p.sum() == pytest.approx(1)
    pool.add("new")
    pool.remove("easy")
    assert pool.sample(np.random.default_rng(3)) in pool.records
    assert pool.summary()["hard"]["games"] == 10


def test_curriculum_and_jitter_are_repeatable_and_do_not_reveal_opponent_resources():
    model = make_model(64).eval()
    config = Config(duration=10, overtime=0, hidden=64, warmup_steps=0, frame_drop=.5,
                    timing_jitter=.5)
    for scenario in SCENARIOS:
        env = Sandbox()
        apply_scenario(env, scenario)
        assert all(u.id < env.next_id for u in env.units)
    a = rollout(model, "pressure", config, 22, 0, robust=True, scenario="air_defense")
    b = rollout(model, "pressure", config, 22, 0, robust=True, scenario="air_defense")
    assert a["actions"] == b["actions"] and a["times"] == b["times"] and a["outcome"] == b["outcome"]
    assert all(np.isfinite(row["context"]).all() for row in a["rows"])
    assert all("enemy_hand" not in row and "enemy_elixir" not in row for row in a["rows"])
    assert len(set(np.diff([*a["times"], a["end"]]))) > 1


def test_ppo_updates_with_recorded_likelihoods_and_kl_stops_stale_trajectory():
    torch.manual_seed(2)
    model = make_model(64)
    config = Config(duration=10, overtime=0, hidden=64, warmup_steps=0, ppo_epochs=2)
    episode = rollout(model, "balanced", config, 9, 0, sample=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = update(model, optimizer, episode, config)
    assert np.isfinite(loss) and model.optimization_metrics["epochs"] >= 1
    episode["old_log_probs"] = [v - 10 for v in episode["old_log_probs"]]
    before = copy.deepcopy(model.state_dict())
    update(model, optimizer, episode, config)
    assert model.optimization_metrics["epochs"] == 0 and model.optimization_metrics["kl_stopped"]
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_old_v2_checkpoint_still_loads_its_own_features_and_architecture():
    directory = store.WORKSPACE / "competitive-runs" / "legacy"
    directory.mkdir(parents=True)
    model = make_model(64, legacy=True)
    save_checkpoint(directory / "best.pt", {"schema": LEGACY_SCHEMA, "rules_hash": RULES_HASH,
                    "vocabulary": VOCABULARY, "context_features": 64, "hidden": 64,
                    "model": model.state_dict(), "step": 1, "live_compatible": False})
    store.atomic_json(directory / "run.json", {"status": "completed"})
    policy, env = BoardLivePolicy("legacy/best.pt"), Sandbox()
    result = policy.predict(env.observe(), env.profile)
    assert result["policy"] == LEGACY_SCHEMA and result["return_distribution"] is None
    assert env.legal_mask()[result["action_id"]]


@pytest.mark.parametrize("options", [{"evaluation_games": 3}, {"iterations": 1.5},
                                   {"ppo_epochs": 0}, {"target_kl": float("nan")},
                                   {"warmup_games": 0, "warmup_steps": 1}, {"frame_drop": .8}])
def test_new_training_settings_are_validated(options):
    with pytest.raises(ValueError):
        Config(**options).validate()


def test_evaluation_reports_paired_groups_and_action_diagnostics():
    model = make_model(64)
    config = Config(evaluation_games=10, duration=10, overtime=0, hidden=64, warmup_steps=0)
    result = evaluate(model, frozen_copy(model), config, 2000)
    assert set(result["opponents"]) == {"balanced", "pressure", "random", "frozen-initial", "tactical"}
    assert all(g["games"] == 2 for g in result["opponents"].values())
    assert 0 <= result["play_fraction"] <= 1
    assert result["paired_score_interval_95"] is None
    result = evaluate(model, frozen_copy(model), replace(config, evaluation_games=20), 2000)
    assert len(result["paired_score_interval_95"]) == 2


def test_review_queue_preserves_evidence_and_never_becomes_training_data(tmp_path):
    session = store.WORKSPACE / "sessions" / "fixture"
    observations = session / "observations"
    observations.mkdir(parents=True)
    store.atomic_json(session / "session.json", {"authorization": "Synthetic authorized fixture"})
    image = observations / "1.png"
    cv2.imwrite(str(image), np.zeros((30, 30, 3), np.uint8))
    env = Sandbox()
    store.atomic_json(observations / "1-before.json", {"frame_id": 1, "image": image.name,
                       "image_sha256": store.sha256(image), "observation": env.observe(),
                       "decision": {"action_id": 0, "state": "blocked"}})
    result = export_review_queue("fixture", 10)
    assert result["frames"] == 1 and result["training_eligible"] is False
    manifest = store.read_json(store.WORKSPACE / "review-queues" / result["id"] / "review.json")
    assert manifest["frames"][0]["reviewed_action"] is None
    with pytest.raises(ValueError, match="Reviewed"):
        import_demonstrations(result["path"])
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        export_review_queue("fixture")


def test_search_includes_neural_proposal_and_uses_equal_response_rounds():
    env = Sandbox()
    obs = env.observe()
    scores = np.full(4610, -10.)
    legal = env.legal_mask()
    proposed = int(np.flatnonzero(legal)[-1])
    scores[proposed] = 10
    action, report = plan(obs, env.profile, legal, scores, budget_ms=1000, horizon=.5)
    assert legal[action] and report["response_rounds"] == 3
    assert proposed in {c["action_id"] for c in report["candidate_values"]}
    assert not search_worthwhile(obs)
    obs["entities"] = [{"team": "enemy", "visible": True, "tile": [3, 20]}]
    assert search_worthwhile(obs)


def test_stronger_expert_holdouts_require_distinct_players_and_forward_time(tmp_path):
    path, manifest = demo_manifest(tmp_path)
    manifest["holdout"] = {"player_disjoint": True, "chronological": True}
    for i, episode in enumerate(manifest["episodes"]):
        episode["recorded_at"] = f"2026-12-0{i + 1}T12:00:00+00:00"
    store.atomic_json(path, manifest)
    result = import_demonstrations(path)
    assert result["holdout"] == manifest["holdout"]
    manifest["episodes"][1]["player_id"] = manifest["episodes"][0]["player_id"]
    store.atomic_json(path, manifest)
    with pytest.raises(ValueError, match="Player leakage"):
        import_demonstrations(path)
    manifest["episodes"][1]["player_id"] = "different"
    manifest["episodes"][1]["recorded_at"] = "2026-11-30T12:00:00+00:00"
    store.atomic_json(path, manifest)
    with pytest.raises(ValueError, match="Chronological split boundaries"):
        import_demonstrations(path)


def test_fine_tuning_preserves_seed_and_dataset_lineage():
    config = Config(iterations=1, games_per_iteration=1, evaluation_games=2, hidden=64,
                    duration=10, overtime=0, warmup_games=1, warmup_steps=1)
    first = train(config)
    second = train(replace(config, initialize=first["id"] + "/best.pt", warmup_steps=0))
    assert second["status"] == "completed"
    assert second["initial_validation"]["games"] == 2
    assert second["validation"]["score"] >= second["initial_validation"]["score"] or (
        second["robust_validation"]["score"] > second["initial_robust_validation"]["score"])
    with pytest.raises(ValueError, match="lineage"):
        train(replace(config, initialize=first["id"] + "/best.pt", seed=43))


def test_recurrent_batch_and_stepwise_inference_agree():
    torch.manual_seed(12)
    env, model = Sandbox(), make_model(64).eval()
    rows = []
    for _ in range(3):
        rows.append(features(env.observe(), env.profile))
        env.advance(1)
    with torch.no_grad():
        full, values, hidden = model(tensor_sequence(rows))
        state, scores, estimates = None, [], []
        for row in rows:
            score, estimate, state = model(tensor_sequence([row]), state)
            scores.append(score)
            estimates.append(estimate)
    assert torch.allclose(full, torch.cat(scores, 1), atol=1e-5)
    assert torch.allclose(values, torch.cat(estimates, 1), atol=1e-5)
    assert torch.allclose(hidden, state, atol=1e-5)


def test_planning_discards_partial_round_on_timeout(monkeypatch):
    import royale.planning as planning
    env = Sandbox()
    ticks = iter([0., 0., .01])
    monkeypatch.setattr(planning.time, "perf_counter", lambda: next(ticks, .01))
    action, report = planning.plan(env.observe(), env.profile, env.legal_mask(), np.zeros(4610),
                                   budget_ms=1, horizon=.25)
    assert env.legal_mask()[action] and report["evaluated"] == 0
    assert report["response_rounds"] == 0 and report["candidate_values"] == []


def test_invalid_ppo_likelihoods_are_rejected_before_weight_changes():
    config, model = Config(duration=10, overtime=0, hidden=64), make_model(64)
    episode = rollout(model, "balanced", config, 9, 0, sample=True)
    episode["old_log_probs"][0] = float("nan")
    optimizer = torch.optim.AdamW(model.parameters())
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="behavior likelihoods"):
        update(model, optimizer, episode, config)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
