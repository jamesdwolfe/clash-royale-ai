import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from royale import cli, store
from royale.board_tactics import defensive_coverage
from royale.competitive_learning import (Config, optimization_batch, rollout, selection_key,
                                         train, update)
from royale.competitive_policy import (CONTEXT, SCHEMA, V3_SCHEMA, BoardLivePolicy, features,
                                       make_model, tensor_sequence)
from royale.curriculum import SCENARIOS, apply_scenario
from royale.learning import save_checkpoint
from royale.simulator import DECK, RULES_HASH, VOCABULARY, Sandbox, Unit
from royale.training_observation import ObservationNoise
from test_board_tactics import decide, entity, setup


def conditional_cards(scores):
    mass = scores[..., 2:].reshape(*scores.shape[:-1], 8, 576).exp().sum(-1)
    return mass / mass.sum(-1, keepdim=True)


def test_v4_card_probabilities_and_gradients_depend_on_board_with_same_legal_hand():
    torch.manual_seed(42)
    model, env = make_model(64), Sandbox(42)
    env.elixir[0] = 10
    empty = features(env.observe(), env.profile)
    env.units = [Unit(1, "giant", 1, 3, 22, 2400, 2400, 0),
                 Unit(2, "minions", 1, 14, 23, 190, 190, 0)]
    threatened = features(env.observe(), env.profile)
    assert np.array_equal(empty["legal"], threatened["legal"])
    a, _, _ = model(tensor_sequence([empty]))
    b, _, _ = model(tensor_sequence([threatened]))
    assert (conditional_cards(a) - conditional_cards(b)).abs().max() > 1e-5
    conditional_cards(b)[0, 0].max().log().neg().backward()
    assert model.slot[0].weight.grad[:, :64].abs().max() > 1e-6
    assert model.entity_encoder[0].weight.grad.abs().sum() > 1e-6


def test_v3_checkpoint_preserves_original_architecture_and_exact_outputs():
    torch.manual_seed(7)
    model, env = make_model(64, schema=V3_SCHEMA), Sandbox()
    assert isinstance(model.slot, torch.nn.Linear)
    directory = store.WORKSPACE / "competitive-runs" / "v3-fixture"
    directory.mkdir(parents=True)
    save_checkpoint(directory / "best.pt", {
        "schema": V3_SCHEMA, "rules_hash": RULES_HASH, "vocabulary": VOCABULARY,
        "context_features": CONTEXT, "hidden": 64, "model": model.state_dict(),
        "step": 0, "live_compatible": False})
    store.atomic_json(directory / "run.json", {"status": "completed"})
    policy = BoardLivePolicy("v3-fixture/best.pt")
    batch = tensor_sequence([features(env.observe(), env.profile)])
    with torch.no_grad():
        expected, value, _ = model(batch)
        actual, restored_value, _ = policy.network(batch)
    assert torch.equal(expected, actual) and torch.equal(value, restored_value)
    assert policy.predict(env.observe(), env.profile)["return_distribution"] is not None


@pytest.mark.parametrize("defender", ["knight", "mini-pekka", "giant", "cannon"])
def test_ground_only_troops_never_suppress_needed_air_defense(defender):
    troops = [entity("minion", 3, 22)]
    troops += [entity(defender, x, 24, "own") for x in (2, 3, 4)]
    p, obs = setup(["knight", "mini-pekka", "musketeer", "giant"], elixir=4, entities=troops)
    assert decide(p, obs)[0] == "musketeer"


def test_wounded_anti_air_troops_do_not_count_as_complete_defense():
    defenders = [{**entity("musketeer", x, 24, "own"), "health_fraction": .05}
                 for x in (2, 3, 4)]
    p, obs = setup(["knight", "mini-pekka", "musketeer", "giant"], elixir=4,
                   entities=[entity("minion", 3, 22), *defenders])
    assert decide(p, obs)[0] == "musketeer"
    for defender in defenders:
        defender.update(health_fraction=1., confidence=1.)
    assert decide(p, obs)[0] is None


def test_defender_coverage_is_not_counted_for_multiple_threats():
    defenders = [{**entity("archer", 4, 22, "own"), "health_fraction": 1., "confidence": 1.}]
    coverage = defensive_coverage(defenders, [entity("minion", 3, 21), entity("giant", 5, 21)])
    assert sum(coverage) == 1 and (coverage == 0).sum() == 1
    assert defensive_coverage([entity("unclassified", 4, 22, "own")],
                              [entity("giant", 3, 21)]).sum() == 0


def test_live_default_preserves_spending_threshold_when_defender_hp_is_unknown():
    defenders = [entity("musketeer", x, 24, "own") for x in (2, 3, 4)]
    p, obs = setup(["knight", "mini-pekka", "musketeer", "giant"], elixir=4,
                   entities=[entity("minion", 3, 22), *defenders])
    assert decide(p, obs)[0] is None
    p.defense_strategy = "allocated"
    assert decide(p, obs)[0] == "musketeer"


def short_episode(outcome):
    env = Sandbox()
    return {"rows": [features(env.observe(), env.profile)], "actions": [0], "times": [0],
            "end": 1., "outcome": outcome, "old_values": [0.], "old_log_probs": [-.7]}


def test_advantages_are_normalized_across_games_not_individually():
    prepared, ppo = optimization_batch([short_episode(1), short_episode(-1)], Config())
    assert ppo
    assert prepared[0]["advantages"][0] == pytest.approx(1)
    assert prepared[1]["advantages"][0] == pytest.approx(-1)
    assert prepared[0]["returns"][0] > 0 and prepared[1]["returns"][0] < 0


def test_recurrent_rollout_batch_updates_and_resets_between_games():
    torch.manual_seed(8)
    config = Config(duration=10, overtime=0, hidden=64, ppo_epochs=1)
    model = make_model(64)
    episodes = [rollout(model, "balanced", config, seed, seed % 2, sample=True) for seed in (4, 5)]
    starts = []
    handle = model.register_forward_pre_hook(lambda module, args: starts.append(args[1]))
    before = copy.deepcopy(model.state_dict())
    try:
        loss = update(model, torch.optim.AdamW(model.parameters(), lr=1e-4), episodes, config)
    finally:
        handle.remove()
    assert np.isfinite(loss) and starts == [None, None]
    assert model.optimization_metrics["episodes"] == 2
    assert model.optimization_metrics["advantage_normalization"] == "rollout_batch"
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_invalid_later_episode_is_rejected_before_any_optimizer_update():
    model, config = make_model(64), Config()
    episodes = [short_episode(1), short_episode(-1)]
    episodes[1]["actions"] = [1]
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="illegal"):
        update(model, torch.optim.AdamW(model.parameters()), episodes, config)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    del episodes[1]["old_log_probs"]
    with pytest.raises(ValueError, match="mix"):
        optimization_batch(episodes, config)


def test_hud_dropout_masks_unknowns_without_mutating_simulator_truth():
    env = Sandbox()
    original = env.observe()
    noise = ObservationNoise(np.random.default_rng(2), entities=1., hud=1., events=1.)
    noisy = noise.apply(original)
    assert env.observe() == original
    assert noisy["hand"] == [None] * 4 and noisy["elixir"] is None
    assert all(t["hp"] is None and not t["valid"] for t in noisy["towers"].values())
    assert "next_card" not in noisy
    row = features(noisy, env.profile)
    assert row["legal"].sum() == 1 and row["legal"][0]
    assert row["board"][4] == 0 and not row["context"][1:12:2].any()


def test_public_event_noise_is_causal_persistent_and_repeatable():
    env = Sandbox()
    obs = env.observe()
    obs["events"] = [{"side": "enemy", "card": "giant", "time": 1.,
                      "tile": [3, 10], "kind": "play"}]
    noises = [ObservationNoise(np.random.default_rng(12), entities=0., hud=0.,
                               events=0., event_delay=2.) for _ in range(2)]
    for noise in noises:
        obs["clock"]["elapsed"] = 1.
        assert noise.apply(obs)["events"] == []
        obs["clock"]["elapsed"] = 4.
        seen = noise.apply(obs)
        assert seen["events"][0]["estimated"]
        assert seen["events"][0]["time"] == 1.
        assert not seen["opponent_events_complete"]
    assert noises[0].event_visibility == noises[1].event_visibility
    dropped = ObservationNoise(np.random.default_rng(3), entities=0., hud=0., events=1., event_delay=0.)
    assert dropped.apply(obs)["events"] == dropped.apply(obs)["events"] == []


class DeterministicPolicy(torch.nn.Module):
    def __init__(self, play):
        super().__init__()
        self.play = play

    def forward(self, batch, hidden=None):
        legal = batch["legal"]
        scores = torch.full(legal.shape, -1e9, device=legal.device)
        choices = torch.nonzero(legal[0, 0, 2:]).flatten()
        action = int(choices[0]) + 2 if self.play and choices.numel() else 0
        scores[..., action] = 0.
        return scores, torch.zeros(legal.shape[:2], device=legal.device), None


def test_simulated_confirmation_lockout_prevents_unrealistic_rapid_combos():
    config = Config(duration=30, overtime=0, confirmation_delay=2.25)
    episode = rollout(DeterministicPolicy(True), "balanced", config, 9, 0)
    plays = [t for t, a in zip(episode["times"], episode["actions"]) if a >= 2]
    assert len(plays) >= 2 and min(np.diff(plays)) >= 2.25
    assert episode["forced_waits"] > 0
    for row, action in zip(episode["rows"], episode["actions"]):
        assert row["legal"][action]


def test_cap_diagnostic_counts_resource_reaching_cap_between_decisions():
    config = Config(duration=30, overtime=0, decision_interval=2.)
    episode = rollout(DeterministicPolicy(False), DeterministicPolicy(False), config, 7, 0)
    env, expected = Sandbox(7, duration=30), 0.
    while not env.done:
        expected += .25 if env.elixir[0] >= 9.99 else 0.
        env.advance(.25)
    assert episode["elixir_cap_seconds"] == expected > 0


def test_selection_prefers_beating_strong_opponents_to_farming_weak_ones():
    weak_wins = {"score": .6, "strong_opponent_score": 0.}
    strong_wins = {"score": .5, "strong_opponent_score": .4}
    assert selection_key(strong_wins, strong_wins) > selection_key(weak_wins, weak_wins)


def test_expanded_curriculum_is_seeded_and_includes_prior_failures():
    assert {"air_with_ground_defenders", "split_pressure", "low_health_defense", "spell_finish"} <= set(SCENARIOS)
    for scenario in SCENARIOS:
        a, b = Sandbox(3), Sandbox(3)
        apply_scenario(a, scenario)
        apply_scenario(b, scenario)
        assert a.observe() == b.observe()
        assert not a.done and all(u.hp > 0 for u in a.units)
    p, obs = a.profile, a.observe()
    assert decide(p, obs)[1] == "Verified spell lethal"


@pytest.mark.parametrize("options", [
    {"rollout_batch_size": 0}, {"rollout_batch_size": 1.5}, {"hud_dropout": .6},
    {"event_dropout": -1}, {"event_delay": float("nan")}, {"confirmation_delay": -1},
    {"evaluate_every": 0}, {"architecture": "unknown"}, {"tactical_defense": "unknown"},
])
def test_new_training_options_reject_invalid_values(options):
    with pytest.raises(ValueError):
        Config(**options).validate()


def test_training_batches_rollouts_and_evaluates_final_iteration():
    config = Config(iterations=3, games_per_iteration=3, rollout_batch_size=2, evaluate_every=2,
                    evaluation_games=2, hidden=64, duration=10, overtime=0, warmup_steps=0)
    result = train(config)
    assert result["schema"] == SCHEMA and result["status"] == "completed"
    assert [h["evaluated"] for h in result["history"]] == [False, True, True]
    assert all([m["episodes"] for m in h["optimization"]] == [2, 1] for h in result["history"])
    assert result["test"]["paired_score_interval_95"] is None
    with pytest.raises(ValueError, match="lineage"):
        train(replace(config, architecture=V3_SCHEMA, initialize=result["id"] + "/best.pt"))


def test_cli_exposes_batching_noise_timing_and_explicit_architecture(monkeypatch, capsys):
    import royale.competitive_learning as learning
    configs = []
    monkeypatch.setattr(learning, "train", lambda config, **kw: configs.append(config) or {})
    cli.main(["--json", "train-competitive", "--rollout-batch-size", "8", "--hud-dropout", ".2",
              "--event-dropout", ".3", "--event-delay", "1", "--confirmation-delay", "2.5",
              "--evaluate-every", "5", "--architecture", V3_SCHEMA])
    config = configs[0]
    assert config.rollout_batch_size == 8 and config.hud_dropout == .2
    assert config.event_dropout == .3 and config.event_delay == 1
    assert config.confirmation_delay == 2.5 and config.evaluate_every == 5
    assert config.architecture == V3_SCHEMA


def test_v4_learns_different_counters_for_identical_hands():
    torch.manual_seed(9)
    env = Sandbox()
    env.hands[0] = ["mini-pekka", "musketeer", "giant", "fireball"]
    env.elixir[0] = 10
    rows = []
    for card in ("giant", "minions"):
        env.units = [Unit(1, card, 1, 3, 22, 100, 100, 0)]
        rows.append(features(env.observe(), env.profile))
    batch = {key: torch.cat([tensor_sequence([row])[key] for row in rows]) for key in rows[0]}
    target = torch.tensor([DECK.index("mini-pekka"), DECK.index("musketeer")])
    model = make_model(64)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    for _ in range(80):
        scores, _, _ = model(batch)
        probabilities = conditional_cards(scores)[:, 0]
        loss = torch.nn.functional.nll_loss(probabilities.clamp_min(1e-9).log(), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert probabilities.argmax(-1).tolist() == target.tolist()
    assert float(probabilities[torch.arange(2), target].min()) > .9


def test_matched_comparison_preserves_every_seed_and_refuses_overwrite(tmp_path, monkeypatch):
    import royale.competitive_experiments as experiments
    from dataclasses import asdict
    calls = []

    def fake_train(config, **kwargs):
        calls.append(config)
        result = {"games": 20, "wins": 5, "draws": 0, "losses": 15, "score": .25,
                  "strong_opponent_score": .4 if config.architecture == SCHEMA else .2}
        return {"schema": config.architecture, "config": asdict(config), "test": result,
                "robust_test": dict(result)}

    monkeypatch.setattr(experiments, "train", fake_train)
    path = tmp_path / "comparison.json"
    result = experiments.compare(Config(), [42, 43, 44], path)
    assert result["status"] == "completed" and len(calls) == 6
    assert result["summary"]["v4_minus_v3"]["test"]["mean_delta"] == pytest.approx(.2)
    assert result["summary"]["architectures"][SCHEMA]["test"]["games"] == 60
    assert [(c.seed, c.architecture) for c in calls] == [
        (seed, schema) for seed in (42, 43, 44) for schema in (V3_SCHEMA, SCHEMA)]
    with pytest.raises(ValueError, match="exists"):
        experiments.compare(Config(), [42], path)
    with pytest.raises(ValueError, match="unique"):
        experiments.compare(Config(), [42, 42], tmp_path / "other.json")


def test_failed_comparison_keeps_completed_runs(tmp_path, monkeypatch):
    import royale.competitive_experiments as experiments
    calls = []

    def fake_train(config, **kwargs):
        calls.append(config)
        if len(calls) == 2:
            raise RuntimeError("test failure")
        return {"schema": V3_SCHEMA, "config": {"seed": 42}}

    monkeypatch.setattr(experiments, "train", fake_train)
    path = tmp_path / "failed.json"
    with pytest.raises(RuntimeError, match="test failure"):
        experiments.compare(Config(), [42], path)
    report = store.read_json(path)
    assert report["status"] == "failed" and len(report["runs"]) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_v4_cpu_cuda_parity_and_finite_batched_training():
    torch.manual_seed(21)
    cpu = make_model(64).eval()
    gpu = copy.deepcopy(cpu).to("cuda:0")
    env = Sandbox(21)
    env.units = [Unit(1, "giant", 1, 3, 22, 2000, 2400, 0)]
    row = features(env.observe(), env.profile)
    with torch.no_grad():
        expected = cpu(tensor_sequence([row]))
        actual = gpu(tensor_sequence([row], "cuda:0"))
    for a, b in zip(expected, actual):
        assert torch.allclose(a, b.cpu(), atol=2e-5, rtol=1e-5)
    config = Config(duration=10, overtime=0, hidden=64, device="cuda:0", ppo_epochs=1)
    episodes = [rollout(gpu, "balanced", config, seed, seed % 2, sample=True) for seed in (8, 9)]
    loss = update(gpu, torch.optim.AdamW(gpu.parameters(), lr=1e-4), episodes, config)
    assert np.isfinite(loss) and gpu.optimization_metrics["episodes"] == 2
    assert all(torch.isfinite(p).all() for p in gpu.parameters())


def test_tactical_ablation_pairs_seeds_sides_and_scenarios():
    from royale.tactical_benchmark import compare
    report = compare(games=4, scenarios=("opening", "air_with_ground_defenders"),
                     duration=10, overtime=0)
    old, new = report["matches"].values()
    assert [(r["seed"], r["side"], r["scenario"]) for r in old] == [
        (r["seed"], r["side"], r["scenario"]) for r in new]
    assert report["summary"]["legacy_count"]["all"]["games"] == 4
    assert report["live_win_rate"] is None and report["live_inputs_sent"] == 0
    with pytest.raises(ValueError, match="even"):
        compare(games=3)


def test_legacy_tactical_ablation_always_restores_current_coverage(monkeypatch):
    from royale import board_tactics, tactical_benchmark
    original = board_tactics.defensive_coverage

    def fail(*args, **kwargs):
        raise RuntimeError("test failure")

    monkeypatch.setattr(tactical_benchmark, "scripted_action", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        tactical_benchmark.match(42, 0, "opening", "balanced", legacy=True, duration=10, overtime=0)
    assert board_tactics.defensive_coverage is original
