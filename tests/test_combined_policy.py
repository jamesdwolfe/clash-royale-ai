import copy
import json
import time
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from royale import cli, store
from royale.combined_policy import (CombinedPolicy, Config, bundle_path, create_bundle,
                                    load_bundle, rerank, selected)
from royale.competitive_policy import CONTEXT, SPATIAL_SCHEMA, make_model
from royale.console_service import ConsoleService
from royale.learning import save_checkpoint
from royale.multideck_data import ACTION_SCHEMA, N_ACTIONS, SCHEMA
from royale.multideck_learning import DeckPolicy
from royale.simulator import DECK, RULES_HASH, VOCABULARY, Sandbox
from test_autoplay import PERMISSION, ready


@pytest.fixture
def components():
    torch.manual_seed(22)
    replay = store.WORKSPACE / "multideck" / "runs" / "replay-fixture"
    board = store.WORKSPACE / "competitive-runs" / "board-fixture"
    replay.mkdir(parents=True)
    board.mkdir(parents=True)
    save_checkpoint(replay / "best.pt", {
        "schema": SCHEMA, "action_schema": ACTION_SCHEMA, "vocabulary": VOCABULARY,
        "config": {"hidden": 64}, "step": 3, "model": DeckPolicy(len(VOCABULARY), 64).state_dict()})
    save_checkpoint(board / "best.pt", {
        "schema": SPATIAL_SCHEMA, "rules_hash": RULES_HASH, "vocabulary": VOCABULARY,
        "context_features": CONTEXT, "hidden": 64,
        "model": make_model(64, schema=SPATIAL_SCHEMA).state_dict(), "step": 2, "live_compatible": False})
    for path in (replay, board):
        store.atomic_json(path / "run.json", {"id": path.name, "status": "completed", "created_at": store.utc()})
    return "all/replay-fixture/best.pt", "competitive/board-fixture/best.pt"


def scores(actions, probabilities):
    result = np.full(N_ACTIONS, -1e9, dtype=np.float32)
    result[actions] = np.log(probabilities)
    return result


def masked(*actions):
    result = np.zeros(N_ACTIONS, dtype=bool)
    result[[0, *actions]] = True
    return result


@pytest.mark.parametrize("a,b", [(2, 578), (2, 3)])
def test_board_can_rerank_card_or_tile_but_only_within_bound(a, b):
    r = scores([0, a, b], [.1, .9 * .51, .9 * .49])
    board = scores([0, a, b], [.1, .001, .899])
    fused, pool = rerank(r, board, masked(a, b), Config())
    assert selected(r) == a and selected(fused) == b
    assert set(pool) == {0, a, b}
    assert np.exp(fused).sum() == pytest.approx(1)
    r = scores([0, a, b], [.1, .89, .01])
    fused, _ = rerank(r, board, masked(a, b), Config())
    assert selected(fused) == a


def test_board_can_change_wait_play_timing_without_tile_count_bias():
    r = scores([0, 2], [.51, .49])
    board = scores([0, 2], [.01, .99])
    fused, _ = rerank(r, board, masked(2), Config())
    assert selected(r) == 0 and selected(fused) == 2
    inverse, _ = rerank(board, r, masked(2), Config())
    assert selected(inverse) == 2  # Bounded disagreement cannot erase overwhelming prior odds.


def test_zero_board_weight_exactly_preserves_replay_choice():
    r = scores([0, 2, 578], [.2, .5, .3])
    board = scores([0, 2, 578], [.8, .1, .1])
    fused, _ = rerank(r, board, masked(2, 578), Config(board_weight=0))
    assert selected(fused) == selected(r)
    np.testing.assert_array_equal(fused[masked(2, 578)], r[masked(2, 578)])


def test_no_affordable_play_is_wait_and_illegal_high_scores_cannot_escape():
    r = scores([0, 2], [.1, .9])
    only_wait, pool = rerank(r, r, masked(), Config())
    assert selected(only_wait) == 0 and pool == [0] and np.exp(only_wait).sum() == 1
    r[1000] = 100
    legal, _ = rerank(r, r, masked(2), Config())
    assert not np.exp(legal[~masked(2)]).any() and selected(legal) == 2


@pytest.mark.parametrize("field,value", [("board_weight", -1), ("board_weight", float("nan")),
                                        ("board_weight", True), ("max_log_adjustment", float("inf")),
                                        ("replay_cards", 5), ("tiles_per_model", 0)])
def test_invalid_combination_configuration(field, value):
    with pytest.raises(ValueError):
        Config(**{field: value}).validate()


def test_reranking_rejects_nonfinite_scores_and_ability_masks():
    r = scores([0, 2], [.1, .9])
    for bad in (float("nan"), float("inf"), -float("inf")):
        b = r.copy()
        b[2] = bad
        with pytest.raises(ValueError, match="Nonfinite"):
            rerank(r, b, masked(2), Config())
    with pytest.raises(ValueError, match="starter"):
        rerank(r, r, masked(1, 2), Config())


def environment():
    env = Sandbox(12)
    env.elixir[0] = 10
    env.profile.policy_strategy = "board_assisted"
    return env


def test_bundle_integrity_pins_both_completed_components(components):
    result = create_bundle(*components)
    assert result["mode"] == "shadow" and not result["live_promoted"]
    assert load_bundle(result["reference"])["replay"] == "replay-fixture/best.pt"
    path = store.WORKSPACE / "competitive-runs" / "board-fixture" / "best.pt"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        CombinedPolicy(result["reference"])


def test_bundle_edits_and_incomplete_training_are_rejected(components):
    result = create_bundle(*components)
    path = bundle_path(result["reference"])
    metadata = store.read_json(path)
    store.atomic_json(path, {**metadata, "mode": "combined"})
    with pytest.raises(ValueError, match="integrity"):
        load_bundle(result["reference"])
    store.atomic_json(store.WORKSPACE / "competitive-runs" / "board-fixture" / "run.json",
                      {"status": "running"})
    with pytest.raises(ValueError, match="completed"):
        create_bundle(*components)


def test_shadow_preserves_baseline_and_caches_one_recurrent_step(components):
    bundle = create_bundle(*components)
    model, env = CombinedPolicy(bundle["reference"]), environment()
    calls = []
    handle = model.board.network.register_forward_hook(lambda *args: calls.append(1))
    observation = env.observe()
    expected = model.replay.predict(observation, env.profile)
    try:
        actual = model.predict(observation, env.profile)
        hidden = model.board.hidden.clone()
        again = model.predict(observation, env.profile)
    finally:
        handle.remove()
    assert actual["action_id"] == expected["action_id"]
    assert actual["combination"]["mode"] == "shadow"
    assert actual["combination"]["baseline"]["action_id"] == expected["action_id"]
    assert not actual["execution_permitted"] and calls == [1]
    assert actual == again and torch.equal(hidden, model.board.hidden)
    assert actual["combination"]["frames"] == 1
    json.dumps(actual, allow_nan=False)
    actual["combination"]["mode"] = "mutated"
    assert model.predict(observation, env.profile)["combination"]["mode"] == "shadow"


def test_combined_selects_its_proposal_and_resets_on_invalid_state(components):
    model = CombinedPolicy(create_bundle(*components, mode="combined")["reference"])
    env = environment()
    actual = model.predict(env.observe(), env.profile)
    assert actual["action_id"] == actual["combination"]["combined"]["action_id"]
    assert env.legal_mask()[actual["action_id"]]
    assert model.predict({**env.observe(), "board_ready": False}, env.profile)["action_id"] == 0
    assert model.board.hidden is None
    model.predict(env.observe(), env.profile)
    env.advance(6)
    assert model.predict(env.observe(), env.profile)["combination"]["frames"] == 1
    env.reset()
    assert model.predict(env.observe(), env.profile)["combination"]["frames"] == 1


def test_board_failure_is_audited_fallback_not_silent_override(components, monkeypatch):
    model = CombinedPolicy(create_bundle(*components, mode="combined")["reference"])
    env = environment()
    baseline = model.replay.predict(env.observe(), env.profile)
    monkeypatch.setattr(model.board, "action_scores", Mock(side_effect=ValueError("test nonfinite scores")))
    actual = model.predict(env.observe(), env.profile)
    assert actual["action_id"] == baseline["action_id"]
    assert actual["combination"]["fallback"] == "test nonfinite scores"
    assert actual["combination"]["fallbacks"] == 1 and model.board.hidden is None


def test_same_frame_changed_resources_invalidates_cache(components):
    model = CombinedPolicy(create_bundle(*components, mode="combined")["reference"])
    env = environment()
    model.predict(env.observe(), env.profile)
    env.elixir[0] = 0
    assert model.predict(env.observe(), env.profile)["action_id"] == 0


def test_unsupported_deck_and_ability_are_rejected(components):
    model = CombinedPolicy(create_bundle(*components)["reference"])
    env = environment()
    env.profile.ability_card = "knight"
    with pytest.raises(ValueError, match="ability"):
        model.validate_profile(env.profile)
    env.profile.ability_card = None
    env.profile.deck[0] = "cannon"
    with pytest.raises(ValueError, match="starter deck"):
        model.validate_profile(env.profile)


def test_model_picker_requires_explicit_selection_and_records_pinned_metadata(components):
    result = create_bundle(*components)
    c = ready()
    c.load_model(result["reference"])
    service = ConsoleService(controller=c)
    assert c.model_family == "combined" and not c.armed
    assert result["reference"] in [m["reference"] for m in service.models()]
    assert service._reference("latest").startswith("all/")
    c.start()
    session = store.read_json(store.WORKSPACE / "sessions" / c.session_id / "session.json")
    assert session["combination"]["replay_sha256"] == result["replay_sha256"]
    env = environment()
    c.observation = env.observe()
    c.observation["frame_id"] = c.frame.id
    c.frame.captured = time.monotonic()
    decision = c.step()
    assert not c.adapter.commands and decision["state"] in ("dry_run", "wait")
    assert "[replay]" in "\n".join(service.execute("combination"))
    with pytest.raises(ValueError, match="validation"):
        c.arm(PERMISSION)
    c.stop()
    assert c.model.board.hidden is None


def test_combined_controller_dispatches_only_one_selected_action(components, monkeypatch):
    model = CombinedPolicy(create_bundle(*components, mode="combined")["reference"])
    c = ready()
    c.model, c.model_family = model, "combined"
    c.start()
    action = 2 + DECK.index("knight") * 576 + 20 * 18 + 4
    decision = {"action_id": action, "card": "knight", "tile": [4, 20],
                "action": "knight [4, 20]", "execution_permitted": False}
    monkeypatch.setattr(model, "predict", lambda *args: copy.deepcopy(decision))
    c.arm(PERMISSION, experimental=True)
    c.frame.captured = time.monotonic()
    assert c.step()["state"] == "dispatched_unconfirmed"
    c.step()
    assert len(c.adapter.commands) == 1 and c.pending["card_key"] == "knight"


def test_cli_defaults_to_shadow_and_never_starts_emulator(components, capsys):
    cli.main(["--json", "combine-models", "--replay", components[0], "--board", components[1]])
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "shadow" and result["reference"].startswith("combined/")


def test_explicit_disagreement_changes_combined_but_not_shadow_action(components, monkeypatch):
    env = environment()
    env.hands[0] = ["knight", "archers", "giant", "fireball"]
    env.profile.policy_strategy = "neural"
    a, b = (2 + DECK.index(c) * 576 + 20 * 18 + 4 for c in ("knight", "archers"))
    replay = scores([0, a, b], [.1, .459, .441])
    board = scores([0, a, b], [.1, .001, .899])
    for mode, expected in (("shadow", a), ("combined", b)):
        model = CombinedPolicy(create_bundle(*components, mode=mode)["reference"])
        monkeypatch.setattr(model.replay, "action_scores", lambda *args: replay)
        monkeypatch.setattr(model.board, "action_scores", lambda *args: board)
        actual = model.predict(env.observe(), env.profile)
        assert actual["action_id"] == expected
        assert actual["combination"]["would_override_baseline"]
        assert actual["combination"]["combined"]["action_id"] == b


def test_combination_does_not_read_private_or_future_information(components):
    model = CombinedPolicy(create_bundle(*components, mode="combined")["reference"])
    env = environment()
    obs = env.observe()
    original = model.predict(obs, env.profile)
    model.reset()
    changed = copy.deepcopy(obs)
    changed.update(enemy_hand=["giant"], enemy_elixir=10, outcome=1)
    changed["events"] = [{"side": "enemy", "time": 100, "card": "giant", "tile": [3, 20], "kind": "play"}]
    other = model.predict(changed, env.profile)
    for key in ("replay", "board", "combined"):
        assert original["combination"][key] == other["combination"][key]


def test_paired_comparison_freezes_protocol_and_never_promotes(components, tmp_path, monkeypatch):
    import royale.combined_benchmark as benchmark
    reference = create_bundle(*components)["reference"]
    path = tmp_path / "comparison.json"
    original = benchmark.match

    def guarded(*args, **kwargs):
        saved = store.read_json(path)
        assert saved["protocol_frozen_at"] and saved["status"] == "running"
        return original(*args, **kwargs)

    monkeypatch.setattr(benchmark, "match", guarded)
    report = benchmark.compare(reference, path, games=6, duration=10, overtime=0)
    assert report["status"] == "completed" and not report["live_promoted"]
    assert report["live_inputs_sent"] == 0 and report["live_win_rate"] is None
    for mode, arms in report["matches"].items():
        schedule = [(m["seed"], m["side"], m["opponent"]) for m in arms["replay"]]
        for name, matches in arms.items():
            assert [(m["seed"], m["side"], m["opponent"]) for m in matches] == schedule
            assert report["summary"][mode][name]["illegal_proposals"] == 0
    with pytest.raises(ValueError, match="already exists"):
        benchmark.compare(reference, path, games=6, duration=10, overtime=0)
