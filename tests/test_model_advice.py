import numpy as np
import pytest

from royale.board_tactics import replay_preference, select
from royale.live_policy import decode, visible_mask
from royale.placement_diagnostics import start_trace
from royale.positioning import ranged_placement_check
from test_board_tactics import entity, setup


def advice_setup(hand=None, elixir=4, entities=None):
    p, obs = setup(hand or ["knight", "giant", "fireball", "arrows"], elixir, entities)
    p.model_advice_weight = 2.
    p.model_advice_min_probability = .4
    p.positioning_strategy = "threat_aware"
    return p, obs


def model_scores(p, obs, card="knight", tile=(14, 19), *, play=.95, confidence=.9):
    mask = visible_mask(obs, p)
    scores = np.full(len(mask), -np.inf, np.float32)
    scores[0] = np.log(1 - play)
    available = [c for i, c in enumerate(p.deck) if mask[2 + i * 576:2 + (i + 1) * 576].any()]
    for i, identity in enumerate(p.deck):
        offset = 2 + i * 576
        legal = mask[offset:offset + 576]
        if not legal.any():
            continue
        mass = confidence if identity == card else (1 - confidence) / max(1, len(available) - 1)
        weights = np.where(legal, 1e-4, 0.)
        target = tile[1] * 18 + tile[0]
        if legal[target]:
            weights[target] = 1
        weights /= weights.sum()
        scores[offset:offset + 576][legal] = np.log(play * mass * weights[legal])
    return scores


def decide(p, obs, scores):
    mask = visible_mask(obs, p)
    trace = start_trace(p.deck, scores, mask)
    action, reason, candidates = select(obs, p, mask, scores, diagnostics=trace)
    assert mask[action]
    return decode(action, p.deck), reason, candidates, trace


def test_confident_model_adds_a_play_without_a_tactical_proposal():
    p, obs = advice_setup(elixir=3)
    scores = model_scores(p, obs)
    p.model_advice_weight = 0
    assert decide(p, obs, scores)[0] == (None, None)
    p.model_advice_weight = 2
    result, reason, _, trace = decide(p, obs, scores)
    assert result == ("knight", (14, 19))
    assert reason == "Follow confident replay recommendation"
    assert trace["model_advice"]["followed_card"]


def test_model_can_replace_default_giant_push_with_preferred_card():
    p, obs = advice_setup(elixir=10)
    scores = model_scores(p, obs)
    p.model_advice_weight = 0
    assert decide(p, obs, scores)[0][0] == "giant"
    p.model_advice_weight = 2
    assert decide(p, obs, scores)[0][0] == "knight"


def test_advice_uses_card_mass_not_largest_individual_tile():
    p, obs = advice_setup()
    mask = visible_mask(obs, p)
    scores = np.full(len(mask), -np.inf)
    scores[0] = np.log(.1)
    knight = 2 + p.deck.index("knight") * 576
    legal = np.flatnonzero(mask[knight:knight + 576])
    scores[knight + legal] = np.log(.6 / len(legal))
    fireball = 2 + p.deck.index("fireball") * 576 + 6 * 18 + 3
    scores[fireball] = np.log(.3)
    advice, _ = replay_preference(scores, mask, p.deck)
    assert advice["card"] == "knight" and advice["card_probability"] == pytest.approx(2 / 3)


def test_model_wait_is_respected_except_when_leaking_elixir():
    p, obs = advice_setup(elixir=8)
    scores = model_scores(p, obs, play=.01)
    result, reason, _, _ = decide(p, obs, scores)
    assert result == (None, None) and reason == "Follow replay recommendation to wait"
    obs["elixir"] = 10
    assert decide(p, obs, model_scores(p, obs, play=.01))[0][0] is not None


def test_urgent_defense_cannot_be_overridden_by_offensive_model_card_or_wait():
    p, obs = advice_setup(elixir=8, entities=[entity("giant", 3, 23)])
    for play in (.99, .01):
        result, _, candidates, trace = decide(p, obs, model_scores(p, obs, "giant", play=play))
        assert result[0] == "knight" and result[1][0] < 9
        assert candidates[0]["priority"] == 1
        if play == .99:
            assert trace["model_advice"]["veto"] == "preserve_defense_or_late_lead"


def test_confident_fireball_advice_can_target_one_valuable_support():
    p, obs = advice_setup(entities=[entity("wizard", 13, 12)])
    scores = model_scores(p, obs, "fireball", tile=(3, 6))
    p.model_advice_weight = 0
    assert decide(p, obs, scores)[0][0] is None
    p.model_advice_weight = 2
    result, reason, _, _ = decide(p, obs, scores)
    assert result == ("fireball", (13, 12))
    assert reason == "Follow replay advice: hit valuable predicted target"


@pytest.mark.parametrize("change", [
    {"unit": "skeleton"}, {"motion_samples": 1},
    {"position_uncertainty_tiles": 3}, {"velocity": [float("nan"), 0]},
])
def test_fireball_advice_keeps_value_and_impact_checks(change):
    enemy = {**entity("wizard", 13, 12), **change}
    p, obs = advice_setup(entities=[enemy])
    assert decide(p, obs, model_scores(p, obs, "fireball"))[0][0] != "fireball"


def test_model_cannot_throw_spells_at_empty_ground_or_healthy_towers():
    p, obs = advice_setup(elixir=10)
    obs["towers"] = {"enemy_left": {"valid": True, "hp": 3000}}
    p.tower_finish_strategy = "conservative"
    # Unusable spell advice must not suppress useful alternatives at full elixir.
    assert decide(p, obs, model_scores(p, obs, "fireball", tile=(3, 6)))[0][0] == "giant"


def test_low_confidence_advice_does_not_add_ungrounded_play():
    p, obs = advice_setup(elixir=3)
    p.model_advice_min_probability = .95
    assert decide(p, obs, model_scores(p, obs, confidence=.6))[0] == (None, None)


@pytest.mark.parametrize("problem", ["board", "hand", "elixir", "recent_play"])
def test_model_advice_cannot_bypass_observation_and_execution_gates(problem):
    p, obs = advice_setup(elixir=3)
    scores = model_scores(p, obs)
    if problem == "board":
        obs["board_ready"] = False
    elif problem == "hand":
        obs["valid"] = False
    elif problem == "elixir":
        obs["elixir"] = 0
    else:
        obs["events"] = [{"side": "own", "time": 19.9}]
    assert decide(p, obs, scores)[0] == (None, None)


def test_unsafe_model_ranged_tile_is_repositioned_or_rejected():
    p, obs = advice_setup(["musketeer", "giant", "fireball", "arrows"], entities=[
        {**entity("mini-pekka", 7, 22), "motion_samples": 1, "position_uncertainty_tiles": .6}])
    result, _, _, _ = decide(p, obs, model_scores(p, obs, "musketeer", tile=(7, 23)))
    if result[0] == "musketeer":
        assert result[1] != (7, 23)
        assert ranged_placement_check(result[0], result[1], obs, p)["allowed"]
    else:
        assert result == (None, None)
