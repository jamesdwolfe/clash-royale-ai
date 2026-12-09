import copy
import json

import numpy as np
import pytest

from royale.board_tactics import select
from royale.live_policy import AllDeckPreview, decode, visible_mask
from royale.placement_diagnostics import start_trace
from royale.placement_model import proposal_for_card, rank_tile
from royale.spell_finishing import finishing_options, tower_damage
from test_board_tactics import entity, setup
from test_live_general import general_profile


def finishing_setup(hp=100, elixir=10):
    profile, obs = setup(["fireball", "arrows", "giant", "knight"], elixir=elixir)
    profile.spell_tower_damage = {"fireball": 150, "arrows": 70}
    obs["towers"] = {"enemy_left": {"valid": True, "hp": hp}}
    obs["clock"].update(remaining=120, phase="regulation")
    return profile, obs


def decision(profile, obs, scores=None, mask=None):
    mask = visible_mask(obs, profile) if mask is None else mask
    scores = np.zeros(len(mask)) if scores is None else scores
    trace = start_trace(profile.deck, scores, mask)
    action, reason, candidates = select(obs, profile, mask, scores, diagnostics=trace)
    assert mask[action]
    return decode(action, profile.deck), reason, candidates, trace


def test_reviewed_damage_wins_over_level_estimate():
    p, _ = finishing_setup()
    p.tower_finish_strategy, p.levels = "conservative", {"fireball": 16}
    assert tower_damage(p, "fireball") == {"damage": 150, "source": "reviewed_override"}


def test_reviewed_float_damage_from_sandbox_and_other_spells_stay_supported():
    p, obs = finishing_setup(150)
    p.spell_tower_damage["fireball"] = 150.
    assert decision(p, obs)[1] == "Verified spell lethal"
    p.deck = sorted(["rocket" if c == "fireball" else c for c in p.deck])
    p.costs["rocket"] = 6
    p.spells = ["arrows", "rocket"]
    p.spell_tower_damage = {"rocket": 300}
    obs["hand"][0] = "rocket"
    assert decision(p, obs)[0] == ("rocket", (3, 6))


def test_unknown_levels_use_conservative_minimum_not_tournament_level():
    p, obs = finishing_setup(70)
    p.spell_tower_damage = {}
    assert tower_damage(p, "fireball") is None
    p.tower_finish_strategy, p.levels = "conservative", {}
    damage = tower_damage(p, "fireball")
    assert damage["damage"] == 70 and not damage["level_known"] and damage["level_used"] == 3
    assert tower_damage(p, "arrows")["damage"] == 27
    before = copy.deepcopy(obs)
    assert decision(p, obs)[0] == ("fireball", (3, 6))
    assert obs == before and p.levels == {}
    obs["towers"]["enemy_left"]["hp"] = 100
    assert decision(p, obs)[0][0] != "fireball"


def test_configured_level_estimate_is_labeled_and_rounded_down():
    p, _ = finishing_setup()
    p.spell_tower_damage = {}
    p.tower_finish_strategy, p.levels = "conservative", {"fireball": 11}
    damage = tower_damage(p, "fireball")
    assert damage["damage"] == 151
    assert damage["source"] == "conservative_level_estimate" and damage["level_known"]
    assert tower_damage(p, "giant") is None
    p.deck.remove("fireball")
    assert tower_damage(p, "fireball") is None


@pytest.mark.parametrize("hp", [None, True, "100", float("nan"), float("inf"), -1, 0])
def test_unknown_or_invalid_tower_hp_cannot_trigger_finish(hp):
    p, obs = finishing_setup(hp)
    assert finishing_options(obs, p, visible_mask(obs, p)) == []


@pytest.mark.parametrize("field,value", [("valid", False), ("destroyed", True)])
def test_unreadable_or_destroyed_tower_is_not_targeted(field, value):
    p, obs = finishing_setup()
    obs["towers"]["enemy_left"][field] = value
    assert finishing_options(obs, p, visible_mask(obs, p)) == []


def test_single_spell_finish_beats_model_and_defense_and_preserves_exact_aim():
    p, obs = finishing_setup(150)
    p.model_advice_weight = 2.
    obs["entities"] = [entity("giant", 3, 26)]
    mask = visible_mask(obs, p)
    scores = np.full(len(mask), -np.inf)
    scores[0] = 0
    # A reviewed lethal does not require the replay model to assign its tile mass.
    (card, tile), reason, candidates, trace = decision(p, obs, scores)
    assert (card, tile) == ("fireball", (3, 6))
    assert reason == "Verified spell lethal"
    assert candidates[0]["tower_finish"]["total_damage"] == 150
    json.dumps(candidates, allow_nan=False)
    proposal = proposal_for_card(trace, card)
    legal = np.arange(576)
    chosen, details = rank_tile(card, obs, p, legal, np.zeros(576), np.ones(576), proposal, "hybrid")
    assert chosen is None and details["decline_reason"] == "spell_aim_preserved"


def test_cheapest_single_spell_and_king_tower_have_priority():
    p, obs = finishing_setup(50)
    assert decision(p, obs)[0] == ("arrows", (3, 6))
    obs["towers"]["enemy_king"] = {"valid": True, "hp": 150}
    assert decision(p, obs)[0] == ("fireball", (8, 2))


def test_tower_danger_bonus_cannot_overwrite_finisher_priority():
    p, obs = finishing_setup(150)
    p.model_advice_weight, p.tower_priority = 2., True
    obs["entities"] = [entity("giant", 3, 25)]
    obs["towers"]["own_left"] = {"valid": True, "hp": 50}
    assert decision(p, obs)[0] == ("fireball", (3, 6))


def test_placement_proposal_matches_priority_not_just_raw_utility():
    trace = {"proposals": [
        {"card": "fireball", "action_id": 1, "candidate_score": 50., "priority": 0},
        {"card": "fireball", "action_id": 2, "candidate_score": 20., "priority": 2},
    ]}
    assert proposal_for_card(trace, "fireball")["action_id"] == 2


def test_combo_requires_both_spells_in_hand_and_full_cost_available():
    p, obs = finishing_setup(200, elixir=7)
    (card, tile), _, candidates, _ = decision(p, obs)
    assert (card, tile) == ("fireball", (3, 6))
    finish = candidates[0]["tower_finish"]
    assert finish["casts"] == 2 and finish["total_cost"] == 7 and finish["total_damage"] == 220
    obs["elixir"] = 6
    assert not finishing_options(obs, p, visible_mask(obs, p))
    obs["elixir"], obs["hand"][1] = 10, "musketeer"
    assert not finishing_options(obs, p, visible_mask(obs, p))


def test_combo_waits_for_first_impact_then_rechecks_visible_hp():
    p, obs = finishing_setup(200, elixir=7)
    obs.update(live_spell_timing=True, observation_age_seconds=.2, input_delay_seconds=.12)
    obs["events"] = [{"side": "own", "kind": "play", "card": "fireball",
                      "time": 19., "tile": [3, 6]}]
    assert not finishing_options(obs, p, visible_mask(obs, p))
    obs["clock"]["elapsed"] = 25
    obs["hand"][0], obs["elixir"] = "musketeer", 3
    # No speculative subtraction of the first spell from a stale reading.
    assert not finishing_options(obs, p, visible_mask(obs, p))
    obs["towers"]["enemy_left"]["hp"] = 50
    assert decision(p, obs)[0] == ("arrows", (3, 6))


def test_combo_does_not_spend_defensive_reserve_or_ignore_deadline():
    p, obs = finishing_setup(200, elixir=7)
    obs["entities"] = [entity("giant", 3, 21)]
    assert not any(c.get("tower_finish") for c in decision(p, obs)[2])
    obs["entities"] = []
    obs["clock"]["remaining"] = 1
    assert not finishing_options(obs, p, visible_mask(obs, p))


def test_finisher_is_never_relocated_to_an_unrelated_legal_tile():
    p, obs = finishing_setup()
    mask = np.zeros_like(visible_mask(obs, p))
    mask[0] = True
    mask[2 + p.deck.index("fireball") * 576 + 25 * 18 + 3] = True
    assert not finishing_options(obs, p, mask)


def test_live_decision_exposes_damage_basis_and_model_advice():
    p = general_profile()
    p.policy_strategy, p.tower_finish_strategy = "board_assisted", "conservative"
    p.model_advice_weight, p.levels = 2., {}
    _, obs = finishing_setup(70)
    model = object.__new__(AllDeckPreview)
    model.step = 1
    result = model.decision_from_scores(np.full(4610, -10., np.float32), obs, p)
    assert result["card"] == "fireball"
    assert result["tower_finish"]["spells"][0]["source"] == "conservative_minimum_level"
    assert result["model_advice"]["enabled"] and result["tower_finish_strategy"] == "conservative"
    assert not result["execution_permitted"]


@pytest.mark.parametrize("update", [
    {"model_advice_weight": -1}, {"model_advice_weight": float("nan")},
    {"model_advice_weight": 4}, {"model_advice_min_probability": .1},
    {"tower_finish_strategy": "guess"},
])
def test_profile_rejects_invalid_advice_and_damage_settings(update):
    p = general_profile()
    with pytest.raises(ValueError):
        type(p)(**{**p.model_dump(), **update})
