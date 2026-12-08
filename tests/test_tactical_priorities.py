import copy

import numpy as np
import pytest

from royale import tactical_benchmark
from royale.positioning import RANGED, ranged_placement_check
from royale.tactical_priorities import matchup, tower_danger
from test_board_tactics import entity
from test_champion_positioning import decision, setup


@pytest.mark.parametrize("hp", [None, float("nan"), -1., 2., "unknown", True])
def test_uncertain_splash_health_never_certifies_safe_swarm(hp):
    threat = {**entity("wizard", 3, 20), "health_fraction": hp}
    score, tags = matchup("minions", threat, [threat])
    assert score == -4. and "splash" in tags[0]


def test_splash_target_compatibility_and_near_dead_evidence():
    threat = entity("valkyrie", 3, 20)
    assert matchup("minions", threat, [threat])[0] == 1.25
    assert matchup("skeletons", threat, [threat])[0] == -4.
    threat["health_fraction"] = .1
    assert matchup("skeletons", threat, [threat])[0] == 0.


def test_supporting_anti_air_removes_free_air_counter_bonus():
    giant, support = entity("giant", 3, 20), entity("musketeer", 3, 17)
    assert matchup("minions", giant, [giant])[0] == 1.25
    assert matchup("minions", giant, [giant, support])[0] == 0.
    support["tile"] = [14, 17]
    assert matchup("minions", giant, [giant, support])[0] == 1.25


def test_supporting_splash_penalizes_fragile_counter_not_just_primary():
    giant, support = entity("giant", 3, 20), entity("wizard", 3, 17)
    assert matchup("minions", giant, [giant, support])[0] == -4.


def test_group_scoring_counts_only_targets_the_defender_can_hit():
    swarm = [entity("skeleton", x, 20) for x in (3, 4, 5)]
    assert matchup("mini-pekka", swarm[0], swarm)[0] == -2.
    assert matchup("valkyrie", swarm[0], swarm)[0] == 1.5
    air = [entity("minion", x, 20) for x in (3, 4, 5)]
    assert matchup("valkyrie", air[0], air)[0] == 0.
    assert matchup("wizard", air[0], air)[0] == 1.5


def test_building_bonus_is_specific_to_suitable_pushes():
    assert matchup("cannon", entity("hog-rider", 3, 20), [])[0] == 1.25
    assert matchup("cannon", entity("musketeer", 3, 20), [])[0] == 0.
    assert matchup("elixir-collector", entity("giant", 3, 20), [])[0] == 0.


@pytest.mark.parametrize("tower", [{}, {"hp": 100}, {"valid": True},
                                 {"valid": True, "hp": float("nan")},
                                 {"valid": True, "hp": -1}, {"valid": True, "hp": True}])
def test_unknown_tower_hp_adds_no_invented_urgency(tower):
    score, evidence = tower_danger(entity("giant", 3, 23), {"towers": {"own_left": tower}})
    assert score == 0. and evidence["health_basis"] == "unknown"


def test_tower_priority_uses_health_proximity_and_direction():
    threat = entity("giant", 3, 23)
    obs = {"towers": {"own_left": {"valid": True, "hp": 200, "max_hp": 3000}}}
    low, evidence = tower_danger(threat, obs)
    assert 0 < low <= 4 and evidence["health_basis"] == "observed_fraction"
    obs["towers"]["own_left"]["hp"] = 3000
    assert tower_danger(threat, obs)[0] < low
    obs["towers"]["own_left"]["hp"] = 200
    assert tower_danger({**threat, "tile": [3, 13]}, obs)[0] == 0.
    away = {**threat, "motion_samples": 3, "velocity": [0, -2]}
    assert tower_danger(away, obs)[0] == pytest.approx(low * .25)
    away["motion_samples"] = 1
    assert tower_danger(away, obs)[0] == low


def test_destroyed_lane_tower_switches_to_observed_king_health():
    obs = {"towers": {"own_left": {"valid": True, "hp": 0},
                       "own_king": {"valid": True, "hp": 200}}}
    score, evidence = tower_danger(entity("giant", 7, 27), obs)
    assert score > 0 and evidence["tower"] == "own_king"
    assert evidence["health_basis"] == "absolute_hp_band"


def test_enabled_matchups_changes_minions_into_splash_to_safe_defender():
    p, obs = setup(["minions", "musketeer", "arrows", "battle-ram"],
                   enemies=[entity("wizard", 3, 19)], elixir=4)
    assert decision(p, obs)[0][0] == "minions"
    p.tactical_strategy = "matchups"
    (card, tile), _, candidates = decision(p, obs)
    assert card == "musketeer"
    assert ranged_placement_check(card, tile, obs, p)["allowed"]
    assert any(c.get("defense", {}).get("matchup_adjustment") == -4 for c in candidates)


def test_tower_priority_redirects_equal_split_pressure_to_weak_lane():
    p, obs = setup(["knight", "arrows", "fireball", "battle-ram"],
                   enemies=[entity("knight", 3, 21), entity("knight", 14, 21)], elixir=3)
    obs["towers"] = {"own_left": {"valid": True, "hp": 3000, "max_hp": 3000},
                     "own_right": {"valid": True, "hp": 200, "max_hp": 3000}}
    assert decision(p, obs)[0][1][0] < 8.5
    p.tower_priority = True
    assert decision(p, obs)[0][1][0] > 8.5


@pytest.mark.parametrize("strategy,priority", [("basic", False), ("matchups", False),
                                               ("basic", True), ("matchups", True)])
def test_priority_switches_preserve_legal_mask_and_ranged_guard(strategy, priority):
    rng = np.random.default_rng(927)
    for _ in range(25):
        enemies = [entity(str(rng.choice(["knight", "wizard", "hog-rider", "minion"])),
                          float(rng.uniform(1, 16)), float(rng.uniform(16, 28))) for _ in range(4)]
        p, obs = setup(["musketeer", "minions", "knight", "cannon"], enemies=enemies,
                       elixir=int(rng.integers(0, 11)))
        p.tactical_strategy, p.tower_priority = strategy, priority
        before = copy.deepcopy(obs)
        (card, tile), _, _ = decision(p, obs)
        if card in RANGED:
            assert ranged_placement_check(card, tile, obs, p)["allowed"]
        assert obs == before


def test_comparison_pairs_seeds_sides_scenarios_and_opponents():
    result = tactical_benchmark.compare_priorities(games=8, duration=10, overtime=0)
    rows = result["matches"]
    key = lambda r: (r["seed"], r["side"], r["scenario"], r["opponent"])
    for variant in rows.values():
        assert list(map(key, variant)) == list(map(key, rows["basic"]))
    assert result["live_win_rate"] is None and result["live_inputs_sent"] == 0
    assert len({r["scenario"] for r in rows["basic"]}) == 4
    with pytest.raises(ValueError):
        tactical_benchmark.compare_priorities(games=3)
