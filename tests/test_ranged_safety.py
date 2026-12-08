import copy
import json
import time

import numpy as np
import pytest

from royale.board_state import Tracker
from royale.live_policy import AllDeckPreview, decode, visible_mask
from royale.positioning import RangedSafety, choose_tile, ranged_placement_check
from test_autoplay import PERMISSION, ready
from test_board_tactics import entity
from test_champion_positioning import setup, decision
from test_live_general import general_profile


def fresh(card, x, y):
    return {**entity(card, x, y), "motion_samples": 1, "velocity": [0., 0.],
            "position_uncertainty_tiles": .6, "confidence": .7}


def recorded_board(frame):
    if frame == 633:
        enemies = [fresh("goblins", 12.216391444206238, 14.223748341202736),
                   fresh("archers", 14.801900118589401, 12.449040025472641)]
        tile = (11, 18)
    else:
        enemies = [fresh("dart-goblin", x, y) for x, y in
                   [(14.7474, 13.7924), (13.7623, 13.7089), (13.9245, 14.7124)]]
        tile = (13, 19)
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"], enemies=enemies, elixir=4)
    obs.update(observation_age_seconds=.2, input_delay_seconds=.191)
    return p, obs, tile


@pytest.mark.parametrize("frame", [522, 633])
def test_recorded_bridge_drops_are_rejected_and_replacement_is_safe(frame):
    p, obs, old_tile = recorded_board(frame)
    unsafe = ranged_placement_check("musketeer", old_tile, obs, p)
    assert not unsafe["allowed"]
    assert unsafe["ready_horizon_seconds"] == pytest.approx(1.641)
    (card, tile), _, candidates = decision(p, obs)
    if card == "musketeer":
        assert tile != old_tile and ranged_placement_check(card, tile, obs, p)["allowed"]
        assert any(c.get("positioning", {}).get("safety", {}).get("allowed") for c in candidates)
    json.dumps(unsafe, allow_nan=False)


def test_secondary_melee_enemy_invalidates_otherwise_safe_primary_target_placement():
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"],
                   enemies=[fresh("knight", 14, 13)])
    tile = (11, 25)
    assert ranged_placement_check("musketeer", tile, obs, p)["allowed"]
    obs["entities"].append(fresh("mini-pekka", 11, 24))
    result = ranged_placement_check("musketeer", tile, obs, p)
    assert not result["allowed"] and result["threats_checked"] == 2
    assert result["limiting_threats"][0]["card"] == "mini-pekka"


def test_fresh_zero_motion_has_a_nonzero_approach_budget():
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"],
                   enemies=[fresh("goblins", 14, 14)])
    field = RangedSafety("musketeer", obs, p)
    assert field.hazards[0]["movement"] > 4 and not field.hazards[0]["trusted_motion"]
    assert not field.report(19 * 18 + 13)["allowed"]


def test_deployment_delay_and_uncertainty_can_only_remove_safe_tiles():
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"],
                   enemies=[fresh("knight", 9, 16)])
    before = RangedSafety("musketeer", obs, p).safe
    obs.update(observation_age_seconds=.5, input_delay_seconds=.5)
    obs["entities"][0]["position_uncertainty_tiles"] = 1.2
    after = RangedSafety("musketeer", obs, p).safe
    assert not (after & ~before).any() and after.sum() < before.sum()


def test_running_melee_path_is_checked_not_just_its_final_point():
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"],
                   enemies=[{**fresh("mini-pekka", 7, 18), "motion_samples": 4,
                             "velocity": [0., 3.], "confidence": .9}])
    result = ranged_placement_check("musketeer", (7, 19), obs, p)
    assert not result["allowed"] and result["limiting_threats"][0]["motion_trusted"]


def test_extreme_motion_cannot_be_silently_reinterpreted_as_slow_movement():
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"],
                   enemies=[{**fresh("knight", 3, 13), "motion_samples": 4, "velocity": [0, 8]}])
    result = ranged_placement_check("musketeer", (14, 29), obs, p)
    assert not result["allowed"] and "motion" in result["reason"]


def test_cycling_and_support_have_the_same_global_ranged_guard():
    enemy = fresh("mini-pekka", 3, 27)
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"], enemies=[enemy])
    legal = np.array([28 * 18 + 3], dtype=np.int64)
    assert choose_tile("musketeer", (3, 28), legal, obs, np.zeros(576), profile=p) is None
    tank = entity("giant", 3, 24, "own")
    obs["entities"].append(tank)
    assert choose_tile("musketeer", (3, 28), legal, obs, np.zeros(576), profile=p, anchor=tank) is None


def test_friendly_screen_is_only_a_ranking_bonus_never_a_safety_bypass():
    enemy = fresh("knight", 7, 18)
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"], enemies=[enemy])
    original = RangedSafety("musketeer", obs, p)
    obs["entities"].append({**entity("knight", 7, 20, "own"), "health_fraction": 1.})
    covered = RangedSafety("musketeer", obs, p)
    np.testing.assert_array_equal(original.safe, covered.safe)
    assert covered.cover(enemy, np.array([28 * 18 + 6]))[0] > 0


def test_recent_lost_track_reserves_space_without_becoming_a_visible_unit():
    tracker = Tracker()
    track = tracker.update([fresh("knight", 7, 22)], 1.)[0]
    assert tracker.update([], 1.2) == []
    recent = tracker.recent_enemy_positions(1.2)
    assert recent[0]["track_id"] == track["track_id"] and not recent[0]["visible"]
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"])
    obs["recent_enemy_positions"] = recent
    result = ranged_placement_check("musketeer", (7, 24), obs, p)
    assert not result["allowed"] and result["limiting_threats"][0]["recently_lost"]
    assert tracker.recent_enemy_positions(1.8) == []


def test_current_and_old_track_are_not_counted_twice():
    e = {**fresh("knight", 7, 18), "track_id": 3}
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"], enemies=[e])
    obs["recent_enemy_positions"] = [{**e, "visible": False, "last_seen_age_seconds": .2}]
    assert len(RangedSafety("musketeer", obs, p).hazards) == 1


def test_lower_confidence_enemy_still_blocks_a_close_ranged_drop():
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"],
                   enemies=[{**fresh("knight", 7, 22), "confidence": .4}])
    assert not ranged_placement_check("musketeer", (7, 24), obs, p)["allowed"]


def test_friendly_tank_bonus_never_changes_hard_enemy_clearance():
    e = fresh("knight", 7, 18)
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"], enemies=[e])
    before = RangedSafety("musketeer", obs, p)
    obs["entities"].append({**entity("giant", 7, 20, "own"), "health_fraction": .8})
    after = RangedSafety("musketeer", obs, p)
    np.testing.assert_array_equal(before.safe, after.safe)
    assert after.cover(e, np.array([28 * 18 + 6]))[0] > 0


def test_stale_or_nonfinite_timing_fails_closed_even_on_empty_board():
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"])
    for timing in ({"observation_age_seconds": 3.}, {"input_delay_seconds": float("nan")}):
        assert not ranged_placement_check("musketeer", (4, 28), {**obs, **timing}, p)["allowed"]


def test_airborne_friendlies_are_not_a_melee_tanking_screen():
    enemy = fresh("mini-pekka", 7, 18)
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"], enemies=[enemy],
                   own=[{**entity("minions", 7, 20, "own"), "health_fraction": 1.}])
    assert RangedSafety("musketeer", obs, p).cover(enemy, np.array([28 * 18 + 6]))[0] == 0


@pytest.mark.parametrize("bad", [{"tile": [float("nan"), 20]},
                               {"position_uncertainty_tiles": float("nan")}])
def test_malformed_enemy_geometry_fails_closed(bad):
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"],
                   enemies=[{**fresh("knight", 7, 18), **bad}])
    assert not ranged_placement_check("musketeer", (3, 28), obs, p)["allowed"]


def test_replay_only_mode_cannot_bypass_final_ranged_check():
    p = general_profile()
    p.positioning_strategy = "threat_aware"
    p.policy_strategy = "replay"
    obs = {"valid": True, "battle": True, "board_ready": True, "confidence": 1.,
           "hand": ["knight", "musketeer", "arrows", "fireball"], "elixir": 10,
           "entities": [fresh("mini-pekka", 7, 22)]}
    action = 2 + sorted(p.deck).index("musketeer") * 576 + 23 * 18 + 7
    scores = np.full(4610, -100., np.float32)
    scores[action] = 0
    policy = object.__new__(AllDeckPreview)
    policy.step = 1
    result = policy.decision_from_scores(scores, obs, p)
    assert result["action_id"] == 0 and result["rejected_action"] == "musketeer [7, 23]"
    assert not result["placement_safety"]["allowed"]


def test_controller_checks_new_threat_immediately_before_dispatch():
    c = ready()
    c.profile.positioning_strategy = "threat_aware"
    c.observation.update(board_ready=True, hand=["knight", "musketeer", "fireball", "archers"], entities=[])
    tile = (7, 22)
    action = 2 + sorted(c.profile.deck).index("musketeer") * 576 + tile[1] * 18 + tile[0]
    c.model.decision = {"action_id": action, "card": "musketeer", "tile": list(tile), "action": "musketeer [7, 22]"}
    c.model.before = lambda: c.observation.update(entities=[fresh("mini-pekka", 7, 21)])
    c.arm(PERMISSION, experimental=True)
    c.frame.captured = time.monotonic()
    result = c.step()
    assert result["state"] == "blocked" and not result["execution_permitted"]
    assert not result["dispatch_placement_safety"]["allowed"]
    assert not c.adapter.commands and c.pending is None


def test_dispatch_guard_still_allows_a_safe_ranged_deployment():
    c = ready()
    c.profile.positioning_strategy = "threat_aware"
    c.observation.update(board_ready=True, hand=["knight", "musketeer", "fireball", "archers"], entities=[])
    tile = (4, 28)
    action = 2 + sorted(c.profile.deck).index("musketeer") * 576 + tile[1] * 18 + tile[0]
    c.model.decision = {"action_id": action, "card": "musketeer", "tile": list(tile), "action": "musketeer [4, 28]"}
    c.arm(PERMISSION, experimental=True)
    c.frame.captured = time.monotonic()
    result = c.step()
    assert result["state"] == "dispatched_unconfirmed"
    assert result["dispatch_placement_safety"]["allowed"] and len(c.adapter.commands) == 1


def test_empty_readable_board_can_still_deploy_ranged_unit():
    p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"])
    result = ranged_placement_check("musketeer", (4, 28), obs, p)
    assert result["allowed"] and result["threats_checked"] == 0


def test_randomized_selected_tiles_respect_independent_fresh_enemy_distance_bound():
    rng = np.random.default_rng(71)
    accepted = 0
    for _ in range(80):
        x, y = float(rng.uniform(2, 15)), float(rng.uniform(12, 22))
        threat = fresh("goblins", x, y)
        p, obs = setup(["arrows", "musketeer", "fireball", "battle-ram"], enemies=[threat])
        offset = 2 + sorted(p.deck).index("musketeer") * 576
        legal = np.flatnonzero(visible_mask(obs, p)[offset:offset + 576])
        result = choose_tile("musketeer", (x, y + 3), legal, obs, np.zeros(576), threat=threat, profile=p)
        if result is None:
            continue
        tile, report = result
        distance = np.hypot(tile % 18 - x, tile // 18 - y)
        # Independent scalar check of the declared default unknown-motion envelope.
        assert distance >= 4.25 + .25 + .6 + .35 + 3.2 * (1 + .12 + .25) - 1e-6
        assert report["safety"]["allowed"] and tile in legal
        accepted += 1
    assert accepted > 0
