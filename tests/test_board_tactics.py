from types import SimpleNamespace

import numpy as np
import pytest

from royale.board_tactics import SUPPORTED_DECK, select
from royale.live_policy import decode, visible_mask


def setup(hand, elixir=10, entities=None):
    deck = sorted(SUPPORTED_DECK)
    p = SimpleNamespace(deck=deck, costs=dict(zip(deck, [3, 3, 4, 5, 3, 4, 3, 4])),
                        spells=["arrows", "fireball"], card_rules={},
                        ability_card=None, ability_region=None)
    obs = {"valid": True, "battle": True, "confidence": 1., "board_ready": True,
           "hand": hand, "elixir": elixir, "entities": entities or [],
           "clock": {"valid": True, "elapsed": 20}, "events": []}
    return p, obs


def entity(unit, x, y, team="enemy"):
    return {"unit": unit, "card": unit, "team": team, "tile": [x, y], "confidence": .8, "visible": True}


def decide(p, obs):
    mask = visible_mask(obs, p)
    action, reason, _ = select(obs, p, mask, np.zeros(len(mask)))
    assert mask[action]
    return decode(action, p.deck)[0], reason


def test_empty_board_builds_push_instead_of_throwing_spells():
    p, obs = setup(["giant", "arrows", "fireball", "knight"])
    assert decide(p, obs)[0] == "giant"
    obs["board_ready"] = False
    assert decide(p, obs)[0] is None


def test_visible_giant_prioritizes_tank_counter():
    p, obs = setup(["mini-pekka", "knight", "musketeer", "fireball"],
                   entities=[entity("giant", 4, 21)])
    assert decide(p, obs)[0] == "mini-pekka"


def test_air_threat_does_not_choose_ground_only_defender():
    p, obs = setup(["mini-pekka", "knight", "arrows", "fireball"],
                   entities=[entity("balloon", 4, 21)])
    assert decide(p, obs)[0] is None


def test_visible_swarm_uses_arrows():
    p, obs = setup(["mini-pekka", "knight", "arrows", "fireball"],
                   entities=[entity("spear-goblin", x, 22) for x in (3, 3.8, 4.5)])
    assert decide(p, obs)[0] == "arrows"


def test_archer_pair_is_worth_arrows_before_sending_minions_into_it():
    p, obs = setup(["musketeer", "minions", "arrows", "fireball"], elixir=4,
                   entities=[entity("giant", 14.4, 16.8),
                             entity("archer", 13.8, 13), entity("archer", 14.9, 12.9)])
    assert decide(p, obs)[0] == "arrows"


def test_two_low_value_spear_goblins_do_not_trigger_new_arrows_rule():
    p, obs = setup(["giant", "arrows", "fireball", "mini-pekka"], elixir=3,
                   entities=[entity("spear-goblin", 13, 12), entity("spear-goblin", 14, 12)])
    assert decide(p, obs)[0] is None


def test_fireball_does_not_waste_defensive_reserve_on_three_spear_goblins():
    p, obs = setup(["mini-pekka", "musketeer", "giant", "fireball"], elixir=5,
                   entities=[entity("spear-goblin", x, 12) for x in (13, 14, 15)])
    assert decide(p, obs)[0] is None


def test_fireball_can_hit_two_valuable_support_troops():
    p, obs = setup(["mini-pekka", "musketeer", "giant", "fireball"], elixir=5,
                   entities=[entity("musketeer", 13, 12), entity("wizard", 14, 12)])
    assert decide(p, obs)[0] == "fireball"


def test_supports_observed_own_tank():
    p, obs = setup(["musketeer", "giant", "arrows", "fireball"],
                   entities=[entity("giant", 3, 19, "own")])
    assert decide(p, obs)[0] == "musketeer"


def test_unaffordable_cards_and_recent_confirmed_action_wait():
    p, obs = setup(["giant", "knight", "arrows", "fireball"], elixir=0)
    assert decide(p, obs)[0] is None
    obs["elixir"] = 10
    obs["events"] = [{"side": "own", "time": 19.9}]
    assert decide(p, obs)[0] is None


def test_changed_deck_uses_only_configured_cards():
    p, obs = setup(["goblins", "knight", "arrows", "fireball"],
                   entities=[entity("giant", 4, 21)])
    p.deck = sorted(["goblins", *[c for c in p.deck if c != "mini-pekka"]])
    p.costs["goblins"] = 2
    p.costs.pop("mini-pekka")
    assert decide(p, obs)[0] == "goblins"


def aimed_action(p, obs, mask=None):
    mask = visible_mask(obs, p) if mask is None else mask
    action, _, _ = select(obs, p, mask, np.zeros(len(mask)))
    assert mask[action]
    return decode(action, p.deck)


def moving_cluster(card, velocity=(0., 2.)):
    units = ("archer", "archer") if card == "arrows" else ("musketeer", "wizard")
    troops = [{**entity(unit, x, 10), "velocity": list(velocity)}
              for unit, x in zip(units, (12, 14))]
    return setup([card, "giant", "knight", "mini-pekka"], elixir=4, entities=troops)


@pytest.mark.parametrize("card,y", [("arrows", 11), ("fireball", 12)])
def test_spells_lead_moving_targets_without_profile_overrides(card, y):
    p, obs = moving_cluster(card)
    assert aimed_action(p, obs) == (card, (13, y))


@pytest.mark.parametrize("delay,y", [(0., 10), (1.5, 13)])
def test_reviewed_spell_delay_overrides_default_including_zero(delay, y):
    p, obs = moving_cluster("fireball")
    p.spell_delays = {"fireball": delay}
    assert aimed_action(p, obs) == ("fireball", (13, y))


def test_spell_aim_includes_frame_age_and_input_delay():
    p, obs = moving_cluster("fireball")
    obs.update(observation_age_seconds=.3, input_delay_seconds=.2)
    assert aimed_action(p, obs) == ("fireball", (13, 13))


def test_fireball_aims_between_targets_not_at_one_edge_of_cluster():
    p, obs = moving_cluster("fireball", (0., 0.))
    obs["entities"][0]["tile"] = [4., 10.]
    obs["entities"][1]["tile"] = [8., 10.]
    assert aimed_action(p, obs) == ("fireball", (6, 10))


def test_fireball_rejects_cluster_that_separates_before_impact():
    p, obs = moving_cluster("fireball")
    obs["entities"][0]["velocity"] = [-3., 0.]
    obs["entities"][1]["velocity"] = [3., 0.]
    assert aimed_action(p, obs) == (None, None)


def test_arrows_prefers_denser_pack_over_smaller_swarm():
    p, obs = setup(["arrows", "giant", "knight", "mini-pekka"], elixir=3, entities=[
        *[entity("spear-goblin", x, 10) for x in (3., 4., 5.)],
        *[entity("spear-goblin", x, 12) for x in (10., 11., 12., 13.)],
    ])
    assert aimed_action(p, obs) == ("arrows", (11, 12))


def test_fireball_prefers_covering_more_units_when_both_clusters_are_worthy():
    p, obs = setup(["fireball", "giant", "knight", "mini-pekka"], elixir=4, entities=[
        entity("musketeer", 4., 10.), entity("wizard", 6., 10.),
        entity("musketeer", 11., 10.), entity("archer", 13., 10.), entity("archer", 12., 12.),
    ])
    card, target = aimed_action(p, obs)
    assert card == "fireball"
    assert target[0] == 12 and target[1] in (10, 11)


def test_spell_coverage_is_checked_on_actual_legal_tile():
    p, obs = moving_cluster("fireball", (0., 0.))
    obs["entities"][0]["tile"] = [8.49, 10.]
    obs["entities"][1]["tile"] = [10.99, 10.]
    mask = np.zeros_like(visible_mask(obs, p))
    mask[0] = True
    mask[2 + p.deck.index("fireball") * 576 + 10 * 18 + 8] = True
    assert aimed_action(p, obs, mask) == (None, None)


def test_fireball_does_not_count_uncertain_targets_outside_blast():
    p, obs = moving_cluster("fireball", (0., 0.))
    for troop in obs["entities"]:
        troop["position_uncertainty_tiles"] = 3.
    assert aimed_action(p, obs) == (None, None)


@pytest.mark.parametrize("velocity", [None, [1.], [float("nan"), 0.], [0., float("inf")]])
def test_unusable_motion_does_not_generate_a_spell_target(velocity):
    p, obs = moving_cluster("fireball")
    obs["entities"][0]["velocity"] = velocity
    assert aimed_action(p, obs) == (None, None)


@pytest.mark.parametrize("card", ["arrows", "fireball"])
def test_live_spell_flight_leads_fast_targets_farther_than_sandbox(card):
    p, obs = moving_cluster(card, (0., 2.5))
    obs.update(live_spell_timing=True, observation_age_seconds=.24, input_delay_seconds=.18)
    chosen, target = aimed_action(p, obs)
    assert chosen == card
    # The old aim was at y=12/14; the recorded volleys took over two seconds.
    assert target[1] >= 15


def test_live_targets_wait_when_combat_stops_and_walking_has_not_started():
    p, obs = moving_cluster("arrows", (0., .2))
    obs.update(live_spell_timing=True, observation_age_seconds=.24, input_delay_seconds=.18)
    for troop in obs["entities"]:
        troop.update(seen=100., motion_samples=3)
    assert aimed_action(p, obs) == (None, None)
    for troop in obs["entities"]:
        troop["tile"][1] += .6
        troop["velocity"] = [0., 2.5]
    card, target = aimed_action(p, obs)
    assert card == "arrows" and target[1] >= 15


def test_stationary_targets_still_take_spells_when_engaged():
    p, obs = moving_cluster("fireball", (0., 0.))
    for troop in obs["entities"]:
        troop.update(seen=100., motion_samples=3)
    obs["entities"].append(entity("knight", 13., 11., "own"))
    assert aimed_action(p, obs) == ("fireball", (13, 10))


def test_fresh_tracks_wait_for_measured_motion_before_casting():
    p, obs = moving_cluster("fireball")
    for troop in obs["entities"]:
        troop.update(seen=100., motion_samples=1)
    assert aimed_action(p, obs) == (None, None)


def test_recorded_arrow_miss_is_led_into_the_later_swarm_position():
    # Rounded public tracks from saved frames 1507 and 1515 of the reported miss.
    # The original cast at [3, 10] landed behind the troops at the bridge.
    positions = [(1.9, 10.8), (3.4, 11.), (2.7, 11.8)]
    velocities = [(0., 3.), (.5, 2.4), (-.1, 1.5)]
    troops = [{**entity("spear-goblin", *point), "velocity": list(velocity),
               "seen": 100., "motion_samples": 3, "position_uncertainty_tiles": .6}
              for point, velocity in zip(positions, velocities)]
    p, obs = setup(["arrows", "mini-pekka", "giant", "fireball"], elixir=3, entities=troops)
    obs.update(live_spell_timing=True, observation_age_seconds=.24, input_delay_seconds=.18)
    card, target = aimed_action(p, obs)
    assert card == "arrows" and target[1] >= 15
    impact_positions = [(2.4, 15.7), (2.7, 15.), (3.6, 15.7)]
    assert all(np.linalg.norm(np.array(point) - target) < 3.5 for point in impact_positions)
    assert all(np.linalg.norm(np.array(point) - (3, 10)) > 3.5 for point in impact_positions)
