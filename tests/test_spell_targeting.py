from types import SimpleNamespace

import numpy as np
import pytest

from royale.latency import Latency
from royale.simulator import Sandbox
from royale.spell_targeting import impact_delay, spell_targets, with_live_timing


@pytest.mark.parametrize("card", ["arrows", "fireball"])
def test_live_flight_is_distance_dependent_and_includes_both_latency_stages(card):
    profile = SimpleNamespace(spell_delays={})
    observation = {"live_spell_timing": True, "observation_age_seconds": .24, "input_delay_seconds": .18}
    tiles = np.array([[3., 6.], [3., 25.]])
    total = impact_delay(observation, profile, card, tiles)
    baseline = impact_delay({"live_spell_timing": True}, profile, card, tiles)
    assert total[0] > total[1] > 1.42
    assert total - baseline == pytest.approx([.42, .42])
    assert impact_delay(observation, profile, card, tiles[0]) == pytest.approx(total[0])


@pytest.mark.parametrize("delay", [0., 1.75])
def test_live_reviewed_total_delay_replaces_flight_model(delay):
    profile = SimpleNamespace(spell_delays={"fireball": delay})
    obs = {"live_spell_timing": True, "observation_age_seconds": .2, "input_delay_seconds": .3}
    for target in ([3., 6.], [3., 25.]):
        assert impact_delay(obs, profile, "fireball", target) == pytest.approx(delay + .5)


def test_live_timing_does_not_change_sandbox_rules_or_add_transport_to_simulation():
    env = Sandbox()
    obs = env.observe()
    assert with_live_timing(obs) is obs
    assert impact_delay(obs, env.profile, "arrows", [3., 6.]) == .5
    assert impact_delay(obs, env.profile, "fireball", [3., 6.]) == 1.


def test_coverage_uses_each_legal_tiles_own_arrival_time():
    enemies = [{"team": "enemy", "visible": True, "confidence": 1.,
                "tile": [x, 10.], "velocity": [0., 2.]} for x in (7., 9.)]
    legal = np.array([10 * 18 + 8, 14 * 18 + 8])
    targets = spell_targets(enemies, legal, delay=np.array([2., 2.]), radius=2.5)
    assert [target for target, _ in targets] == [(8, 14)]
    # A slower second candidate cannot borrow the first tile's shorter horizon.
    assert spell_targets(enemies, legal, delay=np.array([2., 4.]), radius=2.5) == []


def test_spell_targets_return_densest_landing_first():
    enemies = [{"team": "enemy", "visible": True, "confidence": 1.,
                "tile": tile, "velocity": [0., 0.]}
               for tile in ([4., 10.], [6., 10.], [5., 12.], [13., 10.], [13., 12.])]
    legal = np.array([10 * 18 + 5, 11 * 18 + 13])
    targets = spell_targets(enemies, legal, delay=0., radius=2.5)
    assert [len(cluster) for _, cluster in targets] == [3, 2]
    assert targets[0][0] == (5, 10)


def test_input_delay_estimate_uses_recent_successes_and_keeps_fallback():
    latency = Latency()
    assert latency.recent_median("card_input_ms", 120.) == 120.
    for value in [1000.] * 25 + [180.] * 20:
        latency.add("card_input_ms", value)
    assert latency.recent_median("card_input_ms", 120.) == 180.
