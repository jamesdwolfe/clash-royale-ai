import copy
import itertools

import numpy as np
import pytest
import torch

from royale.board_state import Tracker
from royale.competitive_policy import features, make_model, tensor_sequence
from royale.matching import associate
from royale.opponent import OpponentBelief
from royale.planning import plan, public_state
from royale.simulator import CARDS, DECK, Sandbox, Unit


def observation(now, events=(), complete=False, entities=(), frame=1):
    return {"clock": {"valid": True, "elapsed": now}, "events": list(events),
            "opponent_events_complete": complete, "entities": list(entities), "frame_id": frame}


def event(card, when):
    return {"side": "enemy", "card": card, "time": when, "kind": "play", "tile": [3, 10]}


def entity(identity, x=3, y=10, card="knight"):
    return {"track_id": identity, "card": card, "team": "enemy", "visible": True,
            "confidence": .9, "tile": [x, y]}


def test_global_assignment_beats_greedy_and_handles_unmatched():
    costs = np.array([[.2, .3], [.25, np.inf]])
    assert set(associate(costs, 1.)) == {(0, 1), (1, 0)}
    assert associate(np.full((2, 3), np.inf), 1.) == []
    assert associate(np.zeros((0, 3)), 1.) == []
    rng = np.random.default_rng(3)
    for _ in range(10):
        costs = rng.random((3, 3))
        pairs = associate(costs, 10.)
        best = min(sum(costs[i, j] for i, j in enumerate(p)) for p in itertools.permutations(range(3)))
        assert sum(costs[i, j] for i, j in pairs) == pytest.approx(best)


def test_opponent_resource_regeneration_is_applied_in_event_order():
    belief = OpponentBelief({c: s.cost for c, s in CARDS.items()})
    assert belief.observe(observation(0, complete=True))["elixir"] == {"lower": 5., "upper": 5.}
    belief.observe(observation(20, complete=True))
    # At cap, a play at 21 followed by one second of regeneration is not 10 - cost.
    result = belief.observe(observation(22, [event("giant", 21)], complete=True))
    assert result["elixir"]["upper"] == pytest.approx(5 + 1 / 2.8)
    again = belief.observe(observation(22, [event("giant", 21)], complete=True))
    assert again == result and len(belief.events) == 1
    gap = belief.observe(observation(23))
    assert gap["elixir"] == {"lower": 0., "upper": 10.}
    assert not gap["cards"]["giant"]["cycle_known"]


def test_cycle_never_asserts_hand_membership_and_unknown_cost_widens():
    belief = OpponentBelief({"knight": 3, "arrows": 3})
    belief.observe(observation(0, complete=True))
    state = belief.observe(observation(1, [event("knight", 1)], complete=True))
    assert state["cards"]["knight"]["minimum_plays_until_return"] == 4
    assert not state["cards"]["knight"]["could_be_in_hand"]
    state = belief.observe(observation(2, [event("unknown-card", 2)], complete=True))
    assert state["elixir"] == {"lower": 0., "upper": 10.}
    assert not state["events_complete"]
    belief.observe(observation(0))
    assert not belief.events


def test_visual_spawn_requires_distinct_frames_and_groups_swarm():
    belief = OpponentBelief({"archers": 3})
    belief.observe(observation(5, entities=[entity(1)], frame=10))
    assert not belief.events
    new = [entity(2, card="archers"), entity(3, x=4, card="archers")]
    belief.observe(observation(6, entities=new, frame=11))
    belief.observe(observation(6, entities=new, frame=11))
    assert not belief.events
    prior = belief.snapshot()["elixir_estimate"]["mean"]
    state = belief.observe(observation(6.3, entities=new, frame=12))
    assert len(belief.events) == 1 and belief.events[0]["estimated"]
    assert state["elixir"] == {"lower": 0., "upper": 10.}
    assert state["elixir_estimate"]["mean"] < prior
    assert state["elixir_estimate"]["standard_deviation"] > 0
    assert not state["cards"]["archers"]["cycle_known"]


def test_tracker_preserves_occlusion_without_asserting_lost_units_alive():
    tracker = Tracker()
    first = tracker.update([entity(100)], 1)[0]["track_id"]
    assert tracker.update([], 1.2) == []
    assert tracker.update([entity(100, x=3.2)], 1.4)[0]["track_id"] == first
    assert tracker.update([entity(100)], 3)[0]["track_id"] != first
    with pytest.raises(ValueError):
        tracker.update([], 2)


def test_tracker_does_not_dampen_first_measured_movement_toward_zero():
    tracker = Tracker()
    tracker.update([entity(1, y=10.)], 1.)
    tracked = tracker.update([entity(1, y=10.625)], 1.25)[0]
    assert tracked["velocity"] == pytest.approx([0., 2.5])
    assert tracked["motion_samples"] == 2


def test_tracker_fits_recent_motion_and_settles_after_stopping():
    tracker = Tracker()
    for now, y in ((1., 10.), (1.25, 10.8), (1.5, 11.)):
        tracked = tracker.update([entity(1, y=y)], now)[0]
    assert tracked["velocity"][1] == pytest.approx(2.)
    for now in (1.75, 2., 2.25):
        tracked = tracker.update([entity(1, y=11.)], now)[0]
    assert tracked["velocity"] == pytest.approx([0., 0.])


def test_crowded_perception_keeps_detections_and_encoder_prioritizes_threats():
    tracker, env = Tracker(), Sandbox()
    units = [entity(i, x=i % 18, y=2) for i in range(40)] + [entity(50, y=24)]
    obs = env.observe()
    obs["entities"] = tracker.update(units, 0)
    assert len(obs["entities"]) == 41
    row = features(obs, env.profile)
    assert row["entities"][0, 1] == pytest.approx(24 / 31)
    assert row["context"][63] == 1


def test_board_network_consumes_absolute_tower_hp_and_opponent_estimates():
    torch.manual_seed(7)
    env, model = Sandbox(), make_model(64).eval()
    obs = env.observe()
    obs["towers"]["enemy_left"]["max_hp"] = None
    before = features(obs, env.profile)
    obs["towers"]["enemy_left"]["hp"] -= 500
    obs["opponent_belief"] = {"source": "public_evidence_estimate", "elixir": {"lower": 2, "upper": 4}}
    after = features(obs, env.profile)
    with torch.no_grad():
        a, _, _ = model(tensor_sequence([before]))
        b, _, _ = model(tensor_sequence([after]))
    assert not torch.allclose(a, b)
    obs["enemy_hand"], obs["enemy_elixir"] = ["giant"], 9
    private = features(obs, env.profile)
    assert all(np.array_equal(after[k], private[k]) for k in after)
    obs["board_ready"] = False
    assert np.flatnonzero(features(obs, env.profile)["legal"]).tolist() == [0]


def test_planner_uses_public_state_and_falls_back_for_unknown_health():
    env = Sandbox(4)
    obs = env.observe()
    a = public_state(obs, env.profile, seed=42)
    env.hands[1] = list(reversed(env.hands[1]))
    env.elixir[1] = 0
    b = public_state(env.observe(), env.profile, seed=42)
    assert a.observe() == b.observe()
    action, info = plan(obs, env.profile, env.legal_mask(), np.zeros(4610), budget_ms=1000)
    assert env.legal_mask()[action] and info["evaluated"] > 0
    obs["towers"]["enemy_left"]["max_hp"] = None
    action, info = plan(obs, env.profile, env.legal_mask(), np.zeros(4610))
    assert env.legal_mask()[action] and "fallback" in info


def test_projectiles_are_not_instant_and_collision_separates_units():
    env = Sandbox()
    env.units = [Unit(1, "musketeer", 0, 8, 20, 500, 500, 0),
                 Unit(2, "knight", 1, 8, 15, 900, 900, 0)]
    env.advance(.25)
    assert env.projectiles and env.units[1].hp == 900
    env.advance(.5)
    assert env.units[1].hp < 900
    env = Sandbox()
    env.units = [Unit(1, "knight", 0, 8, 22, 900, 900, 0),
                 Unit(2, "knight", 0, 8, 22, 900, 900, 0)]
    env.advance(.25)
    assert abs(env.units[0].x - env.units[1].x) >= .69


def test_building_pulls_giant_and_decays_and_overtime_breaks_tie():
    env = Sandbox(duration=10, overtime=2)
    env.units = [Unit(1, "giant", 0, 5, 18, 2400, 2400, 0),
                 Unit(2, "cannon", 1, 8, 15, 700, 700, 0)]
    env.advance(.25)
    assert env.units[0].target == ("unit", 2)
    assert env.units[1].hp < 700
    env.units = []
    env.advance(10)
    assert not env.done and env.observe()["clock"]["phase"] == "overtime"
    next(t for t in env.towers if t.side == 1 and t.name == "left").hp -= 100
    env.advance(2)
    assert env.done and env.outcome() == 1
    with pytest.raises(ValueError):
        env.play(0)
