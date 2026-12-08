import copy

import numpy as np
import pytest

from royale.simulator import CARDS, DECK, RULES_HASH, Sandbox, Unit, flip, scripted_action


def action(card, x=8, y=20):
    return 2 + DECK.index(card) * 576 + y * 18 + x


def hand(env, card, side=0):
    cards = [card, *[c for c in DECK if c != card]]
    env.hands[side], env.queues[side] = cards[:4], cards[4:]
    env.elixir[side] = 10.


def test_seeded_reset_clone_and_public_observation():
    a, b = Sandbox(42), Sandbox(42)
    assert a.observe() == b.observe() and len(RULES_HASH) == 64
    assert "enemy_elixir" not in a.observe() and "enemy_hand" not in a.observe()
    before = copy.deepcopy(a.observe())
    clone = a.clone()
    clone.advance(2)
    assert a.observe() == before and clone.elapsed == 2
    a.reset(43)
    assert a.elapsed == 0 and a.units == [] and len(a.hands[0]) == 4


def test_card_cycle_cost_legality_and_no_rejected_mutation():
    env = Sandbox()
    hand(env, "giant")
    next_card = env.queues[0][0]
    env.play(action("giant"))
    assert env.elixir[0] == 5 and env.hands[0][0] == next_card
    assert env.queues[0][-1] == "giant" and len(env.units) == 1
    before = env.observe()
    with pytest.raises(ValueError):
        env.play(action("giant"))
    assert before == env.observe()
    hand(env, "knight")
    assert not env.legal_mask()[action("knight", 3, 25)]
    assert not env.legal_mask()[action("knight", 5, 5)]
    env.elixir[0] = 2
    assert not env.legal_mask()[action("knight")]


def test_opponent_actions_rotate_to_world_coordinates():
    env = Sandbox()
    hand(env, "knight", 1)
    env.play(action("knight", 3, 20), 1)
    assert (env.units[0].x, env.units[0].y) == flip((3, 20))
    obs = env.observe(1)
    assert obs["entities"][0]["tile"] == [3, 20]
    assert obs["entities"][0]["team"] == "own"
    assert obs["events"][0]["tile"] == [3, 20]


def test_deploy_delay_and_ground_unit_bridge_path():
    env = Sandbox()
    hand(env, "knight")
    env.play(action("knight", 8, 18))
    unit = env.units[0]
    env.advance(.5)
    assert (unit.x, unit.y) == (8, 18)
    env.advance(3)
    assert unit.x < 8 and unit.y < 18
    assert unit.y > 15.5 or abs(unit.x - 3) < 1


def test_delayed_spell_hits_air_and_has_reduced_tower_damage():
    env = Sandbox()
    hand(env, "fireball")
    tower = next(t for t in env.towers if t.side == 1 and t.name == "right")
    env.units = [Unit(1, "minions", 1, tower.x, tower.y, 190, 190, 99)]
    env.play(action("fireball", int(tower.x), int(tower.y)))
    env.advance(.5)
    assert tower.hp == 1400 and len(env.units) == 1
    env.advance(.5)
    assert not env.units and tower.hp == 1400 - CARDS["fireball"].damage * .3


def test_outcomes_are_terminal_and_king_destruction_ends_match():
    env = Sandbox(duration=10)
    with pytest.raises(ValueError):
        env.outcome()
    env.advance(10)
    assert env.done and env.outcome() == 0
    env.reset()
    next(t for t in env.towers if t.side == 1 and t.name == "king").hp = 0
    env.advance(.25)
    assert env.done and env.outcome() == 1 and env.outcome(1) == -1
    elapsed = env.elapsed
    env.advance(1)
    assert env.elapsed == elapsed


def test_scripted_policy_only_uses_legal_actions_and_is_repeatable():
    states = []
    for _ in range(2):
        env = Sandbox(7, duration=30)
        while not env.done:
            choices = [scripted_action(env, side, "pressure") for side in (0, 1)]
            for side, choice in enumerate(choices):
                assert env.legal_mask(side)[choice]
                env.play(choice, side)
            env.advance(2)
        states.append(env.observe())
    assert states[0] == states[1]
    with pytest.raises(ValueError, match="unsupported"):
        Sandbox(deck=["hog-rider", *DECK[1:]])


def test_advance_requires_bounded_fixed_time_steps():
    env = Sandbox()
    for dt in (0, -1, .3, 11, float("nan")):
        with pytest.raises(ValueError):
            env.advance(dt)
    assert env.elapsed == 0


@pytest.mark.parametrize("card,expected_y", [("arrows", 11), ("fireball", 12)])
@pytest.mark.parametrize("side", [0, 1])
def test_scripted_teacher_leads_spells_in_observer_coordinates(card, expected_y, side):
    from royale.live_policy import decode

    env = Sandbox()
    hand(env, card, side)
    env.hands[side] = [card, "giant", "knight", "mini-pekka"]
    env.queues[side] = [c for c in DECK if c not in env.hands[side]]
    env.elixir[side] = CARDS[card].cost
    for identity, x in enumerate((12., 13., 14.), 1):
        px, py = (x, 10.) if side == 0 else flip((x, 10.))
        env.units.append(Unit(identity, "archers", 1 - side, px, py, 220, 220, 0,
                              vy=2. if side == 0 else -2.))
    chosen = scripted_action(env, side)
    assert env.legal_mask(side)[chosen]
    assert decode(chosen, list(DECK)) == (card, (13, expected_y))


@pytest.mark.parametrize("card,unit", [("arrows", "archers"), ("fireball", "musketeer")])
@pytest.mark.parametrize("side", [0, 1])
def test_tactical_spells_hit_moving_targets_at_impact(card, unit, side):
    from royale.board_tactics import select
    from royale.live_policy import decode

    env = Sandbox()
    hand(env, card, side)
    env.elixir[side] = CARDS[card].cost
    spec = CARDS[unit]
    for identity, x in enumerate((10., 14.), 1):
        px, py = (x, 10.) if side == 0 else flip((x, 10.))
        env.units.append(Unit(identity, unit, 1 - side, px, py, spec.hp, spec.hp, 0))
    env.advance(1.)
    selected, _, _ = select(env.observe(side), env.profile, env.legal_mask(side), np.zeros(4610))
    assert decode(selected, list(DECK))[0] == card
    env.play(selected, side)
    env.advance(CARDS[card].delay)
    assert not env.units
