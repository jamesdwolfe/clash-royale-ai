"""Seeded tactical lessons and opponent sampling, explicitly synthetic supervision."""
from __future__ import annotations

import numpy as np

from royale.simulator import CARDS, Unit, flip

SCENARIOS = ("opening", "ground_defense", "air_defense", "counterpush",
             "air_with_ground_defenders", "split_pressure", "low_health_defense", "spell_finish")


def apply_scenario(env, scenario, side=0):
    if scenario not in SCENARIOS or side not in (0, 1):
        raise ValueError("Unknown tactical curriculum scenario")
    if scenario == "opening":
        return
    setups = {
        "ground_defense": [("giant", 1, 3, 19), ("musketeer", 1, 3, 15)],
        "air_defense": [("minions", 1, 3, 20), ("minions", 1, 4, 20), ("minions", 1, 5, 20)],
        "counterpush": [("giant", 0, 3, 20), ("knight", 0, 4, 21)],
        "air_with_ground_defenders": [("minions", 1, 3, 22), ("knight", 0, 2, 24),
                                     ("knight", 0, 3, 24), ("knight", 0, 4, 24)],
        "split_pressure": [("giant", 1, 3, 20), ("minions", 1, 14, 21)],
        "low_health_defense": [("giant", 1, 3, 22), ("mini-pekka", 0, 4, 23)],
        "spell_finish": [],
    }
    mirrored = bool(env.rng.integers(2))
    shift = float(env.rng.uniform(-.5, .5))
    for card, enemy, x, y in setups[scenario]:
        spec = CARDS[card]
        x, y = (17 - x if mirrored else x), y + shift
        x, y = (x, y) if side == 0 else flip((x, y))
        health = float(env.rng.uniform(.6, 1.))
        if scenario == "low_health_defense" and not enemy:
            health = .1
        env.units.append(Unit(env.next_id, card, side if not enemy else 1 - side,
                              x, y, spec.hp * health, spec.hp, env.elapsed))
        env.next_id += 1
    env.elixir[side] = float(env.rng.integers(5, 11))
    if scenario == "low_health_defense":
        for tower in env.towers:
            if tower.side == side and tower.name != "king":
                tower.hp = 200.
    if scenario == "spell_finish":
        # Exact sandbox damage is synthetic supervision, never a live calibration.
        env.profile.spell_tower_damage = {
            c: CARDS[c].damage * .3 * env.scale for c in ("arrows", "fireball")}
        next(t for t in env.towers if t.side != side and t.name == "left").hp = 60.
        env.hands[side] = ["arrows", "fireball", "knight", "giant"]
        env.queues[side] = [c for c in env.profile.deck if c not in env.hands[side]]


class OpponentPool:
    """Smoothed prioritized fictitious self-play with a uniform exploration floor."""
    def __init__(self, names):
        self.records = {name: {"games": 0, "score_sum": 0.} for name in names}

    def add(self, name):
        self.records.setdefault(name, {"games": 0, "score_sum": 0.})

    def remove(self, name):
        self.records.pop(name, None)

    def record(self, name, outcome):
        if name not in self.records or outcome not in (-1, 0, 1):
            raise ValueError("Invalid league outcome")
        record = self.records[name]
        record["games"] += 1
        record["score_sum"] += (outcome + 1) / 2

    def probabilities(self):
        rates = np.array([(r["score_sum"] + 1) / (r["games"] + 2) for r in self.records.values()])
        hard = (1 - rates)**2 + .01
        return .8 * hard / hard.sum() + .2 / len(hard)

    def sample(self, rng):
        return str(rng.choice(list(self.records), p=self.probabilities()))

    def summary(self):
        return {name: {**record, "sampling_probability": float(p)}
                for (name, record), p in zip(self.records.items(), self.probabilities())}
