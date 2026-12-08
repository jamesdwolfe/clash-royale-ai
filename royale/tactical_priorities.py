"""Explainable counter/urgency adjustments, not patch-certified combat predictions."""
from __future__ import annotations

import math
from royale.cards import CARDS, base_card

ALIASES = {"archer": "archers", "goblin": "goblins", "spear-goblin": "spear-goblins",
           "skeleton": "skeletons", "minion": "minions", "bat": "bats", "barbarian": "barbarians"}
FRAGILE_GROUPS = {"skeletons", "skeleton-army", "goblins", "goblin-gang", "spear-goblins",
                  "bats", "minions", "minion-horde"}
SPLASH = {"valkyrie", "bomber", "bowler", "dark-prince", "mega-knight", "wizard",
          "ice-wizard", "witch", "baby-dragon", "electro-dragon", "executioner",
          "firecracker", "sparky", "bomb-tower", "electro-giant"}
HEAVY_SINGLE = {"mini-pekka", "pekka", "prince", "mighty-miner", "inferno-tower", "inferno-dragon"}
PULL_TARGETS = {"giant", "golem", "hog-rider", "royal-hogs", "battle-ram", "ram-rider", "goblin-giant"}
TOWER_TARGETS = PULL_TARGETS | {"royal-giant", "balloon", "lava-hound", "elixir-golem"}


def identity(entity):
    name = base_card(entity.get("card") or entity.get("unit") or "")
    return ALIASES.get(name, name)


def number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def near_dead(entity):
    hp = number(entity.get("health_fraction"))
    return hp is not None and 0 <= hp <= .2


def matchup(card, threat, enemies):
    """Adjust suitability, including supporting enemies rather than only the primary target."""
    name, target = base_card(card), identity(threat)
    spec, target_spec = CARDS[card], CARDS.get(target)
    xy = threat["tile"]
    nearby = [e for e in enemies if math.dist(e["tile"], xy) <= 4.5]
    bonus, tags = 0., []
    if name in FRAGILE_GROUPS:
        hazards = [e for e in nearby if identity(e) in SPLASH
                   and (not spec.air or CARDS.get(identity(e)) and CARDS[identity(e)].hits_air)
                   and not near_dead(e)]
        if hazards:
            bonus -= 4.
            tags.append("avoid fragile group into compatible splash")
    if spec.air and target_spec and not target_spec.hits_air:
        antiair = [e for e in nearby if CARDS.get(identity(e)) and CARDS[identity(e)].hits_air]
        if not antiair:
            bonus += 1.25
            tags.append("air counter without observed anti-air support")
    group = [e for e in nearby if identity(e) in FRAGILE_GROUPS
             and (not CARDS[identity(e)].air or spec.hits_air)]
    if name in HEAVY_SINGLE and len(group) >= 3:
        bonus -= 2.
        tags.append("single-target defender outnumbered")
    if name in SPLASH and len(group) >= 3:
        bonus += 1.5
        tags.append("splash against observed group")
    if spec.kind == "building" and target in PULL_TARGETS and name not in (
            "elixir-collector", "goblin-hut", "barbarian-hut", "tombstone"):
        bonus += 1.25
        tags.append("defensive building against tower-targeting push")
    return bonus, tags


def tower_danger(threat, observation):
    """Bounded priority from observed tower HP/proximity; unknown HP is never invented."""
    x, y = threat["tile"]
    towers = observation.get("towers") or {}
    lane = "own_left" if x < 8.5 else "own_right"
    position = (3., 25.) if x < 8.5 else (14., 25.)
    tower = towers.get(lane) or {}
    hp = number(tower.get("hp")) if tower.get("valid") else None
    if hp == 0:
        lane, position = "own_king", (8.5, 29.)
        tower = towers.get(lane) or {}
        hp = number(tower.get("hp")) if tower.get("valid") else None
    if hp is None or hp <= 0:
        return 0., {"tower": lane, "health_basis": "unknown", "tower_priority": 0.}
    maximum = number(tower.get("max_hp"))
    if maximum is not None and maximum > 0 and hp <= maximum:
        weakness, basis = 1 - hp / maximum, "observed_fraction"
    else:
        weakness, basis = (1. if hp <= 300 else .5 if hp <= 800 else 0.), "absolute_hp_band"
    separation = math.dist((x, y), position)
    approach = max(0., 1 - separation / 12)
    velocity = threat.get("velocity")
    if (number(threat.get("motion_samples")) or 0) >= 2 and isinstance(velocity, (list, tuple)):
        if len(velocity) == 2 and all(number(v) is not None for v in velocity):
            closing = sum((p - v) * speed for p, v, speed in zip(position, (x, y), velocity))
            if closing < -.3 * max(1., separation):
                approach *= .25
    bonus = min(4., approach * (1 + 2.5 * weakness)
                + (.5 * approach if identity(threat) in TOWER_TARGETS else 0))
    return bonus, {"tower": lane, "tower_hp": hp, "health_basis": basis,
                   "tower_distance": separation, "tower_priority": bonus}
