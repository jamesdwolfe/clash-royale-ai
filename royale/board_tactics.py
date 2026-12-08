"""Visible-board tactical assistance, explicitly distinct from learned replay weights."""
from __future__ import annotations

import math
import numpy as np

from royale.cards import AIR as CARD_AIR, CARDS, base_card, deck_identity, play_details, validate_deck
from royale.spell_targeting import SPELL_RADII, impact_delay, spell_targets

SUPPORTED_DECK = {"archers", "arrows", "fireball", "giant", "knight", "mini-pekka", "minions", "musketeer"}
AIR = {"balloon", "bat", "baby-dragon", "electro-dragon", "flying-machine", "inferno-dragon",
       "lava-hound", "lava-pup", "mega-minion", "minion", "phoenix-large", "phoenix-small",
       "skeleton-dragon", "skeleton-barrel"} | CARD_AIR
SWARM = {"archer", "bat", "goblin", "spear-goblin", "skeleton", "minion"}
TANKS = {"giant", "golem", "goblin-giant", "electro-giant", "royal-giant", "hog-rider",
         "balloon", "pekka", "mega-knight", "giant-skeleton"}
RANGED = {"archers", "musketeer"}
# Approximate removable value, not the full cost of a troop that survives Fireball.
FIREBALL_VALUE = {"skeleton": .33, "bat": .4, "spear-goblin": 2 / 3,
                 "goblin": 2 / 3, "minion": 1., "archer": 1.5,
                 "musketeer": 4., "wizard": 4., "witch": 3.,
                 "bomber": 2., "dart-goblin": 3., "firecracker": 3.}


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def defensive_coverage(defenders, threats, *, allocated=True):
    """Target-compatible coverage; fractional single-threat allocation is experimental."""
    aliases = {"archer": "archers", "minion": "minions", "bat": "bats",
               "goblin": "goblins", "spear-goblin": "spear-goblins", "skeleton": "skeletons"}
    nondefenders = {"giant", "golem", "ice-golem", "elixir-golem", "goblin-giant",
                   "electro-giant", "royal-giant", "hog-rider", "royal-hogs", "balloon",
                   "lava-hound", "battle-ram", "ram-rider", "wall-breakers", "skeleton-barrel",
                   "minion-giant", "elixir-collector", "tombstone", "goblin-hut", "barbarian-hut"}
    coverage = np.zeros(len(threats))
    for defender in defenders:
        identity = base_card(defender.get("unit") or defender.get("card") or "")
        identity = aliases.get(identity, identity)
        spec = CARDS.get(identity)
        if spec is None or spec.kind == "spell" or identity in nondefenders:
            continue
        possible = []
        for i, threat in enumerate(threats):
            unit = base_card(threat.get("unit") or threat.get("card") or "")
            if unit in AIR and not spec.hits_air:
                continue
            separation = distance(defender["tile"], threat["tile"])
            if separation < 5:
                possible.append((separation, i))
        if not possible:
            continue
        hp = defender.get("health_fraction")
        if not allocated:
            # Preserve the established spending threshold except for incompatible
            # targets or visibly near-dead defenders. Missing HP is not assumed low.
            if hp is None or math.isfinite(hp) and hp >= .25:
                for _, index in possible:
                    coverage[index] += 1
            continue
        strength = .5 if hp is None else float(np.clip(hp, 0, 1)) if math.isfinite(hp) else 0.
        # Low-health troops and uncertain observations cannot certify a full defense.
        coverage[min(possible)[1]] += strength * min(1., defender.get("confidence", 0))
    return coverage


def select(observation, profile, mask, neural_scores):
    validate_deck(profile.deck)
    if not observation.get("board_ready"):
        return 0, "Waiting for readable board", []
    clock = observation.get("clock") or {}
    elapsed = clock.get("elapsed")
    events = [e for e in observation.get("events", []) if e.get("side") == "own" and e.get("time") is not None]
    if elapsed is not None and events and elapsed - events[-1]["time"] < .25:
        return 0, "Observe confirmed deployment", []
    own, enemy = [], []
    for entity in observation.get("entities", []):
        tile = entity.get("tile")
        if (not entity.get("visible") or entity.get("confidence", 0) < .5
                or not isinstance(tile, (tuple, list)) or len(tile) != 2
                or not all(math.isfinite(v) for v in tile)):
            continue
        if entity.get("team") == "own":
            own.append(entity)
        elif entity.get("team") == "enemy":
            enemy.append(entity)
    elixir = observation.get("elixir") or 0
    deck = sorted(profile.deck)
    candidates = {}
    ranged_fields, blocked_ranged = {}, set()
    towers = observation.get("towers") or {}
    own_hp = [towers.get("own_" + lane, {}) for lane in ("left", "right")]
    enemy_hp = [towers.get("enemy_" + lane, {}) for lane in ("left", "right")]
    leading = (all(t.get("valid") for t in own_hp + enemy_hp)
               and sum(t["hp"] for t in own_hp) > sum(t["hp"] for t in enemy_hp))
    protect_lead = leading and clock.get("phase") == "overtime" and clock.get("remaining", 600) < 30

    def propose(card, target, utility, reason, *, threat=None, intent=None, anchor=None):
        card = deck_identity(card, deck)
        if card is None:
            return
        slot = deck.index(card)
        legal = np.flatnonzero(mask[2 + slot * 576:2 + (slot + 1) * 576])
        if not len(legal):
            return
        placement = None
        if (getattr(profile, "positioning_strategy", "legacy") == "threat_aware"
                and CARDS[card].kind != "spell"):
            from royale.positioning import RANGED as PROTECTED_RANGED, RangedSafety, choose_tile
            if base_card(card) in PROTECTED_RANGED and card not in ranged_fields:
                ranged_fields[card] = RangedSafety(card, observation, profile)
            chosen = choose_tile(card, target, legal, observation,
                                 neural_scores[2 + slot * 576:2 + (slot + 1) * 576],
                                 threat=threat, intent=intent, anchor=anchor, profile=profile,
                                 safety=ranged_fields.get(card))
            if chosen is None:
                if base_card(card) in PROTECTED_RANGED:
                    blocked_ranged.add(card)
                return
            tile, placement = chosen
        else:
            # Spell aims already passed impact-time coverage checks; never shift them.
            delta = (legal % 18 - target[0])**2 + (legal // 18 - target[1])**2
            tile = int(legal[np.argmin(delta)])
        action = 2 + slot * 576 + tile
        defense = None
        if threat is not None and (getattr(profile, "tactical_strategy", "basic") == "matchups"
                                   or getattr(profile, "tower_priority", False)):
            from royale.tactical_priorities import matchup, tower_danger
            adjustment, tags = (matchup(card, threat, enemy)
                                if getattr(profile, "tactical_strategy", "basic") == "matchups" else (0., []))
            priority, danger = (tower_danger(threat, observation)
                                if getattr(profile, "tower_priority", False) else (0., {}))
            utility += adjustment + priority
            defense = {**danger, "matchup_adjustment": adjustment, "matchup_reasons": tags}
        prior = float(neural_scores[action])
        score = utility + .08 * max(-20., prior) if math.isfinite(prior) else -math.inf
        if score > candidates.get(action, {}).get("score", -math.inf):
            candidates[action] = {"action_id": action, "card": card,
                                  "tile": [tile % 18, tile // 18], "score": score,
                                  "neural_log_score": prior, "reason": reason}
            if placement is not None:
                candidates[action]["positioning"] = placement
            if defense is not None:
                candidates[action]["defense"] = defense

    threats = [e for e in enemy if e["tile"][1] >= 13]
    spatial = getattr(profile, "positioning_strategy", "legacy") == "threat_aware"
    if spatial:
        from royale.positioning import RANGED as RANGED_UNITS
        threats = [e for e in threats if not (
            (info := CARDS.get(base_card(e.get("card") or e.get("unit") or "")))
            and info.kind == "building" and not info.win_condition and e["tile"][1] < 18)]
    # Lethal is considered only with explicit, level-reviewed spell damage.
    for name, position in (("enemy_left", (3, 6)), ("enemy_right", (14, 6)), ("enemy_king", (8, 2))):
        tower = towers.get(name, {})
        for card, damage in getattr(profile, "spell_tower_damage", {}).items():
            if tower.get("valid") and 0 < tower.get("hp", 0) <= damage:
                propose(card, position, 30 if name == "enemy_king" else 18, "Verified spell lethal")
    coverage = defensive_coverage(own, threats,
                                  allocated=getattr(profile, "defense_strategy", "capability") == "allocated")
    for threat, defended in zip(threats, coverage):
        x, y = threat["tile"]
        unit = base_card(threat.get("unit") or threat.get("card") or "")
        air = unit in AIR
        urgency = 1.5 + max(0, y - 14) * .20
        if defended >= 2.5:
            continue
        for card in ("mini-pekka", "knight", "minions", "musketeer", "archers"):
            if air and card in ("mini-pekka", "knight"):
                continue
            counter = ({"mini-pekka": 5., "minions": 4.5, "musketeer": 3.5, "knight": 2., "archers": 2.5}
                       if unit in TANKS else
                       {"mini-pekka": 2.5, "minions": 3., "musketeer": 3., "knight": 3.5, "archers": 3.})
            retreat = 3 if card in RANGED else 1
            target = (x + (-1 if x >= 9 else 1), max(18, min(29, y + retreat)))
            propose(card, target, urgency + counter[card] - defended,
                    "Defend visible " + str(unit), threat=threat)
            if (not air and unit not in TANKS and card == "knight" and y >= 18
                    and (not spatial or unit not in RANGED_UNITS)):
                propose(card, (8 if x < 9 else 9, min(24, y + 1)),
                        urgency + counter[card] - defended + .15,
                        "Pull ground threat toward center", threat=threat, intent="pull")
        for card in deck:
            spec = CARDS[card]
            if (base_card(card) in ("mini-pekka", "knight", "minions", "musketeer", "archers")
                    or spec.kind == "spell" or spec.win_condition
                    or air and not spec.hits_air or base_card(card) == "elixir-collector"):
                continue
            target = (8, 21) if spec.kind == "building" else (x, max(18, min(29, y + 2)))
            utility = urgency + 3.5 - .15 * spec.cost - defended
            propose(card, target, utility, "Defend visible " + str(unit), threat=threat)

    for base in ("arrows", "fireball"):
        card = deck_identity(base, deck)
        if card is None:
            continue
        slot = deck.index(card)
        legal = np.flatnonzero(mask[2 + slot * 576:2 + (slot + 1) * 576])
        aims = np.column_stack((legal % 18, legal // 18))
        delays = impact_delay(observation, profile, card, aims)
        for target, cluster in spell_targets(enemy, legal, radius=SPELL_RADII[base],
                                              delay=delays, observation=observation):
            units = [e.get("unit") or e.get("card") for e in cluster]
            if base == "arrows":
                fragile = sum(unit in SWARM for unit in units)
                fragile_value = sum(FIREBALL_VALUE.get(unit, 0.) for unit in units if unit in SWARM)
                # A full Archer pair is a three-elixir target.
                if fragile >= 3 or fragile_value >= 3:
                    propose(card, target, 4 + fragile * 1.5 + .6 * len(cluster),
                            "Clear dense predicted swarm at impact")
            else:
                value = sum(FIREBALL_VALUE.get(unit, 1.) for unit in units)
                if value >= 4:
                    propose(card, target, 2 + value + 1.2 * max(0, len(cluster) - 2),
                            "Hit dense predicted troop cluster at impact")

    for center in enemy:
        cluster = [e for e in enemy if distance(e["tile"], center["tile"]) <= 2.5]
        value = sum(FIREBALL_VALUE.get(e.get("unit") or e.get("card"), 1.) for e in cluster)
        for card in deck:
            base, spec = base_card(card), CARDS[card]
            if base in ("arrows", "fireball") or spec.kind != "spell":
                continue
            if base in ("clone", "rage", "goblin-barrel", "graveyard", "mirror"):
                continue
            if base in ("the-log", "barbarian-barrel", "earthquake") and any(
                    (e.get("unit") or e.get("card")) in AIR for e in cluster):
                continue
            if len(cluster) >= 3 and value >= spec.cost:
                propose(card, center["tile"], 2 + value, "Control visible troop cluster")

    if not threats:
        for tank in [e for e in own if e.get("card") == "giant" and e["tile"][1] < 27]:
            support = [e for e in own if e.get("card") != "giant" and distance(e["tile"], tank["tile"]) < 6]
            if len(support) < 3:
                for card in ("musketeer", "minions", "archers"):
                    identity = deck_identity(card, deck)
                    if identity and elixir >= profile.costs[identity] + 1:
                        propose(card, (tank["tile"][0], max(18, min(28, tank["tile"][1] + 3))),
                                4.5 - len(support), "Support visible Giant", anchor=tank)
        towers = observation.get("towers") or {}
        left, right = towers.get("enemy_left") or {}, towers.get("enemy_right") or {}
        lane = 14 if right.get("valid") and left.get("valid") and right["hp"] < left["hp"] else 3
        if elixir >= (9 if protect_lead else 7) and not any(e.get("card") == "giant" for e in own):
            propose("giant", (lane, 28), 4, "Build Giant push")
        if elixir >= 9 and not any(e.get("card") == "giant" for e in own):
            for card in ("knight", "archers", "musketeer"):
                propose(card, (lane, 28), 2, "Cycle troop without wasting elixir")
        for card in deck:
            spec = CARDS[card]
            if spec.win_condition and base_card(card) != "giant" and elixir >= max(
                    spec.cost + 2, 9 if protect_lead else 0):
                target = (lane, 6) if spec.deployment == "anywhere" else (lane, 19)
                propose(card, target, 3.5, "Pressure with configured win condition")
            elif spec.kind == "troop" and elixir >= 9:
                propose(card, (lane, 28), 1.8, "Cycle configured troop without wasting elixir")
            elif base_card(card) == "elixir-collector" and elixir >= 9:
                propose(card, (lane, 28), 2, "Invest spare elixir on a clear board")
            elif base_card(card) in ("clone", "rage", "freeze") and len(own) >= 3:
                front = min(own, key=lambda e: e["tile"][1])
                if front["tile"][1] < 14:
                    propose(card, front["tile"], 3, "Support visible attacking troops")
            elif base_card(card) == "mirror":
                details = play_details(observation, profile, card)
                if details and elixir >= details[0] + 2 and CARDS[details[2]].kind == "troop":
                    propose(card, (lane, 19 if CARDS[details[2]].win_condition else 28), 2,
                            "Mirror observed troop play")
    if mask[1] and threats:
        prior = float(neural_scores[1])
        if math.isfinite(prior):
            candidates[1] = {"action_id": 1, "card": profile.ability_card, "tile": None,
                             "score": 3 + .08 * max(-20., prior), "neural_log_score": prior,
                             "reason": "Use verified ready ability against a visible threat"}
    ordered = sorted(candidates.values(), key=lambda c: -c["score"])
    if not ordered or ordered[0]["score"] <= 0:
        if blocked_ranged:
            return 0, "No safe ranged deployment for " + ", ".join(sorted(blocked_ranged)), ordered[:5]
        return 0, "Save elixir for a useful play", ordered[:5]
    return ordered[0]["action_id"], ordered[0]["reason"], ordered[:5]
