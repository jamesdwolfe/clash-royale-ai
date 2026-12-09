"""Tower finishing from reviewed damage or explicitly enabled conservative estimates."""
from __future__ import annotations

from itertools import combinations
import math

from royale.cards import CARDS, base_card
from royale.spell_targeting import SPELL_RADII, impact_delay

# Level-11 reference values, separate from the approximate sandbox combat stats.
# https://supercell.com/en/games/clashroyale/blog/release-notes/june-balance-changes-2026/
# https://supercell.com/en/games/clashroyale/blog/release-notes/september-balance-changes-2026/
# Fireball's September reduction is 172 -> 159; Arrows' June reduction is 93 -> 75.
TOWER_DAMAGE_REFERENCE = {"fireball": (159, 3), "arrows": (75, 1)}
TOWER_POSITIONS = {"enemy_left": (3, 6), "enemy_right": (14, 6), "enemy_king": (8, 2)}


def number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def tower_damage(profile, card):
    """Never assume tournament level when the actual card level is unknown."""
    if card not in profile.deck or CARDS[card].kind != "spell":
        return None
    reviewed = getattr(profile, "spell_tower_damage", {}).get(card)
    if number(reviewed) is not None and 0 < reviewed <= 5000:
        return {"damage": reviewed, "source": "reviewed_override"}
    if (getattr(profile, "tower_finish_strategy", "reviewed") != "conservative"
            or base_card(card) not in TOWER_DAMAGE_REFERENCE):
        return None
    reference, minimum = TOWER_DAMAGE_REFERENCE[base_card(card)]
    configured = getattr(profile, "levels", {}).get(card, 0)
    known = type(configured) is int and minimum <= configured <= 16
    level = configured if known else minimum
    # Scaling is an estimate, not a verified in-game reading. Round down with a
    # 5% margin for rounding differences; reviewed per-card damage always wins.
    damage = math.floor(reference * 1.1 ** (level - 11) * .95)
    return {"damage": damage, "source": "conservative_level_estimate" if known
            else "conservative_minimum_level", "level_used": level,
            "level_known": known, "reference_patch": "2026-09-08", "margin": .05}


def _awaiting_impact(observation, profile, position):
    elapsed = number((observation.get("clock") or {}).get("elapsed"))
    for event in observation.get("events") or []:
        card, tile = event.get("card"), event.get("tile")
        if (event.get("side") != "own" or event.get("kind") != "play"
                or base_card(card or "") not in SPELL_RADII
                or not isinstance(tile, (list, tuple)) or len(tile) != 2
                or any(number(v) is None for v in tile)
                or math.dist(tile, position) > SPELL_RADII[base_card(card)]):
            continue
        at = number(event.get("time"))
        if at is None or elapsed is None:
            return True
        # Event time comes from whole-second OCR. Include that quantization plus
        # the last Arrows volley before spending again against the old HP reading.
        horizon = float(impact_delay(observation, profile, card, tile)) + 1.5
        if 0 <= elapsed - at < horizon:
            return True
    return False


def finishing_options(observation, profile, mask, *, urgent_defense=False):
    """Offer one cast at a time; a combo is re-evaluated after observed impact."""
    deck = sorted(profile.deck)
    clock = observation.get("clock") or {}
    remaining = number(clock.get("remaining")) if clock.get("valid") else None
    elixir = number(observation.get("elixir")) or 0
    options = []
    for name, position in TOWER_POSITIONS.items():
        tower = (observation.get("towers") or {}).get(name) or {}
        hp = number(tower.get("hp"))
        if (not tower.get("valid") or tower.get("destroyed") or hp is None or hp <= 0
                or _awaiting_impact(observation, profile, position)):
            continue
        available = []
        for slot, card in enumerate(deck):
            damage = tower_damage(profile, card)
            action = 2 + slot * 576 + position[1] * 18 + position[0]
            if damage is not None and mask[action]:
                if base_card(card) in SPELL_RADII:
                    delay = float(impact_delay(observation, profile, card, position))
                    # Arrows needs its final volley, not just the first impact.
                    delay += .4 if base_card(card) == "arrows" else 0
                else:
                    delay = number(getattr(profile, "spell_delays", {}).get(card))
                    if delay is not None:
                        delay += observation.get("observation_age_seconds", 0.)
                        delay += observation.get("input_delay_seconds", 0.)
                if delay is None or math.isfinite(delay) and delay >= 0:
                    available.append({"card": card, "cost": profile.costs[card],
                                      "impact_seconds": delay, **damage})
        singles = [(entry,) for entry in available if entry["damage"] >= hp]
        plans = singles
        if not singles and not urgent_defense and remaining is not None:
            plans = [pair for pair in combinations(available, 2)
                     if sum(e["cost"] for e in pair) <= math.floor(elixir)
                     and all(base_card(e["card"]) in SPELL_RADII for e in pair)
                     and sum(e["damage"] for e in pair) >= hp]
        for plan in plans:
            ordered = sorted(plan, key=lambda e: (-e["damage"], e["cost"]))
            # The next spell waits for confirmation/impact instead of firing blindly.
            duration = (sum(e["impact_seconds"] for e in ordered) + 2 * (len(plan) - 1)
                        if all(e["impact_seconds"] is not None for e in ordered) else None)
            if remaining is not None and duration is not None and duration + .5 > remaining:
                continue
            total_cost = sum(e["cost"] for e in plan)
            evidence = {"tower": name, "hp": hp, "spells": ordered,
                        "total_damage": sum(e["damage"] for e in plan),
                        "total_cost": total_cost, "casts": len(plan)}
            options.append({"card": ordered[0]["card"], "target": position,
                            "utility": 30 - total_cost - .25 * len(plan),
                            "priority": 3 if name == "enemy_king" else 2,
                            "reason": ("Verified spell lethal" if len(plan) == 1
                                       and ordered[0]["source"] == "reviewed_override"
                                       else "Finish tower with affordable spell combo" if len(plan) > 1
                                       else "Finish tower with conservative spell damage"),
                            "tower_finish": evidence})
    return options
