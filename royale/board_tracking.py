"""Team-marker association and coverage, independent of policy checkpoint shapes."""
from __future__ import annotations

import math

import numpy as np

from royale.board_state import MAX_ENTITIES, TOWERS
from royale.matching import associate


def attach_teams(entities, bars, profile):
    """Use colored markers only for team identity; never estimate unit health."""
    result = [{**e, "health_fraction": None} for e in entities]
    costs = np.full((len(result), len(bars)), np.inf)
    scale = profile.width / 900
    for i, entity in enumerate(result):
        px, py = profile.target(*entity["tile"])
        for j, bar in enumerate(bars):
            if entity["team"] not in ("unknown", bar["team"]):
                continue
            x, y, w, _ = bar["bbox"]
            dx, dy = abs(px - x - w / 2), py - y
            if dx < 60 * scale and 0 < dy < 160 * scale:
                costs[i, j] = math.hypot(dx / (60 * scale), dy / (160 * scale))
    for i, j in associate(costs, 1.5):
        cost = costs[i, j]
        alternatives = [*np.delete(costs[i], j), *np.delete(costs[:, j], i)]
        # Similar nearby feet/markers cannot establish a unit's team.
        if any(other <= cost + .12 for other in alternatives):
            continue
        result[i]["team"] = bars[j]["team"]
    return result


def board_coverage(observation):
    """Diagnostics are completeness checks, never an accuracy or recall score."""
    entities = [e for e in observation.get("entities", []) if e.get("visible")]
    towers = observation.get("towers") or {}
    classified = sum(bool(e.get("card")) for e in entities)
    teams = sum(e.get("team") in ("own", "enemy") for e in entities)
    hp_towers = sum(bool(towers.get(name, {}).get("valid")) for name in TOWERS)
    warnings = []
    if not observation.get("battle"):
        warnings.append("Battle not recognized")
    if classified < len(entities):
        warnings.append(f"{len(entities) - classified} unit identities unknown")
    if teams < len(entities):
        warnings.append(f"{len(entities) - teams} unit teams unknown")
    if hp_towers < len(TOWERS):
        warnings.append(f"{len(TOWERS) - hp_towers} tower HP readings unknown")
    overflow = max(0, len(entities) - MAX_ENTITIES)
    if overflow:
        warnings.append(f"Board neural encoder omits {overflow} units; tactics retain all")
    return {
        "visible_units": len(entities), "classified_units": classified,
        "team_known_units": teams, "unit_health_tracking": "disabled",
        "tower_hp_known": hp_towers, "tower_count": len(TOWERS),
        "board_encoder_capacity": MAX_ENTITIES, "board_encoder_omitted": overflow,
        "projectile_tracking": "unavailable",
        "all_units_verified": False, "warnings": warnings,
        "limitations": ["Detector recall is unmeasured; occluded/unsupported units may be missing",
                        "Unit health tracking is disabled; only tower HP is read",
                        "In-flight projectiles are not observed; spell flight is estimated"],
    }
