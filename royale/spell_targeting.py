"""Impact-time spell placement shared by board assistance and sandbox teachers."""
from __future__ import annotations

import math
import time

import numpy as np

from royale.cards import CARDS, base_card

# Sandbox timings stay separate from live deployment and projectile flight.
SPELL_DELAYS = {"arrows": .5, "fireball": 1.}
SPELL_RADII = {"arrows": 3.5, "fireball": 2.5}
CARD_DRAG_SECONDS = .12
# Approximate live defaults in tiles/second, not patch-certified calibration.
# Public projectile speed units are tiles/minute; measured local impacts take seconds.
LIVE_PROJECTILE_SPEEDS = {"arrows": 1100 / 60, "fireball": 800 / 60}
LIVE_DEPLOY_SECONDS = 1.
SPELL_ORIGIN = np.array([8.5, 29.])


def with_live_timing(observation):
    """Add current frame age after inference without mutating captured evidence."""
    captured = observation.get("captured")
    if captured is None or not math.isfinite(captured):
        return observation
    return {**observation, "live_spell_timing": True,
            "observation_age_seconds": max(0., time.monotonic() - captured),
            "input_delay_seconds": observation.get("input_delay_seconds", CARD_DRAG_SECONDS)}


def impact_delay(observation, profile, card, target=None):
    """Frame-to-impact seconds, optionally one horizon per candidate aim tile."""
    base = base_card(card)
    overrides = getattr(profile, "spell_delays", {})
    if card in overrides or base in overrides:
        # Reviewed overrides represent total release-to-impact time, including flight.
        delay = overrides.get(card, overrides.get(base))
    elif observation.get("live_spell_timing"):
        target = np.asarray(target if target is not None else [8.5, 15.5], dtype=float)
        flight = np.linalg.norm(target - SPELL_ORIGIN, axis=-1) / LIVE_PROJECTILE_SPEEDS[base]
        delay = LIVE_DEPLOY_SECONDS + flight
    else:
        delay = SPELL_DELAYS[base]
    return (delay + observation.get("observation_age_seconds", 0.)
            + observation.get("input_delay_seconds", 0.))


def _motion_ready(entity, point, velocity, observation):
    if entity.get("motion_samples", 2) < 2:
        return False
    if "seen" not in entity or np.linalg.norm(velocity) >= .5:
        return True
    spec = CARDS.get(entity.get("card"))
    if spec is not None and spec.kind == "building":
        return True
    # A troop left motionless after its victim dies can resume walking next frame.
    # Only trust a stationary aim when a visible opponent remains within combat range.
    for other in observation.get("entities", []):
        tile = other.get("tile")
        if (other.get("team") == "own" and other.get("visible") and other.get("confidence", 0) >= .5
                and isinstance(tile, (tuple, list)) and len(tile) == 2
                and all(math.isfinite(v) for v in tile) and math.dist(tile, point) <= 6.5):
            return True
    for name, tower_point in (("own_left", (3., 25.)), ("own_right", (14., 25.)),
                              ("own_king", (8.5, 29.))):
        tower = (observation.get("towers") or {}).get(name, {})
        if tower.get("valid") and tower.get("hp", 0) > 0 and math.dist(tower_point, point) <= 6.5:
            return True
    return False


def spell_forecast(observation, profile, card, target):
    """Expose the same impact assumptions used by targeting for read-only inspection."""
    base = base_card(card)
    if base not in SPELL_RADII or target is None:
        return None
    delay = float(impact_delay(observation, profile, card, target))
    if not math.isfinite(delay) or delay < 0:
        return None
    tile = int(target[1]) * 18 + int(target[0])
    matches = spell_targets(observation.get("entities", []), [tile], delay=delay,
                            radius=SPELL_RADII[base], minimum_targets=1, observation=observation)
    return {"card": card, "target": list(target), "radius_tiles": SPELL_RADII[base],
            "frame_to_impact_seconds": delay,
            "hit_track_ids": [e.get("track_id") for _, cluster in matches for e in cluster],
            "source": "constant_velocity_estimate", "damage_simulated": False,
            "timing_source": "reviewed_override" if card in getattr(profile, "spell_delays", {})
            or base in getattr(profile, "spell_delays", {}) else "approximate_default"}


def spell_targets(entities, legal_tiles, *, delay, radius, minimum_targets=2, observation=None,
                  all_aims=False, diagnostics=None):
    """Return legal spell aims ordered by impact coverage, then landing quality."""
    tiles = np.asarray(legal_tiles, dtype=int)
    horizons = np.asarray(delay, dtype=float)
    audit = diagnostics if diagnostics is not None else {}
    audit.update(legal_tiles=len(tiles), visible_enemies=0, tracked_targets=0,
                 rejected_motion=0, rejected_geometry=0, uncertainty_exceeds_radius=0,
                 maximum_hits=0, target_groups=0, minimum_targets=minimum_targets)
    if (not len(tiles) or horizons.shape not in ((), (len(tiles),))
            or not np.isfinite(horizons).all() or (horizons < 0).any()):
        audit["reason"] = "no_legal_tiles_or_invalid_timing"
        return []
    horizons = np.broadcast_to(horizons, (len(tiles),))
    tracked, positions, velocities, uncertainty = [], [], [], []
    for entity in entities:
        if (not entity.get("visible") or entity.get("team") != "enemy"
                or entity.get("confidence", 0) < .5):
            continue
        audit["visible_enemies"] += 1
        try:
            point = np.asarray(entity.get("tile"), dtype=float)
            velocity = np.asarray(entity.get("velocity", [0., 0.]), dtype=float)
            error = float(entity.get("position_uncertainty_tiles", 0.))
        except (TypeError, ValueError):
            audit["rejected_geometry"] += 1
            continue
        if (point.shape != (2,) or velocity.shape != (2,)
                or not np.isfinite(point).all() or not np.isfinite(velocity).all()
                or not math.isfinite(error) or error < 0):
            audit["rejected_geometry"] += 1
            continue
        if observation is not None and not _motion_ready(entity, point, velocity, observation):
            audit["rejected_motion"] += 1
            continue
        audit["uncertainty_exceeds_radius"] += int(error > radius)
        tracked.append(entity)
        positions.append(point)
        velocities.append(velocity)
        uncertainty.append(error)
    audit["tracked_targets"] = len(tracked)
    if len(tracked) < minimum_targets:
        audit["reason"] = "insufficient_motion_ready_targets"
        return []
    aims = np.column_stack((tiles % 18, tiles // 18))
    predicted = np.clip(np.asarray(positions)[None, :, :]
                        + np.asarray(velocities)[None, :, :] * horizons[:, None, None],
                        [0, 0], [17, 31])
    distances = np.linalg.norm(aims[:, None, :] - predicted, axis=2)
    # Count a hit only when the observed position error also fits inside the blast.
    distances += np.asarray(uncertainty)[None, :]
    covered = distances <= radius
    audit["maximum_hits"] = int(covered.sum(axis=1).max())
    audit["reason"] = "impact_coverage_found" if audit["maximum_hits"] >= minimum_targets else "no_impact_coverage"
    if all_aims:
        return [(tuple(map(int, aims[index])), [tracked[i] for i in np.flatnonzero(covered[index])])
                for index in np.flatnonzero(covered.sum(axis=1) >= minimum_targets)]
    best = {}
    for index in np.flatnonzero(covered.sum(axis=1) >= minimum_targets):
        hits = tuple(np.flatnonzero(covered[index]))
        margins = radius - distances[index, list(hits)]
        quality = (len(hits), float(margins.min()), float(margins.mean()))
        if hits not in best or quality > best[hits][0]:
            best[hits] = (quality, index)
    ordered = sorted(best.items(), key=lambda item: item[1][0], reverse=True)
    audit["target_groups"] = len(ordered)
    return [(tuple(map(int, aims[index])), [tracked[i] for i in hits])
            for hits, (_, index) in ordered]
