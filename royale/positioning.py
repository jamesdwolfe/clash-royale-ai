"""Visible-board deployment constraints with optional placement-only neural ranking."""
from __future__ import annotations

import math
import numpy as np

from royale.cards import AIR, CARDS, base_card

RANGED = frozenset({
    "archers", "musketeer", "three-musketeers", "spear-goblins", "dart-goblin",
    "princess", "firecracker", "archer-queen", "wizard", "ice-wizard",
    "electro-wizard", "witch", "executioner", "flying-machine", "magic-archer",
    "bomber", "bowler", "goblin-demolisher", "little-prince",
    "archer", "spear-goblin",
})
AIR_UNITS = AIR | {"minion", "bat", "lava-pup", "skeleton-dragon", "phoenix-large", "phoenix-small"}
GRID = np.column_stack((np.arange(576) % 18, np.arange(576) // 18)).astype(float)
FAST_APPROACH = {"goblins", "goblin", "spear-goblin", "spear-goblins", "dart-goblin",
                 "mini-pekka", "lumberjack", "elite-barbarians", "bandit", "prince",
                 "dark-prince", "golden-knight", "skeleton", "skeletons"}
DIVE_THREATS = {"bandit", "mega-knight", "golden-knight", "prince", "dark-prince"}
BUILDING_ONLY = {"giant", "golem", "ice-golem", "elixir-golem", "hog-rider", "royal-hogs",
                 "royal-giant", "battle-ram", "ram-rider", "balloon", "lava-hound",
                 "wall-breakers", "skeleton-barrel"}
RANGED_REACH = {"musketeer": 6., "three-musketeers": 6., "archers": 5., "archer": 5.,
                "spear-goblins": 5., "spear-goblin": 5., "dart-goblin": 6.5, "princess": 9.,
                "archer-queen": 5., "magic-archer": 7., "bomber": 4.5, "bowler": 5.}


def point(entity, min_confidence=.5):
    try:
        xy = np.asarray(entity.get("tile"), dtype=float)
        confidence = float(entity.get("confidence", 0))
    except (ValueError, TypeError):
        return None
    if (not entity.get("visible") or not math.isfinite(confidence) or confidence < min_confidence
            or xy.shape != (2,) or not np.isfinite(xy).all()
            or (xy < 0).any() or (xy > [17, 31]).any()):
        return None
    return xy


def _finite(value, default):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


class RangedSafety:
    """Reachable danger regions, not an exact combat simulation or survival guarantee."""
    def __init__(self, card, observation, profile=None, extra_threat=None):
        self.card, self.observation = card, observation
        self.minimum = max(3.5, _finite(getattr(profile, "ranged_min_clearance", 4.25), 4.25))
        deploy = max(.75, _finite(getattr(profile, "ranged_deploy_seconds", 1.), 1.))
        age = _finite(observation.get("observation_age_seconds", 0), float("inf"))
        delay = _finite(observation.get("input_delay_seconds", .12), float("inf"))
        self.invalid = None
        if not observation.get("board_ready"):
            self.invalid = "Board is not readable"
        if not 0 <= age <= 2 or not 0 <= delay <= 2:
            self.invalid = "Ranged deployment timing is unknown or stale"
        self.horizon = deploy + age + delay + .25 if self.invalid is None else 0.
        self.hazards = []
        self.clearance = np.full(576, np.inf)
        self.penalty = np.zeros(576)
        entities = list(observation.get("entities", []))
        if extra_threat is not None and not any(e is extra_threat for e in entities):
            entities.append(extra_threat)
        visible_ids = {e.get("track_id") for e in entities if e.get("visible") and e.get("track_id") is not None}
        recent = [e for e in observation.get("recent_enemy_positions", [])
                  if e.get("track_id") not in visible_ids
                  and 0 <= _finite(e.get("last_seen_age_seconds"), -1) <= .75]
        for entity, lost in [(e, False) for e in entities] + [(e, True) for e in recent]:
            if entity.get("team") != "enemy" or _finite(entity.get("confidence", 0), 0) < .35:
                continue
            if not lost and not entity.get("visible"):
                continue
            xy = point({**entity, "visible": True}, .35)
            if xy is None:
                self.invalid = "An observed enemy position is unreadable"
                continue
            identity = base_card(entity.get("card") or entity.get("unit") or "")
            info = CARDS.get(identity)
            confidence = _finite(entity.get("confidence"), 0)
            # Uncertain identities cannot certify that a troop is harmless to this card.
            harmless = confidence >= .85 and identity in BUILDING_ONLY
            if CARDS[card].air and info is not None and not info.hits_air and confidence >= .85:
                harmless = True
            building = info is not None and info.kind == "building"
            speed_bound = 3.2 if identity in FAST_APPROACH or confidence < .8 or info is None else 2.2
            error = _finite(entity.get("position_uncertainty_tiles", .6), float("inf"))
            if not 0 <= error <= 6:
                self.invalid = "Enemy position uncertainty is invalid"
                continue
            samples = _finite(entity.get("motion_samples", 0), 0)
            try:
                velocity = np.asarray(entity.get("velocity", [0., 0.]), dtype=float)
                speed = float(np.linalg.norm(velocity)) if velocity.shape == (2,) else float("nan")
            except (TypeError, ValueError):
                speed = float("nan")
            if not building and math.isfinite(speed) and speed > 5:
                self.invalid = "Enemy motion exceeds the supported placement forecast"
            trusted_motion = (not lost and samples >= 2 and math.isfinite(speed)
                              and .3 <= speed <= 5 and error <= 1.5)
            elapsed = self.horizon + (_finite(entity.get("last_seen_age_seconds"), 0) if lost else 0)
            if building:
                end, movement = xy, 0.
                estimate = xy
            elif trusted_motion:
                end = np.clip(xy + velocity * elapsed, [0, 0], [17, 31])
                movement = max(speed_bound, speed) * .35
                estimate = end
            else:
                # Zero velocity on a fresh/stationary track is not proof it will stay still.
                end, movement = xy, speed_bound * elapsed
                estimate = np.clip(xy + [0., min(6., speed_bound * elapsed)], [0, 0], [17, 31])
            delta = end - xy
            fraction = np.clip(((GRID - xy) @ delta) / max(1e-9, delta @ delta), 0, 1)
            distance = np.linalg.norm(GRID - (xy + fraction[:, None] * delta), axis=1)
            margin = error + .35 + movement + (2. if identity in DIVE_THREATS else 0.)
            required = 1.5 if harmless else self.minimum
            clearance = distance - margin
            # Compare every tile against every threat, including secondary attackers.
            adjusted = clearance + (self.minimum - required)
            self.clearance = np.minimum(self.clearance, adjusted)
            self.penalty += np.maximum(0., self.minimum + 2 - adjusted) * .15
            self.hazards.append({"entity": entity, "xy": xy, "estimate": estimate,
                                 "clearance": clearance, "required": required,
                                 "movement": movement, "uncertainty": error,
                                 "trusted_motion": trusted_motion, "lost": lost})
        self.safe = self.clearance >= self.minimum
        if self.invalid:
            self.safe[:] = False

    def primary(self, threat):
        for hazard in self.hazards:
            if hazard["entity"] is threat:
                return hazard
        return None

    def cover(self, threat, legal):
        """Soft preference for a healthy friendly screen; never relax the danger mask."""
        enemy = point(threat) if threat is not None else None
        if enemy is None:
            return np.zeros(len(legal))
        aims, reward = GRID[legal], np.zeros(len(legal))
        ray = aims - enemy
        lengths = np.linalg.norm(ray, axis=1)
        enemy_identity = base_card(threat.get("card") or threat.get("unit") or "")
        enemy_spec = CARDS.get(enemy_identity)
        for ally in self.observation.get("entities", []):
            xy = point(ally)
            identity = base_card(ally.get("card") or ally.get("unit") or "")
            spec = CARDS.get(identity)
            hp = _finite(ally.get("health_fraction"), .25)
            if (ally.get("team") != "own" or xy is None or spec is None
                    or spec.kind == "spell" or identity in RANGED or hp < .25
                    or spec.win_condition and identity not in ("giant", "golem", "goblin-giant", "electro-giant")
                    or spec.air and (enemy_spec is None or not enemy_spec.hits_air)
                    or enemy_identity in AIR_UNITS and not spec.hits_air
                    or np.linalg.norm(xy - enemy) > 4):
                continue
            along = (ray @ (xy - enemy)) / np.maximum(lengths ** 2, 1e-9)
            separation = np.linalg.norm(enemy + along[:, None] * ray - xy, axis=1)
            screens = (along > .05) & (along < .8) & (separation <= 1.5)
            reward = np.maximum(reward, screens * min(1., hp) * 1.2)
        return reward

    def report(self, tile):
        tile = int(tile)
        worst = sorted(self.hazards, key=lambda h: h["clearance"][tile] - h["required"])[:3]
        return {"allowed": bool(self.safe[tile]), "reason": self.invalid or (
                    "All observed threat clearances passed" if self.safe[tile] else
                    "An enemy can close on this ranged deployment before it is ready"),
                "ready_horizon_seconds": self.horizon, "minimum_clearance_tiles": self.minimum,
                "threats_checked": len(self.hazards),
                "limiting_threats": [{"card": h["entity"].get("card") or h["entity"].get("unit"),
                                     "clearance": float(h["clearance"][tile]), "required": h["required"],
                                     "motion_trusted": h["trusted_motion"], "recently_lost": h["lost"]}
                                    for h in worst]}


def ranged_placement_check(card, tile, observation, profile=None):
    if base_card(card) not in RANGED:
        return {"allowed": True, "reason": "Not a fragile ranged deployment"}
    if (not isinstance(tile, (tuple, list)) or len(tile) != 2
            or any(not isinstance(v, (int, np.integer)) for v in tile)
            or not 0 <= tile[0] < 18 or not 0 <= tile[1] < 32):
        return {"allowed": False, "reason": "Invalid ranged placement tile"}
    return RangedSafety(card, observation, profile).report(tile[1] * 18 + tile[0])


def projected_threat(entity, observation):
    xy = point(entity)
    if xy is None:
        return None
    try:
        velocity = np.asarray(entity.get("velocity", [0., 0.]), dtype=float)
        uncertainty = float(entity.get("position_uncertainty_tiles", 0))
        age = float(observation.get("observation_age_seconds", 0))
        input_delay = float(observation.get("input_delay_seconds", 0))
        samples = float(entity.get("motion_samples", 2))
    except (TypeError, ValueError):
        return xy
    if (velocity.shape != (2,) or not np.isfinite(velocity).all() or (abs(velocity) > 10).any()
            or not math.isfinite(uncertainty) or not 0 <= uncertainty <= 1.5
            or not math.isfinite(samples) or samples < 2
            or not math.isfinite(age) or not math.isfinite(input_delay)):
        return xy
    # This is a short placement lead, not a simulation of combat or pathfinding.
    horizon = min(1.25, max(0., age) + max(0., input_delay) + .5)
    return np.clip(xy + velocity * horizon, [0, 0], [17, 31])


def choose_tile(card, target, legal, observation, neural_scores, *, threat=None, intent=None, anchor=None,
                profile=None, safety=None, diagnostics=None, placement_scores=None, mode="baseline"):
    """Return a legal, locally useful tile or decline when geometry has no defensible option."""
    from royale.placement_diagnostics import top_tiles
    if mode not in ("baseline", "learned", "hybrid"):
        raise ValueError("Unknown placement ranking mode")
    learned = placement_scores is not None and mode != "baseline"
    trace = diagnostics if diagnostics is not None else {}
    trace.update(tactical_anchor=list(target), selected_tile=None, status="declined",
                 rejection_counts={}, top_alternatives=[])

    def decline(reason):
        trace["decline_reason"] = reason
        return None

    spec = CARDS[card]
    legal = np.asarray(legal, dtype=np.int64)
    if not len(legal) or spec.kind == "spell":
        return decline("no_legal_nonspell_tiles")
    aims = np.column_stack((legal % 18, legal // 18)).astype(float)
    preferred = np.asarray(target, dtype=float)
    if preferred.shape != (2,) or not np.isfinite(preferred).all():
        return decline("invalid_tactical_anchor")
    own = [(e, xy) for e in observation.get("entities", [])
           if e.get("team") == "own" and (xy := point(e)) is not None]
    buildings = [(e, xy) for e, xy in own
                 if CARDS.get(base_card(e.get("card") or e.get("unit") or ""))
                 and CARDS[base_card(e.get("card") or e.get("unit"))].kind == "building"]
    valid = np.ones(len(legal), dtype=bool)
    rejections = {}

    def constrain(condition, reason):
        valid[:] &= condition
        rejections[reason] = ~np.asarray(condition, dtype=bool)
        trace["rejection_counts"][reason] = int(rejections[reason].sum())

    penalty = np.zeros(len(legal), dtype=float)
    reason = "local legal placement"
    ranged = base_card(card) in RANGED
    field = (safety or RangedSafety(card, observation, profile, threat)) if ranged else None
    if field is not None:
        constrain(field.safe[legal] & (field.clearance[legal] >= field.minimum + .25), "ranged_danger")
        penalty += field.penalty[legal]
    enemy = projected_threat(threat, observation) if threat is not None else None
    if threat is not None and enemy is None:
        return decline("unreadable_threat")
    if enemy is not None:
        tx, ty = enemy
        if spec.kind == "building":
            threat_info = CARDS.get(base_card(threat.get("card") or threat.get("unit") or ""))
            if threat_info is not None and threat_info.kind == "building" and ty < 18:
                return decline("stationary_siege_cannot_be_pulled")
            # Mirror the pull tile with the threat lane. Do not duplicate a healthy
            # compatible defense already covering that lane.
            preferred = np.array([7. if tx < 8.5 else 10., 21. if ty < 24 else 23.])
            for existing, xy in buildings:
                health = existing.get("health_fraction")
                healthy = health is None or isinstance(health, (int, float)) and math.isfinite(health) and health >= .25
                info = CARDS[base_card(existing.get("card") or existing.get("unit"))]
                identity = base_card(threat.get("card") or threat.get("unit") or "")
                compatible = identity not in AIR_UNITS or info.hits_air
                if healthy and compatible and abs(xy[0] - tx) <= 5 and np.linalg.norm(xy - enemy) <= 8:
                    return decline("existing_building_covers_threat")
            constrain((aims[:, 0] >= 6) & (aims[:, 0] <= 11)
                      & (aims[:, 1] >= 19) & (aims[:, 1] <= 24), "building_pull_region")
            reason = "threat-side central building pull"
        elif intent == "pull":
            if ty > 24:
                return decline("threat_too_deep_to_pull")
            preferred = np.array([8. if tx < 8.5 else 9., min(24., ty + 1)])
            constrain((np.linalg.norm(aims - enemy, axis=1) <= 5.5)
                      & (aims[:, 1] >= ty), "reachable_pull_region")
            reason = "reachable central ground pull"
        elif ranged:
            hazard = field.primary(threat)
            estimate = hazard["estimate"] if hazard is not None else enemy
            reach = RANGED_REACH.get(base_card(card), 5.5)
            preferred = np.array([estimate[0], min(30., max(18., estimate[1] + reach - .5))])
            separation = np.linalg.norm(aims - estimate, axis=1)
            constrain((separation <= reach + 2) & (abs(aims[:, 0] - tx) <= 6)
                      & (aims[:, 1] >= min(30., ty - 1)), "ranged_engagement_region")
            penalty += .3 * abs(separation - (reach - .5))
            penalty -= field.cover(threat, legal)
            reason = "ranged backline selected against all enemy approach regions"
        else:
            preferred = np.array([tx + (1 if tx < 8.5 else -1), min(30., max(18., ty + 1))])
            constrain((np.linalg.norm(aims - enemy, axis=1) <= 5.5)
                      & (aims[:, 1] >= min(30., ty - 1)), "melee_interception_region")
            reason = "same-lane melee interception"
    if anchor is not None:
        leader = point(anchor)
        if leader is None or leader[1] < 12:
            return decline("unreadable_or_distant_friendly_anchor")
        preferred = np.array([leader[0], min(30., max(18., leader[1] + 3))])
        constrain(aims[:, 1] >= leader[1] + 2, "behind_friendly_tank")
        reason = "support behind the visible friendly tank"

    delta = np.linalg.norm(aims - preferred, axis=1)
    if not ranged and not learned:
        constrain(delta <= 4, "fixed_anchor_radius")
    elif ranged:
        # Search the full useful backline, not just four tiles around an unsafe proposal.
        delta *= .4
        penalty -= np.minimum(2, np.maximum(0, field.clearance[legal] - field.minimum)) * .35
    for _, xy in buildings:
        condition = np.linalg.norm(aims - xy, axis=1) >= (3. if spec.kind == "building" else 2.)
        previous = rejections.get("friendly_building_spacing", np.zeros(len(legal), dtype=bool))
        constrain(condition & ~previous, "friendly_building_spacing")
    if ranged:
        for existing, xy in own:
            identity = base_card(existing.get("card") or existing.get("unit") or "")
            if identity in RANGED:
                penalty += np.maximum(0, 2.5 - np.linalg.norm(aims - xy, axis=1)) * 2
    source = np.asarray(placement_scores if learned else neural_scores, dtype=float)
    if source.shape != (576,) or np.isnan(source).any() or np.isposinf(source).any():
        return decline("invalid_placement_scores")
    prior = source[legal]
    constrain(np.isfinite(prior), "nonfinite_model_score")
    trace.update(preferred_tile=preferred.tolist(), allowed_tiles=int(valid.sum()), mode=mode)
    legal_lookup = {int(tile): i for i, tile in enumerate(legal)}
    allowed = np.zeros(576, dtype=bool)
    allowed[legal] = True
    for alternative in top_tiles(source, allowed):
        xy = alternative["tile"]
        index = legal_lookup[xy[1] * 18 + xy[0]]
        reasons = [name for name, rejected in rejections.items() if rejected[index]]
        trace["top_alternatives"].append({**alternative, "rejected_by": reasons,
                                          "eligible": bool(valid[index])})
    if not valid.any():
        return decline("no_tile_passes_constraints")
    if learned:
        trace["_eligible_tiles"] = legal[valid].tolist()
    prior = np.where(valid, np.clip(prior - prior[valid].max(), -60 if learned else -6, 0), -60)
    # Geometry dominates; the replay model only breaks close placement alternatives.
    utility = (prior if mode == "learned" else prior - .25 * (delta + penalty)) if learned else (
        -delta - penalty + .12 * prior)
    utility[~valid] = -np.inf
    chosen = int(np.argmax(utility))
    trace.update(status="selected", selected_tile=[int(legal[chosen] % 18), int(legal[chosen] // 18)])
    for alternative in trace["top_alternatives"]:
        if alternative["eligible"] and alternative["tile"] != trace["selected_tile"]:
            alternative["rejected_by"] = ["lower_combined_rank"]
    details = {"rule": reason, "preferred_tile": preferred.tolist(),
               "projected_threat": enemy.tolist() if enemy is not None else None}
    if field is not None:
        details["safety"] = field.report(legal[chosen])
    return int(legal[chosen]), details
