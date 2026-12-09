"""Causal visible-board state. Missing, estimated and observed values stay distinct."""
from __future__ import annotations

import math
import numpy as np

from royale.matching import associate

SCHEMA = "visible-board-v1"
MAX_ENTITIES = 32
GLOBAL_FEATURES = 32
ENTITY_FEATURES = 10
TOWERS = ("own_left", "own_right", "own_king", "enemy_left", "enemy_right", "enemy_king")


class Tracker:
    def __init__(self, ttl=1.0):
        self.ttl = ttl
        self.reset()

    def reset(self):
        self.tracks, self.next_id, self.last_time = {}, 1, None
        self.motion = {}

    def update(self, detections, timestamp):
        if not math.isfinite(timestamp) or (self.last_time is not None and timestamp <= self.last_time):
            raise ValueError("Tracking frames must have increasing finite timestamps")
        self.last_time = timestamp
        self.tracks = {k: v for k, v in self.tracks.items() if timestamp - v["seen"] <= self.ttl}
        self.motion = {k: v for k, v in self.motion.items() if k in self.tracks}
        track_ids = list(self.tracks)
        costs = np.full((len(detections), len(track_ids)), np.inf)
        for i, detection in enumerate(detections):
            for j, track_id in enumerate(track_ids):
                old = self.tracks[track_id]
                if detection["team"] != old["team"]:
                    continue
                if detection.get("card") and old.get("card") and detection["card"] != old["card"]:
                    continue
                dt = timestamp - old["seen"]
                predicted = np.array(old["tile"]) + np.array(old.get("velocity", [0, 0])) * dt
                distance = float(np.linalg.norm(np.array(detection["tile"]) - predicted))
                if distance <= 2.5 + 3 * dt:
                    costs[i, j] = distance / (2.5 + 3 * dt)
        assigned = {i: track_ids[j] for i, j in associate(costs, 1.01)}
        visible = []
        for i, detection in enumerate(detections):
            track_id = assigned.get(i)
            velocity = [0., 0.]
            if track_id is None:
                track_id, self.next_id = self.next_id, self.next_id + 1
            samples = self.motion.get(track_id, [])[-7:] + [(timestamp, list(detection["tile"]))]
            recent = [sample for sample in samples if timestamp - sample[0] <= .6]
            samples = recent if len(recent) >= 2 else samples[-2:]
            self.motion[track_id] = samples
            if len(samples) >= 2:
                # A short position fit smooths detector jitter without blending new
                # movement with a synthetic zero velocity on track acquisition.
                times = np.array([sample[0] - timestamp for sample in samples])
                times -= times.mean()
                points = np.array([sample[1] for sample in samples])
                slope = (times[:, None] * (points - points.mean(axis=0))).sum(axis=0) / (times @ times)
                velocity = np.clip(slope, -10, 10).tolist()
            old = self.tracks.get(track_id, {})
            current = {**detection, "track_id": track_id, "velocity": velocity,
                       "health_fraction": detection.get("health_fraction"),
                       "first_seen": old.get("first_seen", timestamp),
                       "track_age_seconds": timestamp - old.get("first_seen", timestamp),
                       "seen": timestamp, "visible": True, "motion_samples": len(samples)}
            self.tracks[track_id] = current
            visible.append(current)
        # Lost tracks are retained for association only, not asserted to be alive or visible.
        return sorted(visible, key=lambda e: -e["confidence"])

    def recent_enemy_positions(self, timestamp, max_age=.75):
        """Short-lived caution regions only; these are not confirmed living entities."""
        return [{**track, "visible": False, "last_seen_age_seconds": timestamp - track["seen"],
                 "source": "recently_lost_track"}
                for track in self.tracks.values()
                if track.get("team") == "enemy" and 0 < timestamp - track["seen"] <= min(self.ttl, max_age)]


class ActionMemory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.events, self.previous, self.pending = [], None, None

    def observe(self, observation, profile):
        hand = observation.get("hand", [])
        clock = observation.get("clock", {})
        if not observation.get("valid") or len(hand) != 4 or not clock.get("valid"):
            self.previous = self.pending = None
            return
        current = {"hand": tuple(hand), "elixir": observation["elixir"],
                   "seconds": clock["elapsed"], "frame_id": observation["frame_id"]}
        if self.pending and current["hand"] == self.pending["new_hand"]:
            p = self.pending
            self.events.append({"card": p["card"], "side": "own", "time": p["seconds"],
                                "frame_id": p["frame_id"], "tile": None, "kind": "play",
                                "source": "stable_hand_and_elixir_change", "position_known": False})
            self.events = self.events[-64:]
            self.pending = None
        elif self.previous and current["hand"] != self.previous["hand"]:
            left = set(self.previous["hand"]) - set(current["hand"])
            added = set(current["hand"]) - set(self.previous["hand"])
            if len(left) == len(added) == 1:
                card = next(iter(left))
                if self.previous["elixir"] - current["elixir"] >= max(1, profile.costs[card] - 1):
                    self.pending = {"card": card, "new_hand": current["hand"],
                                    "seconds": current["seconds"], "frame_id": current["frame_id"]}
                else:
                    self.pending = None
            else:
                self.pending = None
        elif self.pending:
            self.pending = None
        self.previous = current

    def confirm_position(self, card, tile, observation=None):
        clock = (observation or {}).get("clock") or {}
        elapsed = clock.get("elapsed") if clock.get("valid") else None
        frame_id = (observation or {}).get("frame_id")
        for event in reversed(self.events):
            previous_id = event.get("frame_id")
            recent = (observation is None or
                      (isinstance(frame_id, int) and isinstance(previous_id, int)
                       and 0 <= frame_id - previous_id <= 8))
            if event["card"] == card and not event["position_known"] and recent:
                event.update(tile=list(tile), position_known=True, source="confirmed_gesture_target")
                return
        if observation is not None:
            # Hand animation may have interrupted passive tracking. Confirmation
            # supplies real execution evidence; a proposed action never reaches here.
            self.events.append({"card": card, "side": "own", "time": elapsed, "frame_id": frame_id,
                                "tile": list(tile), "kind": "play", "position_known": True,
                                "source": "confirmed_gesture_target"})
            self.events = self.events[-64:]


def encode_board(observation, profile, vocabulary):
    """Shared training/live features; no hidden opponent hand or elixir is accepted."""
    values = np.zeros(GLOBAL_FEATURES, dtype=np.float32)
    clock = observation.get("clock") or {}
    valid_clock = bool(clock.get("valid"))
    if valid_clock:
        values[:3] = [clock["elapsed"] / 600, clock["remaining"] / 600, 1]
    elixir = observation.get("elixir")
    if elixir is not None and math.isfinite(elixir):
        values[3:5] = [max(0, min(10, elixir)) / 10, 1]
    hand = observation.get("hand", [])
    hand_valid = len(hand) == 4 and len(set(hand)) == 4 and all(c in profile.deck for c in hand)
    values[5:8] = [hand_valid, bool(observation.get("battle")), bool(observation.get("history_complete"))]
    if hand_valid:
        values[8:16] = [card in hand for card in sorted(profile.deck)]
    towers = observation.get("towers") or {}
    for i, name in enumerate(TOWERS):
        tower = towers.get(name, {})
        if tower.get("valid") and tower.get("max_hp"):
            values[16 + i * 2:18 + i * 2] = [np.clip(tower["hp"] / tower["max_hp"], 0, 1), 1]
    entities = np.zeros((MAX_ENTITIES, ENTITY_FEATURES), dtype=np.float32)
    cards = np.zeros(MAX_ENTITIES, dtype=np.int64)
    visible = sorted((e for e in observation.get("entities", []) if e.get("visible")),
                     key=lambda e: (e.get("team") == "enemy" and e["tile"][1] >= 18,
                                    e.get("confidence", 0)), reverse=True)[:MAX_ENTITIES]
    values[28:30] = [sum(e.get("team") == team for e in visible) / MAX_ENTITIES
                     for team in ("own", "enemy")]
    ability = observation.get("ability") or {}
    values[30:32] = [bool(ability.get("ready")), bool(ability.get("known"))]
    for i, entity in enumerate(visible):
        x, y = entity["tile"]
        hp = entity.get("health_fraction")
        vx, vy = entity.get("velocity", [0, 0])
        entities[i] = [x / 17, y / 31, {"own": 1, "enemy": -1}.get(entity.get("team"), 0),
                       hp if hp is not None else 0, hp is not None, vx / 10, vy / 10,
                       entity["confidence"], 1, entity.get("position_uncertainty_tiles", 0) / 6]
        cards[i] = vocabulary.get(entity.get("card"), vocabulary.get("<unknown>", 2))
    if not np.isfinite(values).all() or not np.isfinite(entities).all():
        raise ValueError("Nonfinite board observation")
    return {"board": values, "entities": entities, "entity_cards": cards}
