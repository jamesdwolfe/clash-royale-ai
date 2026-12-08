"""Causal opponent estimates. Visual appearances are evidence, not private telemetry."""
from __future__ import annotations

import math
import numpy as np

from royale.archetypes import infer_archetype

class OpponentBelief:
    def __init__(self, costs):
        self.costs = dict(costs)
        self.reset()

    def reset(self):
        self.last_time = None
        self.lower, self.upper = 0., 10.
        self.seen_events, self.seen_tracks = set(), set()
        self.candidates, self.last_spawn = {}, {}
        self.events, self.revealed = [], {}
        self.visible_cards = set()
        self.complete = False
        self.distribution = np.full(101, 1 / 101)

    def shifted(self, amount):
        positions = np.clip(np.arange(101) + amount * 10, 0, 100)
        lower = np.floor(positions).astype(int)
        fraction = positions - lower
        return (np.bincount(lower, self.distribution * (1 - fraction), minlength=101)
                + np.bincount(np.minimum(lower + 1, 100), self.distribution * fraction, minlength=101))

    def observe(self, observation):
        clock = observation.get("clock") or {}
        now = clock.get("elapsed")
        if not clock.get("valid") or not isinstance(now, (int, float)) or not math.isfinite(now) or now < 0:
            self.complete = False
            self.lower, self.upper = 0., 10.
            self.distribution[:] = 1 / 101
            return self.snapshot()
        if self.last_time is not None and now < self.last_time:
            self.reset()
        first = self.last_time is None
        cursor = now if first else self.last_time
        # Only a complete public deployment log can justify a positive lower bound.
        complete = observation.get("opponent_events_complete") is True
        if complete and (first and now == 0):
            self.lower = self.upper = 5.
            self.distribution[:] = 0
            self.distribution[50] = 1
        elif not (complete and self.complete):
            self.lower, self.upper = 0., 10.
        if not complete:
            for entry in self.revealed.values():
                entry["estimated"] = True
            # Unseen spending is unresolved. Diffuse toward a broad prior during gaps.
            mixing = min(1., (now - cursor) / 30)
            self.distribution = (1 - mixing) * self.distribution + mixing / 101
        self.complete, self.last_time = complete, now
        incoming = []
        for event in observation.get("events", []):
            if event.get("side") != "enemy" or event.get("kind") != "play":
                continue
            when, card = event.get("time"), event.get("card")
            if not card or not isinstance(when, (int, float)) or not math.isfinite(when) or not 0 <= when <= now:
                continue
            key = (event.get("event_id"), when, card, tuple(event.get("tile") or ()))
            if key in self.seen_events:
                continue
            self.seen_events.add(key)
            incoming.append({**event, "estimated": not complete,
                             "evidence": "public_deployment_log" if complete else "visual_event"})
        # A unit already present on the first frame is not a newly observed deployment.
        tracks = [e for e in observation.get("entities", [])
                  if e.get("team") == "enemy" and e.get("visible") and e.get("track_id") is not None]
        for entity in tracks:
            if entity.get("card") and entity.get("confidence", 0) >= .75:
                self.visible_cards.add(entity["card"])
            track = entity["track_id"]
            if first or complete:
                self.seen_tracks.add(track)
                continue
            if track in self.seen_tracks:
                continue
            card, tile = entity.get("card"), entity.get("tile", [0, 31])
            if entity.get("confidence", 0) < .75 or tile[1] > 14 or not card:
                continue
            old = self.candidates.get(track)
            self.candidates[track] = (card, observation.get("frame_id"), now)
            if not old or old[0] != card or old[1] == observation.get("frame_id") or now - old[2] > 1:
                continue
            self.seen_tracks.add(track)
            # Group multi-unit spawns. These estimates never establish exact cycle or spending.
            if now - self.last_spawn.get(card, -100) < 1.5:
                continue
            self.last_spawn[card] = now
            incoming.append({"card": card, "time": now, "side": "enemy", "kind": "play",
                             "tile": list(tile), "estimated": True, "evidence": "stable_new_track"})
        self.candidates = {k: v for k, v in self.candidates.items() if now - v[2] <= 2}

        def regenerate(until):
            nonlocal cursor
            double = clock.get("double_elixir_at", 120.)
            triple = clock.get("triple_elixir_at", 240.)
            boundaries = ((0., double, 1 / 2.8), (double, triple, 1 / 1.4),
                          (triple, float("inf"), 3 / 2.8))
            regen = sum(max(0., min(until, end) - max(cursor, start)) * rate
                        for start, end, rate in boundaries)
            self.distribution = self.shifted(regen)
            if self.complete:
                self.lower, self.upper = min(10., self.lower + regen), min(10., self.upper + regen)
            cursor = until

        for event in sorted(incoming, key=lambda e: e["time"]):
            if event["time"] >= cursor:
                regenerate(event["time"])
            elif complete:
                self.lower, self.upper, self.complete = 0., 10., False
                self.distribution[:] = 1 / 101
            for entry in self.revealed.values():
                entry["observed_plays_since"] += 1
            card = event["card"]
            self.revealed[card] = {"last_seen": event["time"], "observed_plays_since": 0,
                                   "estimated": event["estimated"]}
            cost = self.costs.get(card)
            if self.complete and not event["estimated"] and cost is not None:
                # Missing history or a late initial observation cannot justify exact spending.
                self.lower = max(0., self.lower - cost)
                self.upper = max(0., self.upper - cost)
            elif complete:
                self.lower, self.upper, self.complete = 0., 10., False
                self.distribution[:] = 1 / 101
            if cost is not None:
                # 0.6 is a hypothesis weight, NOT a calibrated deployment probability.
                weight = 1. if self.complete and not event["estimated"] else .6
                self.distribution = weight * self.shifted(-cost) + (1 - weight) * self.distribution
            self.events.append(event)
        regenerate(now)
        if not self.complete:
            for entry in self.revealed.values():
                entry["estimated"] = True
        self.events = self.events[-64:]
        return self.snapshot()

    def snapshot(self):
        grid = np.arange(101) / 10
        mean = float(np.dot(self.distribution, grid))
        spread = math.sqrt(max(0., float(np.dot(self.distribution, (grid - mean)**2))))
        cycle = {}
        for card, entry in self.revealed.items():
            exact = self.complete and not entry["estimated"]
            cycle[card] = {**entry, "cycle_known": exact,
                           "minimum_plays_until_return": max(0, 4 - entry["observed_plays_since"]) if exact else 0,
                           "could_be_in_hand": not exact or entry["observed_plays_since"] >= 4}
        return {"source": "public_evidence_estimate", "elixir": {"lower": self.lower, "upper": self.upper},
                "archetype": infer_archetype(self.visible_cards | self.revealed.keys()),
                "elixir_estimate": {"mean": mean, "standard_deviation": spread,
                                    "model": "heuristic histogram; not calibrated confidence"},
                "events_complete": self.complete, "cards": cycle,
                "limitations": ["standard four-play cycle only; special cycle mechanics are unsupported",
                                "new tracks may be spawns or reacquisitions; visual events are uncertain"]}
