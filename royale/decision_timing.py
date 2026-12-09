"""Time-weighted observed decision diagnostics; opportunities are not verified mistakes."""
from __future__ import annotations

from collections import deque
import math

import numpy as np


class DecisionTiming:
    def __init__(self):
        self.previous = None
        self.elapsed = self.unknown = self.wait = self.cap = self.cap_wait = self.pending = 0.
        self.support = 0.
        self.samples = self.gaps = self.responses = 0
        self.threats = {}
        self.response_times = deque(maxlen=1000)
        self.window_open = False
        self.window_played = False
        self.windows = self.unplayed_windows = 0
        self.pressure_since = None

    def observe(self, observation, captured, decision=None, pending=False):
        if not isinstance(captured, (int, float)) or not math.isfinite(captured):
            return
        obs = observation or {}
        aligned = bool(decision and decision.get("frame_id") == obs.get("frame_id"))
        decision = decision if aligned else {}
        known = bool(obs.get("valid") and obs.get("battle") and (obs.get("clock") or {}).get("valid"))
        elixir = obs.get("elixir")
        capped = known and type(elixir) in (int, float) and math.isfinite(elixir) and elixir >= 10
        support = bool(known and (decision.get("placement_trace") or {}).get("pressure", {}).get(
            "counterpush_available"))
        pressure = bool(known and not pending and (decision.get("placement_trace") or {}).get(
            "pressure", {}).get("pressure_available") and decision.get("action_id") == 0)
        now = {"time": captured, "known": known, "capped": capped, "support": support,
               "wait": decision.get("action_id") == 0 and not pending, "pending": bool(pending),
               "clock": (obs.get("clock") or {}).get("elapsed")}
        previous = self.previous
        self.previous = now
        self.samples += 1
        if previous:
            dt = captured - previous["time"]
            clock_reversed = (isinstance(now["clock"], (int, float))
                              and isinstance(previous["clock"], (int, float))
                              and now["clock"] < previous["clock"])
            if not 0 < dt <= 1. or clock_reversed:
                self.gaps += 1
                self.threats.clear()
                self.window_open = self.window_played = False
                self.pressure_since = None
                return
            self.elapsed += dt
            if previous["pending"]:
                self.pending += dt
            if not previous["known"] or not known:
                self.unknown += dt
            else:
                if previous["wait"]:
                    self.wait += dt
                if previous["capped"] and capped:
                    self.cap += dt
                    if previous["wait"]:
                        self.cap_wait += dt
                if previous["support"] and support:
                    self.support += dt
        self.pressure_since = (self.pressure_since if self.pressure_since is not None else captured) if pressure else None
        if not known:
            # A lost observation cannot establish a missed window or response delay.
            self.threats.clear()
            self.window_open = self.window_played = False
            return
        if support and not self.window_open:
            self.windows += 1
            self.window_open = True
            self.window_played = False
        if self.window_open and decision.get("state") == "dispatched_unconfirmed" and decision.get("card") == "hog-rider":
            self.window_played = True
        if not support and self.window_open:
            self.unplayed_windows += not self.window_played
            self.window_open = self.window_played = False
        active = set()
        for entity in obs.get("entities", []):
            xy, key = entity.get("tile"), entity.get("track_id")
            if (key is None or entity.get("team") != "enemy" or not entity.get("visible")
                    or entity.get("confidence", 0) < .5 or not isinstance(xy, (list, tuple))
                    or len(xy) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xy)
                    or xy[1] < 20):
                continue
            from royale.board_tactics import is_combat_threat
            if not is_combat_threat(entity):
                continue
            active.add(key)
            started, answered = self.threats.setdefault(key, (captured, False))
            tile = decision.get("tile")
            from royale.cards import CARDS
            info = CARDS.get(decision.get("card"))
            response = (not answered and decision.get("state") == "dispatched_unconfirmed"
                        and info and not info.win_condition and isinstance(tile, (list, tuple))
                        and len(tile) == 2 and math.dist(tile, xy) <= 8)
            if response:
                self.responses += 1
                self.response_times.append(captured - started)
                self.threats[key] = (started, True)
        self.threats = {k: v for k, v in self.threats.items() if k in active}

    def context(self, captured):
        fresh = self.previous and 0 <= captured - self.previous["time"] <= 1.
        return {"safe_pressure_wait_seconds": max(0., captured - self.pressure_since)
                if fresh and self.pressure_since is not None else 0.}

    def summary(self):
        return {
            "samples": self.samples, "covered_seconds": self.elapsed,
            "unknown_state_seconds": self.unknown, "wait_seconds": self.wait,
            "observed_elixir_cap_seconds": self.cap, "cap_wait_seconds": self.cap_wait,
            "confirmation_pending_seconds": self.pending, "counterpush_opportunity_seconds": self.support,
            "counterpush_windows": self.windows, "closed_unplayed_windows": self.unplayed_windows,
            "defensive_responses": self.responses,
            "defensive_response_p50_seconds": float(np.median(self.response_times)) if self.response_times else None,
            "defensive_response_p95_seconds": float(np.percentile(self.response_times, 95)) if self.response_times else None,
            "observation_gaps_excluded": self.gaps,
            "scope": "Observed time with <=1s gaps; cap duration is not exact lost elixir. "
                     "Threat proximity and unplayed counterpush windows are review signals, not proven mistakes.",
        }
