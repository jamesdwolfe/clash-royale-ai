"""Seeded public-observation corruption for research rollouts, not a perception model."""
from __future__ import annotations

import copy

import numpy as np


class ObservationNoise:
    def __init__(self, rng, *, entities=.1, hud=.1, events=.15, event_delay=.5):
        self.rng = rng
        self.entities, self.hud = entities, hud
        self.events, self.event_delay = events, event_delay
        self.event_visibility = {}
        # Persistent gaps reflect profiles with no calibrated next-card or tower maxima.
        self.hide_next = bool(hud and rng.random() < .5)
        self.hide_maxima = bool(hud and rng.random() < .5)

    def apply(self, observation):
        obs = copy.deepcopy(observation)
        rng = self.rng
        obs["entities"] = [e for e in obs["entities"] if rng.random() >= self.entities]
        for entity in obs["entities"]:
            if self.entities:
                entity["tile"] = np.clip(np.array(entity["tile"]) + rng.normal(0, .15, 2),
                                         [0, 0], [17, 31]).tolist()
                entity["confidence"] = .8
                entity["position_uncertainty_tiles"] = .6
                if rng.random() < self.entities:
                    entity["health_fraction"] = None
        for name, tower in list(obs["towers"].items()):
            if rng.random() < self.hud:
                obs["towers"][name] = {"valid": False, "hp": None, "max_hp": None}
            elif self.hide_maxima:
                tower["max_hp"] = None
        if self.hide_next or rng.random() < self.hud:
            obs.pop("next_card", None)
        if rng.random() < self.hud:
            obs["elixir"] = None
            obs["valid"] = obs["board_ready"] = False
        if rng.random() < self.hud:
            obs["hand"] = [None] * 4
            obs["valid"] = obs["board_ready"] = False
        now = obs["clock"]["elapsed"]
        visible = []
        incomplete = bool(self.entities or self.hud or self.events or self.event_delay)
        for event in obs["events"]:
            if event["side"] == "own":
                visible.append(event)
                continue
            key = (event["time"], event["card"], tuple(event.get("tile") or ()))
            if key not in self.event_visibility:
                self.event_visibility[key] = (
                    None if rng.random() < self.events else
                    event["time"] + rng.uniform(0, self.event_delay))
            due = self.event_visibility[key]
            if due is not None and due <= now:
                visible.append({**event, "estimated": incomplete})
        obs["events"] = visible
        obs["opponent_events_complete"] = not incomplete
        obs["history_complete"] = not incomplete
        return obs
