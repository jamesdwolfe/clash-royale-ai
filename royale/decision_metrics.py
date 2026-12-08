"""Simulator diagnostics, kept separate from optimization targets and live win claims."""
from __future__ import annotations

import math
import numpy as np

from royale.simulator import CARDS, DECK


class DecisionMetrics:
    def __init__(self):
        self.decisions = self.invalid = self.threat_opportunities = self.threat_waits = 0
        self.defensive_plays = self.compatible_near_threat = self.spell_plays = 0
        self.elixir_spent = 0.

    def observe(self, observation, legal, proposed, action):
        self.decisions += 1
        self.invalid += not (0 <= proposed < len(legal) and legal[proposed])
        threats = [e for e in observation.get("entities", [])
                   if e.get("visible") and e.get("team") == "enemy" and e["tile"][1] >= 18]
        actionable_threat = bool(threats) and bool(legal[2:].any())
        if actionable_threat:
            self.threat_opportunities += 1
            self.threat_waits += action == 0
        if action < 2:
            return
        slot, tile = divmod(action - 2, 576)
        spec = CARDS[DECK[slot]]
        self.elixir_spent += spec.cost
        self.spell_plays += spec.spell
        if actionable_threat:
            self.defensive_plays += 1
            self.compatible_near_threat += any(
                (not CARDS.get(e.get("card"), CARDS["knight"]).air or spec.hits_air)
                and not spec.buildings_only
                and math.hypot(tile % 18 - e["tile"][0], tile // 18 - e["tile"][1]) <= 6
                for e in threats if e.get("card") in CARDS)

    def summary(self):
        return {
            "decision_count": self.decisions, "illegal_proposals": self.invalid,
            "threat_opportunities": self.threat_opportunities, "waits_under_actionable_threat": self.threat_waits,
            "plays_under_actionable_threat": self.defensive_plays,
            "compatible_plays_within_6_tiles": self.compatible_near_threat,
            "spell_plays": self.spell_plays, "elixir_spent": self.elixir_spent,
        }


def aggregate(matches):
    sums = {key: sum(m["decision_metrics"][key] for m in matches)
            for key in matches[0]["decision_metrics"]}
    return {
        **sums,
        "illegal_proposal_rate": sums["illegal_proposals"] / max(1, sums["decision_count"]),
        "wait_rate_under_actionable_threat": (sums["waits_under_actionable_threat"]
                                             / max(1, sums["threat_opportunities"])),
        "compatible_near_threat_play_rate": (sums["compatible_plays_within_6_tiles"]
                                            / max(1, sums["plays_under_actionable_threat"])),
        "mean_tower_damage_dealt": float(np.mean([m["tower_damage_dealt"] for m in matches])),
        "mean_tower_damage_taken": float(np.mean([m["tower_damage_taken"] for m in matches])),
        "mean_tower_hp_difference": float(np.mean([m["tower_hp_difference"] for m in matches])),
        "mean_discounted_return_mse": float(np.mean([m["discounted_return_mse"] for m in matches])),
        "mean_elixir_cap_seconds": float(np.mean([m["elixir_cap_seconds"] for m in matches])),
        "scope": "synthetic diagnostics; proximity/capability is not verified defense success",
    }
