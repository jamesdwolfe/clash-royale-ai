"""Deck suggestions from repeated visible cards in one battle, never hidden slots."""
from __future__ import annotations

import math

from royale.cards import CARDS, base_card


class DeckDetection:
    def __init__(self):
        self.reset()

    def reset(self):
        self.seen = {}
        self.previous = []
        self.timestamp = None

    @staticmethod
    def identity(evidence):
        if not evidence or not evidence.get("recognized") or evidence.get("card") not in CARDS:
            return None
        score, margin = evidence.get("similarity", 0), evidence.get("margin", 0)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (score, margin)):
            return None
        if score < .65 or margin < .10:
            return None
        family = base_card(evidence["card"])
        for identity in (evidence.get("deck_card"), evidence.get("observed_art"), evidence["card"]):
            if identity in CARDS and base_card(identity) == family:
                return identity
        return None

    def observe(self, hand_evidence, next_evidence, captured):
        current = [self.identity(e) for e in hand_evidence] if len(hand_evidence) == 4 else [None] * 4
        current.append(self.identity(next_evidence))
        families = [base_card(c) if c else None for c in current]
        # Duplicate slots or a next-card animation cannot certify a card identity.
        current = [c if c and families.count(base_card(c)) == 1 else None for c in current]
        if self.timestamp is not None and 0 < captured - self.timestamp <= 2:
            for card, previous in zip(current, self.previous):
                if card is not None and card == previous:
                    family = base_card(card)
                    old = self.seen.get(family)
                    # Base art can appear between upgraded draws; retain an observed form.
                    if old is None or card != family:
                        self.seen[family] = card
        self.previous, self.timestamp = current, captured
        return {"cards": sorted(self.seen.values()), "complete": len(self.seen) == 8,
                "conflict": len(self.seen) > 8, "source": "temporally_confirmed_visible_cards"}
