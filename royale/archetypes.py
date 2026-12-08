"""Public-card archetype hypotheses, not a patch-specific or calibrated deck predictor."""
from __future__ import annotations

import numpy as np

from royale.cards import base_card

ARCHETYPES = ("beatdown", "cycle", "control", "siege", "air", "bait")
SIGNATURES = {
    "beatdown": {"giant": 2, "golem": 3, "goblin-giant": 2, "electro-giant": 2,
                 "night-witch": 1.5, "lumberjack": .5},
    "cycle": {"hog-rider": 2, "skeletons": 1, "ice-spirit": 1, "ice-golem": 1,
              "cannon": .5, "firecracker": .5},
    "control": {"miner": 2, "poison": 1.5, "graveyard": 2, "tornado": .5,
                "bomb-tower": .5, "ice-wizard": .5},
    "siege": {"x-bow": 3, "mortar": 3, "tesla": .5, "archers": .25},
    "air": {"lava-hound": 3, "balloon": 2, "flying-machine": .5,
             "mega-minion": .5, "inferno-dragon": .5},
    "bait": {"goblin-barrel": 3, "princess": 2, "goblin-gang": 1.5,
              "skeleton-barrel": 1.5, "dart-goblin": .5, "rocket": .5},
}


def infer_archetype(cards):
    revealed = {base_card(c) for c in cards if isinstance(c, str) and c}
    scores = np.array([sum(SIGNATURES[name].get(c, 0) for c in revealed) for name in ARCHETYPES])
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    recognized = sum(any(c in s for s in SIGNATURES.values()) for c in revealed)
    unknown = max(.1, 1 - min(1., recognized / 4))
    return {"source": "heuristic_public_card_signatures", "calibrated": False,
            "probabilities": {name: float(weight * (1 - unknown)) for name, weight in zip(ARCHETYPES, weights)},
            "unknown": unknown, "revealed_cards": sorted(revealed),
            "best_hypothesis": ARCHETYPES[int(scores.argmax())] if recognized else None}
