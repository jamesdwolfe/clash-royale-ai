"""Versioned event-history baseline. Unknown fields are never invented."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

OBS_SCHEMA = "event-history-13+validity-v1"
ACTION_SCHEMA = "deck8-arena18x32-bottom-v1"
FEATURES = 26
N_ACTIONS = 4609
DECK = ("hog-rider", "musketeer", "cannon", "fireball", "the-log",
        "skeletons", "ice-golem", "ice-spirit")
COSTS = (4, 4, 3, 4, 2, 1, 2, 1)
SPELLS = {3, 4}


def encode_action(card: int, x: int, y: int) -> int:
    if any(type(v) is not int for v in (card, x, y)):
        raise ValueError("Action coordinates and card must be integers")
    if not (0 <= card < 8 and 0 <= x < 18 and 0 <= y < 32):
        raise ValueError("Action outside deck or arena")
    return 1 + card * 576 + y * 18 + x


def decode_action(action: int):
    if not 0 <= action < N_ACTIONS:
        raise ValueError("Invalid action ID")
    if action == 0:
        return None
    card, tile = divmod(int(action) - 1, 576)
    y, x = divmod(tile, 18)
    return card, x, y


def source_tile(x: float, y: float, side: str) -> tuple[int, int]:
    """Native RoyaleAPI coordinates: team home at y=0. Actor home becomes bottom."""
    if side not in ("team", "opponent") or not all(math.isfinite(v) for v in (x, y)):
        raise ValueError("Invalid coordinate perspective")
    if not (0 <= x < 18000 and 0 <= y < 32000):
        raise ValueError("Coordinates outside arena")
    col, row = int(x // 1000), int(y // 1000)
    return (col, 31 - row) if side == "team" else (17 - col, row)


@dataclass
class History:
    own: list[tuple[float, int]] = field(default_factory=list)
    enemy: list[float] = field(default_factory=list)
    enemy_known: bool = True

    def features(self, seconds: float, clock_known: bool = True) -> np.ndarray:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid match clock")
        # Causal history only. Labels at the current timestamp are not in this history.
        values = np.zeros(13, dtype=np.float32)
        valid = np.ones(13, dtype=np.float32)
        values[:5] = [min(seconds / 360, 1), min(len(self.own) / 100, 1),
                      min(len(self.enemy) / 100, 1),
                      min((seconds - self.own[-1][0]) / 30, 1) if self.own else 1,
                      min((seconds - self.enemy[-1]) / 30, 1) if self.enemy else 1]
        values[5:] = 1
        for t, card in self.own:
            if t > seconds:
                raise ValueError("Future action leaked into observation")
            values[5 + card] = min((seconds - t) / 30, 1)
        if not clock_known:
            values[0] = 0
            valid[0] = 0
        if not self.enemy_known:
            values[[2, 4]] = 0
            valid[[2, 4]] = 0
        return np.concatenate((values, valid))


def legal_mask(hand: list[str | None], elixir: float | None, confidence=1.0,
               battle=True) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=bool)
    mask[0] = True
    if (not battle or confidence < 0.99 or elixir is None
            or not math.isfinite(elixir) or not 0 <= elixir <= 10
            or len(hand) != 4 or len(set(hand)) != 4 or any(c not in DECK for c in hand)):
        return mask
    for i, card in enumerate(DECK):
        if card not in hand or COSTS[i] > math.floor(elixir):
            continue
        tiles = mask[1 + i * 576:1 + (i + 1) * 576].reshape(32, 18)
        if i in SPELLS:
            tiles[:] = True
        else:
            tiles[18:31, 1:17] = True
            # Conservative home-side mask: never deploy onto standing home towers.
            tiles[24:27, 2:5] = False
            tiles[24:27, 13:16] = False
            tiles[27:31, 7:11] = False
    return mask


def action_label(action: int) -> str:
    decoded = decode_action(action)
    if decoded is None:
        return "WAIT"
    card, x, y = decoded
    return f"{DECK[card]} [{x}, {y}]"
