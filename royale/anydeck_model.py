"""Deck-conditioned board policy with catalog roles and explicit unknown combat statistics."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
from torch import nn

from royale.cards import CARDS, CATALOG_VERSION, base_card
from royale.competitive_model import CompetitivePolicy
from royale.simulator import RULES_HASH as LEGACY_RULES_HASH, VOCABULARY as LEGACY_VOCABULARY

SCHEMA = "competitive-board-v6-anydeck"
VOCABULARY = dict(LEGACY_VOCABULARY)
for card in sorted(CARDS):
    if card not in VOCABULARY:
        VOCABULARY[card] = len(VOCABULARY)


def role_properties():
    result = np.zeros((len(VOCABULARY), 12), np.float32)
    for card, info in CARDS.items():
        result[VOCABULARY[card]] = [
            info.cost / 10, info.kind == "troop", info.kind == "building", info.kind == "spell",
            info.air, info.hits_air, info.win_condition, info.deployment == "anywhere",
            info.deployment == "dynamic", info.form == "ev1", info.form == "hero", 1]
    return result


RULES_HASH = hashlib.sha256(json.dumps({
    "schema": SCHEMA, "catalog": CATALOG_VERSION, "vocabulary": VOCABULARY,
    "roles": role_properties().tolist(), "legacy_properties": LEGACY_RULES_HASH,
    "supervision": "synthetic-tactical-scenes-v1; no broad combat simulation"
}, sort_keys=True).encode()).hexdigest()


class AnyDeckPolicy(CompetitivePolicy):
    def __init__(self, hidden=128):
        super().__init__(hidden, 80, spatial_placement=True, vocabulary=VOCABULARY)
        self.register_buffer("role_properties", torch.from_numpy(role_properties()))
        self.roles = nn.Linear(12, 32, bias=False)
        nn.init.zeros_(self.roles.weight)

    def embed(self, ids):
        return super().embed(ids) + self.roles(self.role_properties[ids])


@torch.no_grad()
def expand_starter(model):
    """Retain learned board reasoning; new identities start from a similar known role."""
    upgraded = AnyDeckPolicy(model.hidden_size).to(model.cards.weight.device)
    state = upgraded.state_dict()
    for name, value in model.state_dict().items():
        if name not in ("cards.weight", "card_properties"):
            if name not in state or state[name].shape != value.shape:
                raise ValueError("Unsupported parent architecture for any-deck transfer")
            state[name] = value.clone()
    roles = role_properties()
    known = [card for card in LEGACY_VOCABULARY if card in CARDS]
    for card, token in VOCABULARY.items():
        identity = card if card in LEGACY_VOCABULARY else base_card(card)
        if identity not in LEGACY_VOCABULARY:
            identity = min(known, key=lambda c: float(
                ((roles[VOCABULARY[c], :9] - roles[token, :9]) ** 2).sum()))
        state["cards.weight"][token] = model.cards.weight[LEGACY_VOCABULARY[identity]]
    upgraded.load_state_dict(state)
    return upgraded.train(model.training)
