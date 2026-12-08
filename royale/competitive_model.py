"""Entity/event attention with legal action hierarchy and discounted-return distribution."""
from __future__ import annotations

import torch
from torch import nn

from royale.board_learning import BoardPolicy
from royale.spatial import SpatialPlacement


def hierarchical_log_probs(gate, slots, tiles, legal):
    """Mask conditional choices before normalization, preserving legal play-gate mass."""
    positions = legal[..., 2:].reshape(*slots.shape, 576)
    cards = positions.any(-1)
    gate_legal = torch.stack((legal[..., 0], cards.any(-1)), -1)
    gate = gate.masked_fill(~gate_legal, -1e9).log_softmax(-1)
    slots = slots.masked_fill(~cards, -1e9).log_softmax(-1)
    tiles = tiles.masked_fill(~positions, -1e9).log_softmax(-1)
    plays = gate[..., 1, None, None] + slots[..., None] + tiles
    scores = torch.cat((gate[..., :1], torch.full_like(gate[..., :1], -1e9), plays.flatten(-2)), -1)
    return scores.masked_fill(~legal, -1e9)


class CompetitivePolicy(BoardPolicy):
    def __init__(self, hidden=128, context_features=80, *, state_dependent_cards=True,
                 spatial_placement=False, vocabulary=None):
        options = {"vocabulary": vocabulary} if vocabulary is not None else {}
        super().__init__(hidden=hidden, context_features=context_features, **options)
        if state_dependent_cards:
            # A linear concatenation cancels the shared state term in card softmax.
            self.slot = nn.Sequential(nn.Linear(hidden + 32, hidden), nn.SiLU(),
                                      nn.Linear(hidden, 1))
        self.entity_relations = nn.MultiheadAttention(hidden, 4, batch_first=True, dropout=0)
        self.entity_norm = nn.LayerNorm(hidden)
        self.event_encoder = nn.Sequential(nn.Linear(40, hidden), nn.SiLU())
        self.event_attention = nn.MultiheadAttention(hidden, 4, batch_first=True, dropout=0)
        self.memory = nn.GRU(hidden * 3, hidden, batch_first=True)
        del self.value
        self.outcome = nn.Linear(hidden, 3)
        self.future_board = nn.Linear(hidden, 9)
        # Auxiliary prediction is action-conditioned; it is not used as a search engine.
        self.action_encoder = nn.Sequential(nn.Linear(35, hidden), nn.SiLU())
        self.register_buffer("outcome_support", torch.tensor([-1., 0., 1.]))
        self.spatial = SpatialPlacement(42, hidden + 32) if spatial_placement else None

    def forward(self, batch, hidden=None, *, auxiliary=False):
        b, t = batch["board"].shape[:2]
        deck = self.embed(batch["deck"])
        state = self.global_encoder(torch.cat((batch["board"], deck.flatten(-2), batch["context"]), -1))
        entities = self.entity_encoder(torch.cat((batch["entities"], self.embed(batch["entity_cards"])), -1))
        entities = entities.reshape(b * t, 32, -1)
        entities = torch.cat((entities, torch.zeros_like(entities[:, :1])), 1)
        missing = batch["entities"][..., 8].reshape(b * t, 32) == 0
        missing = torch.cat((missing, torch.zeros((b * t, 1), dtype=torch.bool, device=state.device)), 1)
        related, _ = self.entity_relations(entities, entities, entities, key_padding_mask=missing,
                                           need_weights=False)
        entities = self.entity_norm(entities + related)
        board, _ = self.attention(state.reshape(b * t, 1, -1), entities, entities,
                                  key_padding_mask=missing, need_weights=False)
        events = self.event_encoder(torch.cat((self.embed(batch["event_cards"]), batch["events"]), -1))
        events = events.reshape(b * t, -1, self.hidden_size)
        event_missing = batch["events"][..., -1].reshape(b * t, -1) == 0
        events = torch.cat((events, torch.zeros_like(events[:, :1])), 1)
        event_missing = torch.cat((event_missing, torch.zeros((b * t, 1), dtype=torch.bool,
                                                              device=state.device)), 1)
        history, _ = self.event_attention(state.reshape(b * t, 1, -1), events, events,
                                          key_padding_mask=event_missing, need_weights=False)
        memory, hidden = self.memory(torch.cat((state, board.reshape(b, t, -1),
                                                history.reshape(b, t, -1)), -1), hidden)
        joint = torch.cat((memory[:, :, None].expand(-1, -1, 8, -1), deck), -1)
        tile_logits = self.tile(joint)
        if self.spatial is not None:
            entity = batch["entities"].reshape(b * t, 32, 10)
            token = torch.cat((batch["entities"], self.embed(batch["entity_cards"])), -1)
            local = self.spatial(token.reshape(b * t, 32, 42), entity[..., :2],
                                 entity[..., 7] * entity[..., 8],
                                 joint.reshape(b * t, 8, -1))
            tile_logits = tile_logits + local.reshape(b, t, 8, 576)
        scores = hierarchical_log_probs(self.gate(memory), self.slot(joint).squeeze(-1),
                                         tile_logits, batch["legal"])
        outcomes = self.outcome(memory)
        value = (outcomes.softmax(-1) * self.outcome_support).sum(-1)
        if auxiliary:
            return scores, value, hidden, {"outcome_logits": outcomes, "memory": memory}
        return scores, value, hidden

    def predict_next(self, memory, actions, deck):
        slots = ((actions - 2).clamp_min(0) // 576).clamp_max(7)
        ids = deck.gather(-1, slots[..., None]).squeeze(-1)
        card = self.embed(ids) * (actions >= 2)[..., None]
        tile = (actions - 2).clamp_min(0) % 576
        position = torch.stack(((tile % 18) / 17, (tile // 18) / 31, (actions >= 2).float()), -1)
        return self.future_board(memory + self.action_encoder(torch.cat((card, position), -1))).sigmoid()
