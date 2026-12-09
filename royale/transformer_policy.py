"""Causal event Transformer and observed next-card-play timing labels."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from royale.multideck_data import ACTION_SCHEMA, batch_arrays

SCHEMA = "all-deck-causal-transformer-v1"
HISTORY = 64
AGE_SECONDS = 180.
DELAY_BOUNDS = (0., .25, .5, 1., 2., 3., 5., 8., 12., 20., 30.)
DELAY_CENTERS = (0., .125, .375, .75, 1.5, 2.5, 4., 6.5, 10., 16., 25., 30.)


def timing_labels(data, ids):
    """No later own card play means censored, not an invented WAIT duration."""
    if "_timing_seconds" not in data:
        rows = data["rows"]
        n = len(rows)
        future = np.minimum.accumulate(
            np.where(rows[:, 4] >= 2, np.arange(n), n)[::-1])[::-1]
        target = rows[np.minimum(future, n - 1)]
        known = (future < n) & (target[:, :2] == rows[:, :2]).all(-1)
        seconds = np.where(known, (target[:, 2] - rows[:, 2]) / 20., 0).astype(np.float32)
        if (seconds < 0).any():
            raise ValueError("Timing labels require ordered, whole-perspective trajectories")
        data["_timing_seconds"], data["_timing_known"] = seconds, known
    seconds, known = data["_timing_seconds"][ids], data["_timing_known"][ids]
    return {"delay_seconds": seconds, "delay_known": known,
            "delay_bin": np.searchsorted(DELAY_BOUNDS, seconds, side="left").astype(np.int64)}


def transformer_batch(data, ids, with_next=False):
    arrays = batch_arrays(data, ids, with_next, history_length=HISTORY, age_seconds=AGE_SECONDS)
    arrays["position_known"] = arrays["history"][..., 5].copy()
    arrays.update(timing_labels(data, ids))
    return arrays


class CausalBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.attention_out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(width * 4, width))

    def forward(self, tokens, allowed):
        batch, length, width = tokens.shape
        q, k, v = self.qkv(self.attention_norm(tokens)).reshape(
            batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed,
            dropout_p=self.dropout if self.training else 0.)
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        tokens = tokens + F.dropout(self.attention_out(attended), self.dropout, self.training)
        return tokens + F.dropout(self.ff(self.ff_norm(tokens)), self.dropout, self.training)


class EventTransformer(nn.Module):
    def __init__(self, vocabulary_size, hidden=256, layers=4, heads=8, dropout=.1,
                 timing_head=False, history_length=HISTORY):
        super().__init__()
        if (heads < 1 or hidden % heads or not 1 <= layers <= 8
                or history_length != HISTORY or not 0 <= dropout < 1):
            raise ValueError("Invalid causal Transformer architecture")
        self.history_length, self.age_seconds = history_length, AGE_SECONDS
        self.cards = nn.Embedding(vocabulary_size, 32, padding_idx=0)
        self.deck_projection = nn.Linear(33, hidden)
        self.event_projection = nn.Linear(40, hidden)
        self.clock_projection = nn.Linear(1, hidden)
        self.event_positions = nn.Parameter(torch.empty(history_length, hidden))
        self.decision = nn.Parameter(torch.empty(1, 1, hidden))
        nn.init.normal_(self.event_positions, std=.02)
        nn.init.normal_(self.decision, std=.02)
        self.blocks = nn.ModuleList([CausalBlock(hidden, heads, dropout) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(hidden)
        self.gate = nn.Linear(hidden, 3)
        self.slot = nn.Sequential(nn.Linear(hidden + 32, 128), nn.SiLU(), nn.Linear(128, 1))
        self.tile = nn.Sequential(nn.Linear(hidden + 32, 128), nn.SiLU(), nn.Linear(128, 576))
        self.timing = nn.Linear(hidden, len(DELAY_CENTERS)) if timing_head else None

    def encode(self, batch):
        events = batch["history"]
        if events.shape[1:] != (self.history_length, 7):
            raise ValueError("Transformer requires exactly 64 events with seven features")
        valid = events[..., -1].bool()
        event_cards = self.cards(batch["cards"].masked_fill(~valid, 0))
        known = batch.get("position_known", events[..., 5])
        features = torch.cat((event_cards, events, known[..., None]), -1)
        features = features.masked_fill(~valid[..., None], 0.)
        event_tokens = self.event_projection(features) + self.event_positions
        deck = self.cards(batch["deck"])
        deck_tokens = self.deck_projection(torch.cat((deck, batch["levels"][..., None]), -1))
        tokens = torch.cat((self.clock_projection(batch["clock"])[:, None], deck_tokens,
                            event_tokens, self.decision.expand(len(events), -1, -1)), 1)
        key_valid = torch.cat((torch.ones(len(events), 9, dtype=torch.bool, device=events.device),
                               valid, torch.ones(len(events), 1, dtype=torch.bool, device=events.device)), 1)
        causal = torch.ones(tokens.shape[1], tokens.shape[1], dtype=torch.bool,
                            device=tokens.device).tril()
        # An always-visible clock token prevents all-masked softmax rows at the opening.
        allowed = causal[None, None] & key_valid[:, None, None, :]
        for block in self.blocks:
            tokens = block(tokens, allowed)
        return self.final_norm(tokens), deck

    def forward(self, batch, *, return_placement_context=False):
        tokens, deck = self.encode(batch)
        state = tokens[:, -1]
        joint = torch.cat((state[:, None].expand(-1, 8, -1), deck), -1)
        gate = self.gate(state).float().log_softmax(-1)
        slot = self.slot(joint).squeeze(-1).float().log_softmax(-1)
        tile = self.tile(joint).float().log_softmax(-1)
        plays = gate[:, 2, None, None] + slot[..., None] + tile
        auxiliary = {"delay_logits": self.timing(state).float()} if self.timing is not None else {}
        if return_placement_context:
            auxiliary.update(placement_state=state.detach(), placement_deck=deck.detach(),
                             placement_tile_logp=tile.detach())
        return torch.cat((gate[:, :2], plays.flatten(1)), -1), auxiliary


def timing_loss(auxiliary, batch):
    known = batch["delay_known"].bool()
    if "delay_logits" not in auxiliary:
        return batch["clock"].sum() * 0.
    logits = auxiliary["delay_logits"]
    return (F.cross_entropy(logits[known], batch["delay_bin"][known])
            if known.any() else logits.sum() * 0.)


def model_from_checkpoint(checkpoint):
    if checkpoint.get("schema") != SCHEMA or checkpoint.get("action_schema") != ACTION_SCHEMA:
        raise ValueError("Incompatible Transformer checkpoint")
    config = checkpoint["config"]
    if (config.get("history_length") != HISTORY or config.get("age_seconds") != AGE_SECONDS
            or checkpoint.get("delay_bounds") != list(DELAY_BOUNDS)):
        raise ValueError("Transformer event/timing contract mismatch")
    model = EventTransformer(len(checkpoint["vocabulary"]), **{k: config[k] for k in (
        "hidden", "layers", "heads", "dropout", "timing_head", "history_length")})
    model.load_state_dict(checkpoint["model"])
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite Transformer checkpoint")
    return model
