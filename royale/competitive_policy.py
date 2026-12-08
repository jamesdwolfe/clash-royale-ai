"""Versioned board-policy features and recurrent, research-only live inference."""
from __future__ import annotations

import copy
import math
import threading
import time

import numpy as np
import torch

from royale import store
from royale.archetypes import ARCHETYPES
from royale.board_learning import BoardPolicy
from royale.competitive_model import CompetitivePolicy
from royale.board_state import TOWERS, encode_board
from royale.live_policy import decode, visible_mask
from royale.multideck_learning import choose
from royale.simulator import CARDS, DECK, RULES_HASH, VOCABULARY
from royale.spell_targeting import with_live_timing

SCHEMA = "competitive-board-v4"
SPATIAL_SCHEMA = "competitive-board-v5-spatial"
V3_SCHEMA = "competitive-board-v3"
LEGACY_SCHEMA = "competitive-board-v2"
CONTEXT = 80
HISTORY = 16


def features(observation, profile, *, legacy=False, any_deck=False):
    if any_deck:
        from royale.anydeck_model import VOCABULARY as vocabulary
        from royale.cards import validate_deck
        deck = sorted(validate_deck(profile.deck))
    else:
        vocabulary, deck = VOCABULARY, list(DECK)
    if not any_deck and sorted(profile.deck) != list(DECK):
        raise ValueError("Competitive board policy currently supports the starter action deck")
    observation = copy.deepcopy(observation)
    if not legacy:
        clock = observation.get("clock") or {}
        now = clock.get("elapsed") if clock.get("valid") else None
        observation["events"] = [e for e in observation.get("events", [])
                                 if isinstance(now, (int, float)) and math.isfinite(now)
                                 and isinstance(e.get("time"), (int, float)) and math.isfinite(e["time"])
                                 and 0 <= e["time"] <= now and e.get("side") in ("own", "enemy")]
    resource = observation.get("elixir")
    if resource is not None and math.isfinite(resource):
        observation["elixir"] = math.floor(resource)
    result = encode_board(observation, profile, vocabulary)
    context = np.zeros(64 if legacy else CONTEXT, np.float32)
    for i, name in enumerate(TOWERS):
        tower = (observation.get("towers") or {}).get(name, {})
        if tower.get("valid") and tower.get("hp") is not None:
            context[i * 2:i * 2 + 2] = [np.clip(tower["hp"] / 5000, 0, 10), 1]
    belief = observation.get("opponent_belief") or {}
    if belief.get("source") == "public_evidence_estimate":
        elixir = belief.get("elixir", {})
        estimate = belief.get("elixir_estimate") or {}
        context[12:16] = [elixir.get("lower", 0) / 10, elixir.get("upper", 10) / 10,
                          estimate.get("mean", (elixir.get("lower", 0) + elixir.get("upper", 10)) / 2) / 10,
                          bool(belief.get("events_complete"))]
        for i, card in enumerate(deck):
            entry = belief.get("cards", {}).get(card)
            if entry:
                context[16 + i] = 1
                context[24 + i] = min(4, entry.get("observed_plays_since", 0)) / 4
                context[32 + i] = bool(entry.get("cycle_known"))
    for i, card in enumerate(deck):
        context[40 + i] = observation.get("next_card") == card
        context[48 + i] = getattr(profile, "levels", {}).get(card, 0) / 20
    clock = observation.get("clock") or {}
    context[56:60] = [clock.get("phase") == "overtime", clock.get("valid", False),
                      min(64, len(observation.get("events", []))) / 64,
                      min(64, len(observation.get("entities", []))) / 64]
    # Recent public action counts supplement recurrent memory; no future events enter.
    now = clock.get("elapsed") if clock.get("valid") else None
    if now is not None:
        for event in observation.get("events", []):
            when = event.get("time")
            if when is not None and 0 <= now - when <= 8:
                context[60 if event.get("side") == "own" else 61] += 1 / 8
    context[62] = bool(observation.get("board_ready"))
    context[63] = len(observation.get("entities", [])) > 32
    if not legacy:
        archetype = belief.get("archetype") or {}
        probabilities = archetype.get("probabilities") or {}
        context[64:70] = [probabilities.get(name, 0) for name in ARCHETYPES]
        context[70] = (belief.get("elixir_estimate") or {}).get("standard_deviation", 0) / 5
        context[71] = archetype.get("unknown", 1)
        context[72] = bool(belief.get("events_complete"))
        context[73] = min(8, len(belief.get("cards", {}))) / 8
        entities = [e for e in observation.get("entities", []) if e.get("visible")]
        context[74] = sum(e.get("health_fraction") is None for e in entities) / max(1, len(entities))
        context[75] = sum(e.get("position_uncertainty_tiles", 0) > 1 for e in entities) / max(1, len(entities))
        context[78] = sum(e.get("team") == "enemy" and e["tile"][1] >= 18 for e in entities) / max(1, len(entities))
        context[79] = min(1, len(entities) / 32)
        cards, events = np.zeros(HISTORY, np.int64), np.zeros((HISTORY, 8), np.float32)
        causal = sorted((e for e in observation.get("events", [])
                         if now is not None and isinstance(e.get("time"), (int, float))
                         and math.isfinite(e["time"]) and 0 <= e["time"] <= now
                         and e.get("side") in ("own", "enemy")), key=lambda e: e["time"])[-HISTORY:]
        for i, event in enumerate(causal, HISTORY - len(causal)):
            tile = event.get("tile")
            known = (isinstance(tile, (list, tuple)) and len(tile) == 2
                     and all(isinstance(v, (int, float)) and math.isfinite(v) for v in tile))
            cards[i] = vocabulary.get(event.get("card"), vocabulary["<unknown>"])
            events[i] = [1 if event["side"] == "own" else -1, min(1, (now - event["time"]) / 60),
                         tile[0] / 17 if known else 0, tile[1] / 31 if known else 0,
                         known, event.get("estimated", False), event.get("kind") == "play", 1]
        for i, side in enumerate(("own", "enemy")):
            recent = [e["time"] for e in causal if e["side"] == side]
            context[76 + i] = min(1, (now - max(recent)) / 30) if recent else 1
        result.update(event_cards=cards, events=events)
    if not np.isfinite(context).all():
        raise ValueError("Nonfinite competitive features")
    result.update(context=context, deck=np.array([vocabulary[c] for c in deck], np.int64),
                  legal=visible_mask(observation, profile))
    if not observation.get("board_ready"):
        result["legal"][:] = False
        result["legal"][0] = True
    result["legal"][1] = False
    return result


def tensor_sequence(rows, device="cpu"):
    return {k: torch.as_tensor(np.stack([r[k] for r in rows]), device=device)[None]
            for k in rows[0]}


def make_model(hidden=128, *, legacy=False, schema=None):
    from royale.anydeck_model import SCHEMA as ANYDECK_SCHEMA, AnyDeckPolicy
    schema = schema or (LEGACY_SCHEMA if legacy else SCHEMA)
    if schema == ANYDECK_SCHEMA:
        return AnyDeckPolicy(hidden)
    if schema == LEGACY_SCHEMA:
        return BoardPolicy(hidden=hidden, context_features=64)
    if schema not in (SCHEMA, V3_SCHEMA, SPATIAL_SCHEMA):
        raise ValueError("Unsupported competitive model schema")
    return CompetitivePolicy(hidden, CONTEXT, state_dependent_cards=schema != V3_SCHEMA,
                             spatial_placement=schema == SPATIAL_SCHEMA)


def load_model(reference, device="cpu"):
    directory = store.contained(store.WORKSPACE / "competitive-runs", reference.removesuffix("/best.pt"))
    metadata = store.read_json(directory / "run.json", {})
    path = directory / "best.pt"
    integrity = store.read_json(directory / "best.sha256.json", {})
    if (metadata.get("status") != "completed" or not path.exists()
            or store.sha256(path) != integrity.get("sha256")):
        raise ValueError("Select a completed, integrity-checked competitive run")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    from royale.anydeck_model import (SCHEMA as ANYDECK_SCHEMA, VOCABULARY as ANYDECK_VOCABULARY,
                                      RULES_HASH as ANYDECK_RULES_HASH)
    general = checkpoint.get("schema") == ANYDECK_SCHEMA
    legacy = checkpoint.get("schema") == LEGACY_SCHEMA
    if (checkpoint.get("schema") not in (SCHEMA, V3_SCHEMA, LEGACY_SCHEMA, SPATIAL_SCHEMA, ANYDECK_SCHEMA)
            or checkpoint.get("rules_hash") != (ANYDECK_RULES_HASH if general else RULES_HASH)
            or checkpoint.get("vocabulary") != (ANYDECK_VOCABULARY if general else VOCABULARY)
            or checkpoint.get("context_features") != (64 if legacy else CONTEXT)
            or checkpoint.get("live_compatible") is not False):
        raise ValueError("Competitive checkpoint schema or rules mismatch")
    model = make_model(checkpoint["hidden"], schema=checkpoint["schema"]).to(device)
    model.load_state_dict(checkpoint["model"])
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite competitive checkpoint")
    return model.eval(), checkpoint


class BoardLivePolicy:
    """Explicit research route. Loading never certifies strength or arms input."""
    live_compatible = False

    def __init__(self, reference):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.network, self.metadata = load_model(reference)
        from royale.anydeck_model import SCHEMA as ANYDECK_SCHEMA
        self.any_deck = self.metadata["schema"] == ANYDECK_SCHEMA
        self.run_id, self.step = reference.split("/")[0], self.metadata["step"]
        self.lock = threading.RLock()
        self.reset()

    def parameters(self):
        return self.network.parameters()

    def validate_profile(self, profile):
        if self.any_deck:
            from royale.cards import validate_deck
            validate_deck(profile.deck)
            if (set(profile.deck) - self.metadata["vocabulary"].keys()
                    or any(type(profile.costs.get(c)) is not int or not 0 <= profile.costs[c] <= 10
                           for c in profile.deck)):
                raise ValueError("Any-deck model needs known catalog identities and configured costs")
            return
        if sorted(profile.deck) != list(DECK) or any(profile.costs[c] != CARDS[c].cost for c in DECK):
            raise ValueError("Board checkpoint requires the supported starter deck and matching costs")

    def reset(self):
        with self.lock:
            self.hidden, self.last_frame, self.last_time, self.cached = None, None, None, None
            self.cached_scores = None
            self.profile_key = None

    def action_scores(self, observation, profile):
        """Share the same recurrent step/cache as predict; do not advance a frame twice."""
        with self.lock:
            self.predict(observation, profile)
            return None if self.cached_scores is None else self.cached_scores.copy()

    @torch.inference_mode()
    def predict(self, observation, profile):
        with self.lock:
            self.validate_profile(profile)
            deck = sorted(profile.deck)
            profile_key = (tuple(deck), tuple(profile.costs[c] for c in deck),
                           tuple(profile.levels.get(c, 0) for c in deck))
            if self.profile_key is not None and profile_key != self.profile_key:
                self.reset()
            frame = observation.get("frame_id")
            clock = observation.get("clock") or {}
            elapsed = clock.get("elapsed") if clock.get("valid") else None
            if (not observation.get("board_ready") or frame is None or elapsed is None):
                self.reset()
                return {"action_id": 0, "action": "WAIT", "card": None, "tile": None,
                        "reason": "Board or clock unavailable", "execution_permitted": False, "candidates": []}
            if self.last_frame == frame and self.last_time == elapsed and self.cached:
                return copy.deepcopy(self.cached)
            if (self.last_frame is not None and frame < self.last_frame
                    or self.last_time is not None and (elapsed < self.last_time or elapsed - self.last_time > 5)):
                self.reset()
            started = time.perf_counter()
            row = features(observation, profile, legacy=self.metadata["schema"] == LEGACY_SCHEMA,
                           any_deck=self.any_deck)
            distribution = None
            if self.metadata["schema"] != LEGACY_SCHEMA:
                scores, value, self.hidden, auxiliary = self.network(tensor_sequence([row]), self.hidden, auxiliary=True)
                distribution = auxiliary["outcome_logits"][0, 0].softmax(-1).tolist()
            else:
                scores, value, self.hidden = self.network(tensor_sequence([row]), self.hidden)
            selected = int(choose(scores[:, 0])[0])
            if not row["legal"][selected]:
                selected = 0
            planning = None
            if self.any_deck and getattr(profile, "planning_budget_ms", 0):
                planning = {"skipped": "No verified full-catalog simulator"}
            elif getattr(profile, "planning_budget_ms", 0):
                from royale.planning import plan, search_worthwhile
                if search_worthwhile(observation):
                    selected, planning = plan(with_live_timing(observation), profile,
                                              row["legal"], scores[0, 0].cpu().numpy(),
                                              budget_ms=profile.planning_budget_ms, seed=frame)
                else:
                    planning = {"skipped": "No immediate tactical pressure", "evaluated": 0}
            card, tile = decode(selected, deck)
            ranked = scores[0, 0].cpu().numpy()
            self.cached_scores = ranked.copy()
            top = np.flatnonzero(row["legal"])
            top = top[np.argsort(ranked[top])[-5:][::-1]]
            self.cached = {"action_id": selected, "action": f"{card} {list(tile)}" if card else "WAIT",
                           "card": card, "tile": list(tile) if tile else None,
                           "candidates": [{"action_id": int(a), "score": float(ranked[a])} for a in top],
                           "value_estimate": None if self.any_deck else float(value[0, 0]),
                           "policy": self.metadata["schema"],
                           "return_distribution": None if self.any_deck else distribution,
                           "opponent_archetype": (observation.get("opponent_belief") or {}).get("archetype"),
                           "planning": planning,
                           "checkpoint_step": self.step, "execution_permitted": False,
                           "inference_ms": (time.perf_counter() - started) * 1000,
                           "input_limitations": ["research-only; value is not a calibrated live win probability",
                                                "synthetic tactical supervision; special mechanics unverified"
                                                if self.any_deck else "synthetic dynamics and starter action deck"]}
            self.last_frame, self.last_time = frame, elapsed
            self.profile_key = profile_key
            return copy.deepcopy(self.cached)
