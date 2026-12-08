"""Bounded replay/board reranking and observational shadow comparisons."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from itertools import chain
import math
import threading
import time

import numpy as np
import torch

from royale import store
from royale.competitive_policy import BoardLivePolicy
from royale.live_policy import AllDeckPreview, decode, visible_mask
from royale.multideck_data import ACTION_SCHEMA, N_ACTIONS
from royale.multideck_learning import checkpoint_path, choose
from royale.simulator import DECK, RULES_HASH

SCHEMA = "replay-board-bounded-rerank-v1"


@dataclass(frozen=True)
class Config:
    board_weight: float = .25
    max_log_adjustment: float = 2.
    replay_cards: int = 3
    tiles_per_model: int = 4

    def validate(self):
        if (type(self.board_weight) not in (int, float) or not math.isfinite(self.board_weight)
                or not 0 <= self.board_weight <= 1
                or type(self.max_log_adjustment) not in (int, float)
                or not math.isfinite(self.max_log_adjustment) or not 0 < self.max_log_adjustment <= 5
                or type(self.replay_cards) is not int or not 1 <= self.replay_cards <= 4
                or type(self.tiles_per_model) is not int or not 1 <= self.tiles_per_model <= 16):
            raise ValueError("Invalid combined-policy reranking settings")


def logsum(values):
    return float(np.logaddexp.reduce(values))


def normalize(values):
    return values - logsum(values)


def top(values, ids, count):
    return ids[np.argsort(-values[ids], kind="stable")[:count]]


def selected(scores):
    return int(choose(torch.from_numpy(scores.astype(np.float32))[None])[0])


def rerank(replay, board, mask, config):
    """Condition gate/card/tile separately; never compare raw WAIT with a single tile."""
    config.validate()
    mask = np.asarray(mask)
    if mask.shape != (N_ACTIONS,) or mask.dtype != bool or not mask[0] or mask[1]:
        raise ValueError("Combined policy requires the starter WAIT/play action mask")
    replay, board = np.asarray(replay, dtype=np.float64), np.asarray(board, dtype=np.float64)
    if any(v.shape != mask.shape or not np.isfinite(v[mask]).all() for v in (replay, board)):
        raise ValueError("Nonfinite or misaligned component scores")
    replay, board = np.where(mask, replay, -np.inf), np.where(mask, board, -np.inf)
    if not mask[2:].any():
        scores = np.full(N_ACTIONS, -np.inf, dtype=np.float32)
        scores[0] = 0
        return scores, [0]
    if config.board_weight == 0:
        return replay.astype(np.float32), sorted({0, selected(replay)})

    def adjust(prior, preference):
        # The board expert can change a log-score gap by at most weight * cap.
        return normalize(prior + config.board_weight * np.clip(
            preference - preference.max(), -config.max_log_adjustment, 0))

    rplays, bplays = replay[2:].reshape(8, 576), board[2:].reshape(8, 576)
    rslots, bslots = np.logaddexp.reduce(rplays, axis=1), np.logaddexp.reduce(bplays, axis=1)
    available = np.flatnonzero(mask[2:].reshape(8, 576).any(1))
    cards = np.union1d(top(rslots, available, config.replay_cards), top(bslots, available, 1))
    gate = adjust(np.array([replay[0], logsum(rslots)]), np.array([board[0], logsum(bslots)]))
    slots = adjust(rslots[cards], bslots[cards])
    scores = np.full(N_ACTIONS, -np.inf, dtype=np.float64)
    scores[0] = gate[0]
    candidates = [0]
    for index, card in enumerate(cards):
        legal = np.flatnonzero(mask[2 + card * 576:2 + (card + 1) * 576])
        tiles = np.union1d(top(rplays[card], legal, config.tiles_per_model),
                           top(bplays[card], legal, config.tiles_per_model))
        placement = adjust(rplays[card, tiles], bplays[card, tiles])
        ids = 2 + card * 576 + tiles
        scores[ids] = gate[1] + slots[index] + placement
        candidates.extend(ids.tolist())
    return scores.astype(np.float32), candidates


def bundle_path(reference):
    path = store.contained(store.WORKSPACE / "combined-policies", reference.removeprefix("combined/"))
    if path.name != "policy.json":
        raise ValueError("Select a combined ID/policy.json bundle")
    return path


def component_paths(replay_reference, board_reference):
    replay = checkpoint_path(replay_reference)
    board = store.contained(store.WORKSPACE / "competitive-runs", board_reference)
    if board.name != "best.pt":
        raise ValueError("Select the board model's best.pt checkpoint")
    return replay, board


def check_components(manifest):
    paths = component_paths(manifest["replay"], manifest["board"])
    for name, path in zip(("replay", "board"), paths):
        if (store.read_json(path.parent / "run.json", {}).get("status") != "completed"
                or not path.exists() or store.sha256(path) != manifest[name + "_sha256"]):
            raise ValueError("Combined component must be completed and match its pinned checksum: " + name)


def create_bundle(replay, board, *, mode="shadow", config=None):
    if mode not in ("shadow", "combined"):
        raise ValueError("Choose shadow or combined mode")
    config = config or Config()
    config.validate()
    replay, board = replay.removeprefix("all/"), board.removeprefix("competitive/")
    replay_path, board_path = component_paths(replay, board)
    manifest = {"id": store.identifier("combined-" + mode), "schema": SCHEMA,
                "created_at": store.utc(), "mode": mode, "config": asdict(config),
                "replay": replay, "board": board, "replay_sha256": store.sha256(replay_path),
                "board_sha256": store.sha256(board_path), "rules_hash": RULES_HASH,
                "action_schema": ACTION_SCHEMA, "deck": list(DECK),
                "live_compatible": False, "live_promoted": False,
                "note": "Fixed bounded reranker, not a learned/calibrated win-probability ensemble"}
    check_components(manifest)
    # Verify the artifacts are loadable, not merely files with matching hashes.
    r, b = AllDeckPreview(replay), BoardLivePolicy(board)
    if not b.any_deck and not set(DECK) <= r.vocabulary.keys():
        raise ValueError("Replay model lacks the board policy's starter cards")
    manifest.update(deck_scope="catalog" if b.any_deck else "starter",
                    deck=None if b.any_deck else list(DECK), board_rules_hash=b.metadata["rules_hash"])
    del r, b
    path = bundle_path(manifest["id"] + "/policy.json")
    store.atomic_json(path, manifest)
    store.atomic_json(path.with_suffix(".sha256.json"), {"sha256": store.sha256(path)})
    return {"reference": "combined/" + manifest["id"] + "/policy.json", **manifest}


def load_bundle(reference):
    path = bundle_path(reference)
    integrity = store.read_json(path.with_suffix(".sha256.json"), {})
    if not path.exists() or store.sha256(path) != integrity.get("sha256"):
        raise ValueError("Combined bundle integrity failure")
    manifest = store.read_json(path)
    if (manifest.get("schema") != SCHEMA or manifest.get("rules_hash") != RULES_HASH
            or manifest.get("action_schema") != ACTION_SCHEMA
            or manifest.get("deck_scope", "starter") not in ("starter", "catalog")
            or manifest.get("deck") != (None if manifest.get("deck_scope") == "catalog" else list(DECK))
            or manifest.get("mode") not in ("shadow", "combined")
            or manifest.get("live_compatible") is not False):
        raise ValueError("Combined bundle schema, deck or rules mismatch")
    Config(**manifest["config"]).validate()
    check_components(manifest)
    return manifest


class CombinedPolicy:
    """Two frozen experts, one proposed action; shadow never replaces the baseline action."""
    live_compatible = False

    def __init__(self, reference):
        self.metadata = load_bundle(reference)
        self.run_id = self.metadata["id"]
        self.mode = self.metadata["mode"]
        self.config = Config(**self.metadata["config"])
        self.replay = AllDeckPreview(self.metadata["replay"])
        self.board = BoardLivePolicy(self.metadata["board"])
        if self.board.any_deck != (self.metadata.get("deck_scope") == "catalog"):
            raise ValueError("Combined bundle deck scope does not match its board model")
        self.vocabulary = self.board.metadata["vocabulary"] if self.board.any_deck else self.replay.vocabulary
        self.lock = threading.RLock()
        self.reset()

    def parameters(self):
        return chain(self.replay.parameters(), self.board.parameters())

    def validate_profile(self, profile):
        self.board.validate_profile(profile)
        if not self.board.any_deck:
            self.replay.validate_profile(profile)
        if not self.board.any_deck and getattr(profile, "ability_card", None):
            raise ValueError("Combined policy has no trained ability support")

    def reset(self):
        with self.lock:
            self.board.reset()
            self.frames = self.disagreements = self.overrides = self.fallbacks = 0
            self.last_key = self.cached = None
            self.cached_mask = None

    @torch.inference_mode()
    def predict(self, observation, profile):
        with self.lock:
            self.validate_profile(profile)
            deck = sorted(profile.deck)
            start = time.perf_counter()
            mask = visible_mask(observation, profile)
            mask[1] = False
            clock = observation.get("clock") or {}
            elapsed, frame = clock.get("elapsed"), observation.get("frame_id")
            ready = (observation.get("valid") and observation.get("battle")
                     and observation.get("board_ready") and clock.get("valid")
                     and type(frame) is int and isinstance(elapsed, (int, float))
                     and math.isfinite(elapsed) and elapsed >= 0)
            if not ready:
                self.board.reset()
                self.last_key = self.cached = None
                return {"action_id": 0, "action": "WAIT", "card": None, "tile": None,
                        "policy": SCHEMA, "execution_permitted": False, "candidates": [],
                        "reason": "Combined policy waiting for readable board, hand and clock",
                        "combination": {"mode": self.mode, "fallback": "unreadable_observation"}}
            key = (frame, elapsed, tuple(deck), tuple(profile.levels.get(c, 0) for c in deck))
            if self.last_key == key and self.cached is not None:
                # A caller cannot reuse an earlier proposal after its legal mask changed.
                if np.array_equal(mask, self.cached_mask):
                    return copy.deepcopy(self.cached)
                self.board.reset()
                self.last_key = self.cached = None
            if self.last_key and (frame < self.last_key[0] or elapsed < self.last_key[1]
                                  or elapsed - self.last_key[1] > 5 or key[2:] != self.last_key[2:]):
                self.reset()
            missing = sorted(set(deck) - self.replay.vocabulary.keys())
            if missing:
                board = self.board.predict(observation, profile)
                proposal = {k: board[k] for k in ("action_id", "action", "card", "tile")}
                chosen = proposal["action_id"] if self.mode == "combined" else 0
                if not mask[chosen]:
                    chosen = 0
                card, tile = decode(chosen, deck)
                reason = "Replay vocabulary missing " + ", ".join(missing)
                self.frames += 1
                self.fallbacks += 1
                self.cached = {
                    "action_id": chosen, "action": f"{card} {list(tile)}" if card else "WAIT",
                    "card": card, "tile": list(tile) if tile else None, "policy": SCHEMA,
                    "execution_permitted": False, "candidates": board.get("candidates", []),
                    "reason": reason + ("; board-only fallback" if self.mode == "combined" else "; shadow waits"),
                    "combination": {"mode": self.mode, "replay": None, "baseline": None,
                                    "board": proposal, "combined": proposal, "fallback": reason,
                                    "frames": self.frames, "fallbacks": self.fallbacks,
                                    "would_override_baseline": False}}
                self.last_key, self.cached_mask = key, mask.copy()
                return copy.deepcopy(self.cached)
            replay_scores = self.replay.action_scores(observation, profile)
            baseline = self.replay.decision_from_scores(replay_scores, observation, profile)
            replay_action = selected(np.where(mask, replay_scores, -np.inf))
            fallback, board_action, candidates = None, None, []
            try:
                # The combination uses neural board scores, not the optional simulator planner.
                board_profile = copy.copy(profile)
                board_profile.planning_budget_ms = 0
                board_scores = self.board.action_scores(observation, board_profile)
                if board_scores is None:
                    raise ValueError("Board model has no current scores")
                scores, ids = rerank(replay_scores, board_scores, mask, self.config)
                combined_action = selected(scores)
                board_action = selected(np.where(mask, board_scores, -np.inf))
                for action in ids:
                    card, tile = decode(action, deck)
                    candidates.append({"action_id": action, "card": card, "tile": list(tile) if tile else None,
                                       "action": f"{card} {list(tile)}" if card else "WAIT",
                                       "score": float(scores[action]),
                                       "replay_log_score": float(replay_scores[action]),
                                       "board_log_score": float(board_scores[action])})
                candidates.sort(key=lambda c: (c["action_id"] != combined_action, -c["score"]))
            except (ValueError, RuntimeError) as exc:
                self.board.reset()
                combined_action = baseline["action_id"]
                fallback = str(exc)
            chosen = baseline["action_id"] if self.mode == "shadow" else combined_action
            if not mask[chosen]:
                chosen = 0
                fallback = "Final action failed current legality check"
            card, tile = decode(chosen, deck)
            self.frames += 1
            self.disagreements += board_action is not None and board_action != replay_action
            self.overrides += combined_action != baseline["action_id"]
            self.fallbacks += fallback is not None

            def proposal(action):
                if action is None:
                    return None
                c, t = decode(action, deck)
                return {"action_id": action, "card": c, "tile": list(t) if t else None,
                        "action": f"{c} {list(t)}" if c else "WAIT"}

            report = {
                "mode": self.mode, "replay": proposal(replay_action), "board": proposal(board_action),
                "baseline": proposal(baseline["action_id"]), "combined": proposal(combined_action),
                "baseline_policy": baseline["policy"], "fallback": fallback,
                "would_override_baseline": combined_action != baseline["action_id"],
                "board_weight": self.config.board_weight,
                "max_log_adjustment_per_level": self.config.board_weight * self.config.max_log_adjustment,
                "frames": self.frames, "expert_disagreements": self.disagreements,
                "candidate_overrides": self.overrides, "fallbacks": self.fallbacks,
                "replay_checkpoint": self.metadata["replay"], "board_checkpoint": self.metadata["board"],
            }
            self.cached = {
                "action_id": chosen, "action": f"{card} {list(tile)}" if card else "WAIT",
                "card": card, "tile": list(tile) if tile else None,
                "candidates": candidates[:8], "combination": report, "policy": SCHEMA,
                "execution_permitted": False,
                "reason": (f"SHADOW: baseline retained; combined suggests {proposal(combined_action)['action']}"
                           if self.mode == "shadow" else "Replay proposals + bounded board reranking"),
                "input_limitations": ["experimental combination; no verified live win-rate gain",
                                      "catalog-wide synthetic tactics; special mechanics unverified"
                                      if self.board.any_deck else
                                      "starter deck only; board expert trained on approximate simulation",
                                      "reranking weights are fixed configuration, not calibrated confidence"],
                "inference_ms": (time.perf_counter() - start) * 1000}
            if fallback:
                self.cached["reason"] += "; fallback: " + fallback
            self.last_key = key
            self.cached_mask = mask.copy()
            return copy.deepcopy(self.cached)
