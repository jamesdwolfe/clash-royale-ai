"""Experimental all-deck inference using only visible live state."""
from __future__ import annotations

import math
import numpy as np
import torch

from royale.cards import CARDS, CHAMPIONS, base_card, deployment_rule, play_details, validate_deck
from royale.multideck_data import HISTORY, N_ACTIONS
from royale.multideck_learning import choose, load_checkpoint
from royale.board_tracking import board_coverage
from royale.spell_targeting import spell_forecast, with_live_timing
from royale.vision import critical_ready


def decode(action, deck):
    if action == 0:
        return None, None
    if action == 1:
        return "<ability>", None
    slot, tile = divmod(action - 2, 576)
    if not 0 <= slot < 8:
        raise ValueError("Invalid general-deck action")
    return deck[slot], (tile % 18, tile // 18)


def _deployment_rule(profile, card):
    return deployment_rule(profile, card)


def _clock_tensor(observation):
    clock = observation.get("clock") or {}
    elapsed = clock.get("elapsed")
    if clock.get("valid") and elapsed is not None and math.isfinite(elapsed):
        return torch.tensor([[max(0., min(float(elapsed) / 360, 1.0))]], dtype=torch.float32)
    return torch.zeros((1, 1), dtype=torch.float32)


def _history_tensors(observation, vocabulary, *, history_length=HISTORY, age_seconds=60.,
                     strictly_before=False):
    cards = np.zeros((1, history_length), dtype=np.int64)
    history = np.zeros((1, history_length, 7), dtype=np.float32)
    positions = np.zeros((1, history_length), dtype=np.float32)
    clock = observation.get("clock") or {}
    elapsed = float(clock["elapsed"]) if clock.get("valid") and clock.get("elapsed") is not None else None
    events = sorted((e for e in (observation.get("events") or [])
                     if elapsed is not None and math.isfinite(elapsed)
                     and isinstance(e.get("time"), (int, float)) and math.isfinite(e["time"])
                     and 0 <= e["time"] <= elapsed and e.get("side") in ("own", "enemy")
                     and (not strictly_before or e["time"] < elapsed)),
                    key=lambda e: e["time"])[-history_length:]
    for i, event in enumerate(events, history_length - len(events)):
        card = event.get("card")
        kind = event.get("kind")
        side = event.get("side")
        tile = event.get("tile")
        token = "<ability>" if kind in ("ability", "generic_ability") and not card else card
        cards[0, i] = vocabulary.get(
            token or "<unknown>", vocabulary.get("<unknown>", 2))
        placed = kind == "play"
        position_known = (placed and isinstance(tile, (list, tuple)) and len(tile) == 2
                          and all(isinstance(v, (int, float)) and math.isfinite(v) for v in tile)
                          and 0 <= tile[0] <= 17 and 0 <= tile[1] <= 31
                          and event.get("position_known", True))
        positions[0, i] = position_known
        age = 0.
        if elapsed is not None and event.get("time") is not None and math.isfinite(float(event["time"])):
            age = max(0., min((elapsed - float(event["time"])) / age_seconds, 1.0))
        history[0, i] = [
            1.0 if side == "own" else 0.0,
            age,
            float(tile[0]) / 17 if position_known else 0.,
            float(tile[1]) / 31 if position_known else 0.,
            1.0 if kind in ("ability", "generic_ability") else 0.0,
            1.0 if placed else 0.0,
            1.0,
        ]
    return {"cards": torch.from_numpy(cards), "history": torch.from_numpy(history),
            "position_known": torch.from_numpy(positions)}


def visible_mask(observation, profile):
    mask = np.zeros(N_ACTIONS, dtype=bool)
    mask[0] = True
    hand, elixir = observation.get("hand", []), observation.get("elixir")
    if (not observation.get("valid") or not observation.get("battle")
            or len(hand) != 4 or len(set(hand)) != 4 or any(c not in profile.deck for c in hand)
            or elixir is None or not math.isfinite(elixir) or not 0 <= elixir <= 10
            or not critical_ready(observation)):
        return mask
    ability = observation.get("ability") or {}
    if (profile.ability_card and profile.ability_region and ability.get("known") and ability.get("ready")
            and ability.get("active_unit_observed") and ability.get("card") == profile.ability_card
            and ability.get("cost") == profile.ability_cost <= math.floor(elixir)):
        mask[1] = True
    for slot, card in enumerate(sorted(profile.deck)):
        details = play_details(observation, profile, card)
        if details is None:
            continue
        cost, rule, _ = details
        if (card not in hand or cost > math.floor(elixir)
                or rule not in ("home", "anywhere")):
            continue
        tiles = mask[2 + slot * 576:2 + (slot + 1) * 576].reshape(32, 18)
        if rule == "anywhere":
            tiles[:] = True
        elif rule == "home":
            tiles[18:31, 1:17] = True
            tiles[24:27, 2:5] = False
            tiles[24:27, 13:16] = False
            tiles[27:31, 7:11] = False
    return mask


def conditional_scores(log_prob, mask):
    """Condition card/tile choice on legality without silently changing the learned play gate."""
    scores = np.asarray(log_prob, dtype=np.float64).copy()
    if scores.shape != mask.shape or np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("Invalid policy scores")
    scores[~mask] = -np.inf
    legal = mask[2:] & np.isfinite(scores[2:])
    if legal.any():
        original = np.asarray(log_prob[2:], dtype=np.float64)
        top = original.max()
        play_mass = top + np.log(np.exp(original - top).sum())
        placements = scores[2:]
        top = placements[legal].max()
        legal_mass = top + np.log(np.exp(placements[legal] - top).sum())
        scores[2:] += play_mass - legal_mass
    return scores.astype(np.float32)


class AllDeckPreview:
    live_compatible = False

    def __init__(self, reference):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.network, self.metadata = load_checkpoint(reference, "cpu")
        self.reference = reference
        self.vocabulary = self.metadata["vocabulary"]
        self.run_id = reference.split("/")[0]
        self.step = self.metadata["step"]
        self.network.eval()
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)

    def parameters(self):
        return self.network.parameters()

    def validate_profile(self, profile):
        validate_deck(profile.deck)
        missing = set(profile.deck) - self.vocabulary.keys()
        if missing:
            raise ValueError("Cards absent from model vocabulary: " + ", ".join(sorted(missing)))
        reference = getattr(profile, "placement_checkpoint", None)
        if (getattr(profile, "placement_mode", "baseline") != "baseline"
                and reference != getattr(self, "_placement_reference", None)):
            from royale.placement_model import load_placement_predictor
            self._placement_reference, self.placement_predictor = reference, None
            self.placement_load_error = None
            try:
                predictor = load_placement_predictor(reference)
                if getattr(predictor, "uses_replay_context", False):
                    from royale import store
                    from royale.multideck_learning import checkpoint_path
                    if (self.metadata.get("schema") != "all-deck-causal-transformer-v1"
                            or predictor.parent_reference != "all/" + self.reference
                            or store.sha256(checkpoint_path(self.reference)) != predictor.parent_hash):
                        raise ValueError("Placement specialist does not match the active replay checkpoint")
                    self._replay_digest = predictor.parent_hash
                self.placement_predictor = predictor
            except (ValueError, OSError, RuntimeError, KeyError) as exc:
                self.placement_load_error = str(exc)

    def inputs(self, profile, observation=None):
        self.validate_profile(profile)
        deck = sorted(profile.deck)
        observation = observation or {}
        metadata = getattr(self, "metadata", {})
        config = metadata.get("config", {})
        history = _history_tensors(
            observation, self.vocabulary, history_length=config.get("history_length", HISTORY),
            age_seconds=config.get("age_seconds", 60.),
            strictly_before=metadata.get("schema") == "all-deck-causal-transformer-v1")
        return {
            "deck": torch.tensor([[self.vocabulary[c] for c in deck]], dtype=torch.long),
            "levels": torch.tensor([[profile.levels.get(c, 0) / 16 for c in deck]], dtype=torch.float32),
            "cards": history["cards"],
            "history": history["history"],
            "position_known": history["position_known"],
            "clock": _clock_tensor(observation),
        }

    @torch.inference_mode()
    def action_scores(self, observation, profile):
        inputs = self.inputs(profile, observation)
        self._placement_context = None
        use_context = (getattr(profile, "placement_mode", "baseline") != "baseline"
                       and getattr(getattr(self, "placement_predictor", None), "uses_replay_context", False))
        log_prob, auxiliary = self.network(inputs, return_placement_context=True) if use_context else self.network(inputs)
        if use_context:
            self._placement_context = {"observation": observation, "parent_sha256": self._replay_digest,
                                       "state": auxiliary["placement_state"],
                                       "deck": auxiliary["placement_deck"],
                                       "tile_logp": auxiliary["placement_tile_logp"]}
        mask = visible_mask(observation, profile)
        return conditional_scores(log_prob[0].cpu().numpy(), mask)

    def predict(self, observation, profile):
        return self.decision_from_scores(self.action_scores(observation, profile), observation, profile)

    def decision_from_scores(self, scores, observation, profile):
        from royale.placement_diagnostics import finish_trace, start_trace
        deck = sorted(profile.deck)
        mask = visible_mask(observation, profile)
        placement_trace = start_trace(deck, scores, mask)
        selected = int(choose(torch.from_numpy(scores).unsqueeze(0))[0])
        assisted = profile.policy_strategy == "board_assisted"
        placement_trace["selector"] = "board_assisted" if assisted else "replay"
        timed_observation = with_live_timing(observation)
        tactical_candidates, reason = None, None
        if assisted:
            from royale.board_tactics import select
            selected, reason, tactical_candidates = select(
                timed_observation, profile, mask, scores, diagnostics=placement_trace)
            if getattr(profile, "placement_mode", "baseline") != "baseline":
                from royale.placement_model import reposition
                context = getattr(self, "_placement_context", None)
                context = ({**context, "observation": timed_observation}
                           if context and context["observation"] is observation else None)
                selected, placement_trace["ranker"] = reposition(
                    getattr(self, "placement_predictor", None), timed_observation, profile,
                    selected, mask, scores, placement_trace, replay_context=context)
                if getattr(self, "placement_load_error", None):
                    placement_trace["ranker"]["load_error"] = self.placement_load_error
        if selected == 1:
            ability = observation.get("ability") or {}
            card, tile = ability.get("card"), None
        else:
            card, tile = decode(selected, deck)

        def label(action):
            if action == 0:
                return "WAIT"
            if action == 1:
                ability = observation.get("ability") or {}
                return (f"ABILITY {ability['card']}" if ability.get("card") else "ABILITY")
            identity, position = decode(action, deck)
            return f"{identity} [{position[0]}, {position[1]}]"
        placement_safety, rejected_action = None, None
        if (selected >= 2 and getattr(profile, "positioning_strategy", "legacy") == "threat_aware"):
            from royale.positioning import RANGED, ranged_placement_check
            if base_card(card) in RANGED:
                placement_safety = ranged_placement_check(card, tile, with_live_timing(observation), profile)
                if not placement_safety["allowed"]:
                    rejected_action = label(selected)
                    selected, card, tile = 0, None, None
                    reason = "Unsafe ranged placement rejected: " + placement_safety["reason"]
        top = np.argsort(scores)[-5:][::-1]
        limitations = []
        if not (observation.get("clock") or {}).get("valid"):
            limitations.append("clock unavailable")
        if not observation.get("events"):
            limitations.append("event tracking unavailable")
        if not (observation.get("entities") or observation.get("towers")):
            limitations.append("unit and tower state unavailable")
        limitations.append("board-aware live execution unvalidated")
        if assisted:
            limitations.append("board tactics are engineered, not learned board-action supervision")
        if any(c.endswith("-hero") or base_card(c) in CHAMPIONS for c in deck):
            limitations.append("abilities require a calibrated button and verified active unit; no blind ability taps")
        if any(CARDS[c].form == "ev1" for c in deck):
            limitations.append("evolution deck slot is configured; active evolution cycle is not inferred")
        coverage = observation.get("board_coverage") or board_coverage(observation)
        finish_trace(placement_trace, card, tile, reason)
        ranker_used = bool(placement_trace.get("ranker", {}).get("model_top_tiles"))
        neural_board_used = ranker_used and placement_trace["ranker"].get("neural_board_features", False)
        return {
            "action_id": selected, "action": label(selected), "card": card,
            "tile": list(tile) if tile else None,
            "candidates": ([{**candidate, "action": label(candidate["action_id"])}
                            for candidate in tactical_candidates] if tactical_candidates is not None else
                           [{"action": label(int(i)), "score": float(scores[i])}
                            for i in top if np.isfinite(scores[i])]),
            "reason": reason,
            "input_limitations": limitations,
            "policy": "trained replay policy + engineered board assistance" if assisted
            else "all-deck experimental preview",
            "board_assistance": assisted, "checkpoint_step": self.step,
            "model_advice": placement_trace.get("model_advice"),
            "tower_finish": next((c.get("tower_finish") for c in tactical_candidates or []
                                  if c["action_id"] == selected), None),
            "tower_finish_strategy": getattr(profile, "tower_finish_strategy", "reviewed"),
            "positioning_strategy": getattr(profile, "positioning_strategy", "legacy"),
            "placement_mode": getattr(profile, "placement_mode", "baseline"),
            "tactical_strategy": getattr(profile, "tactical_strategy", "basic"),
            "tower_priority": getattr(profile, "tower_priority", False),
            "placement_safety": placement_safety, "rejected_action": rejected_action,
            "placement_trace": placement_trace,
            "board_input": {"consumer": "placement_ranker_and_tactics" if ranker_used else
                            "engineered_tactics" if assisted else "not_used_by_replay_network",
                            "neural_board_features": neural_board_used, "coverage": coverage,
                            "placement_only": ranker_used},
            "spell_forecast": spell_forecast(timed_observation, profile, card, tile) if card else None,
            "observation_schema": observation.get("schema", "visible-observation"),
            "execution_permitted": False,
        }
