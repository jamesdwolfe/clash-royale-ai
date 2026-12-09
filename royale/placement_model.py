"""Placement-only board attention. It cannot select a card, spend elixir, or schedule input."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from royale import store
from royale.board_state import TOWERS, encode_board
from royale.cards import CARDS, base_card
from royale.positioning import GRID, choose_tile

SCHEMA = "board-placement-ranker-v1"
BOARD_V2_SCHEMA = "board-placement-ranker-v2"
VOCABULARY = {"<pad>": 0, "<unknown>": 1, **{c: i + 2 for i, c in enumerate(sorted(CARDS))}}


def category(card):
    from royale.positioning import RANGED
    spec = CARDS[card]
    if spec.kind == "spell":
        return "spell_impact"
    if spec.kind == "building":
        return "building_pull"
    if base_card(card) in RANGED:
        return "ranged_protection"
    return "lane_pressure" if spec.win_condition else "melee_interception"


def features(observation, profile, card, anchor=None, *, extended=False):
    from royale.positioning import point
    visible = [e for e in observation.get("entities", []) if e.get("visible")]
    teams = ("own", "enemy", "unknown") if extended else ("own", "enemy")
    if any(point(e, 0.) is None or e.get("team") not in teams for e in visible):
        raise ValueError("Unreadable visible entity in placement input")
    observed = {**observation, "entities": [
        {**e, "card": e.get("card") or e.get("unit")} for e in visible]}
    encoded = encode_board(observed, profile, VOCABULARY)
    if extended:
        extra = np.zeros((32, 6), dtype=np.float32)
        ordered = sorted(observed["entities"], key=lambda e: (
            e.get("team") == "enemy" and e["tile"][1] >= 18, e.get("confidence", 0)), reverse=True)[:32]
        for i, entity in enumerate(ordered):
            samples = entity.get("motion_samples", 0)
            motion_known = isinstance(samples, (int, float)) and samples >= 2 and "velocity" in entity
            if not motion_known:
                encoded["entities"][i, 5:7] = 0.
            age = entity.get("track_age_seconds")
            age_known = isinstance(age, (int, float)) and np.isfinite(age) and age >= 0
            extra[i] = [motion_known, "position_uncertainty_tiles" in entity,
                        min(age / 60, 1.) if age_known else 0., age_known,
                        entity.get("team") in ("own", "enemy"), entity.get("card") in VOCABULARY]
        encoded["entities"] = np.concatenate((encoded["entities"], extra), -1)
    context = np.zeros(26, dtype=np.float32)
    if anchor is not None:
        if np.asarray(anchor).shape != (2,) or not np.isfinite(anchor).all():
            raise ValueError("Invalid placement anchor feature")
        context[:3] = [anchor[0] / 17, anchor[1] / 31, 1]
    age, delay = observation.get("observation_age_seconds"), observation.get("input_delay_seconds")
    if age is not None and delay is not None:
        context[3:6] = [age / 2, delay / 2, 1]
    for i, name in enumerate(TOWERS):
        tower = (observation.get("towers") or {}).get(name, {})
        if tower.get("valid") and tower.get("hp") is not None:
            context[6 + i * 2:8 + i * 2] = [tower["hp"] / 10000, 1]
    context[18:] = [profile.levels.get(c, 0) / 16 for c in sorted(profile.deck)]
    if not np.isfinite(context).all():
        raise ValueError("Nonfinite placement context")
    encoded.update(context=context, card=np.int64(VOCABULARY[card]),
                   deck=np.array([VOCABULARY[c] for c in sorted(profile.deck)], dtype=np.int64))
    return encoded


class PlacementRanker(nn.Module):
    def __init__(self, hidden=64, entity_features=10):
        super().__init__()
        if entity_features not in (10, 16):
            raise ValueError("Unknown placement entity feature contract")
        self.embedding = nn.Embedding(len(VOCABULARY), 16, padding_idx=0)
        self.global_encoder = nn.Sequential(nn.Linear(32 + 26 + 8 * 16 + 16, hidden),
                                            nn.LayerNorm(hidden), nn.SiLU())
        self.entity_encoder = nn.Sequential(nn.Linear(entity_features + 16, hidden), nn.SiLU())
        self.tile_encoder = nn.Linear(4, hidden)
        self.attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(),
                                    nn.Linear(hidden, 1))
        xy = torch.tensor(GRID / [17, 31], dtype=torch.float32)
        self.register_buffer("tiles", torch.cat((xy, xy.square()), -1))

    def forward(self, batch):
        state = self.global_encoder(torch.cat((
            batch["board"], batch["context"], self.embedding(batch["deck"]).flatten(1),
            self.embedding(batch["card"])), -1))
        entities = self.entity_encoder(torch.cat((
            batch["entities"], self.embedding(batch["entity_cards"])), -1))
        # A null token makes attention well-defined on genuinely empty boards.
        entities = torch.cat((entities, torch.zeros_like(entities[:, :1])), 1)
        missing = batch["entities"][..., 8] == 0
        missing = torch.cat((missing, torch.zeros_like(missing[:, :1])), 1)
        query = state[:, None] + self.tile_encoder(self.tiles)[None]
        attended, _ = self.attention(query, entities, entities, key_padding_mask=missing,
                                     need_weights=False)
        return self.output(query + attended).squeeze(-1)


def proposal_for_card(trace, card):
    options = [p for p in trace["proposals"] if p["card"] == card and p.get("action_id") is not None
               and p.get("candidate_score") is not None]
    return max(options, key=lambda p: (p.get("priority", 0), p["candidate_score"])) if options else None


def rank_tile(card, observation, profile, legal, replay_scores, placement_scores, proposal, mode):
    """Use identical constraints offline/live; spells only choose already validated coverage sets."""
    diagnostics = {}
    if CARDS[card].kind != "spell":
        result = choose_tile(card, proposal["target"], legal, observation, replay_scores,
                             profile=profile, diagnostics=diagnostics,
                             placement_scores=placement_scores, mode=mode, **proposal["context"])
        return (result[0] if result else None), diagnostics
    from royale.spell_targeting import SPELL_RADII, impact_delay, spell_targets
    base = base_card(card)
    if (base not in SPELL_RADII or proposal.get("tower_finish")
            or proposal["reason"] == "Verified spell lethal"):
        return None, {"decline_reason": "spell_aim_preserved"}
    baseline = proposal["selected_tile"]
    original = spell_targets(observation.get("entities", []), [baseline[1] * 18 + baseline[0]],
                             delay=impact_delay(observation, profile, card, baseline),
                             radius=SPELL_RADII[base], minimum_targets=1, observation=observation)
    if not original:
        return None, {"decline_reason": "baseline_impact_unverifiable"}
    required = {id(e) for _, hits in original for e in hits}
    aims = GRID[legal]
    options = spell_targets(observation.get("entities", []), legal,
                            delay=impact_delay(observation, profile, card, aims),
                            radius=SPELL_RADII[base], minimum_targets=len(required), observation=observation,
                            all_aims=True)
    indices = [y * 18 + x for (x, y), hits in options if required <= {id(e) for e in hits}]
    indices.append(baseline[1] * 18 + baseline[0])
    indices = np.intersect1d(indices, legal)
    scores = np.asarray(placement_scores)[indices].copy()
    if mode == "hybrid":
        scores -= .25 * np.linalg.norm(GRID[indices] - baseline, axis=1)
    if not np.isfinite(scores).any():
        return None, {"decline_reason": "no_finite_spell_score"}
    chosen = int(indices[np.argmax(scores)])
    return chosen, {"mode": mode, "allowed_tiles": len(indices),
                    "_eligible_tiles": indices.tolist(),
                    "constraint": "retain_every_baseline_predicted_target",
                    "selected_tile": [chosen % 18, chosen // 18]}


class PlacementPredictor:
    neural_board_features = True

    def __init__(self, reference):
        path = store.contained(store.WORKSPACE / "placement-runs", reference)
        if path.name != "best.pt":
            raise ValueError("Select an evaluated placement best.pt checkpoint")
        run = store.read_json(path.parent / "run.json", {})
        if run.get("status") != "completed" or store.sha256(path) != run.get("checkpoint_sha256"):
            raise ValueError("Placement checkpoint integrity or completion failure")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint.get("schema") not in (SCHEMA, BOARD_V2_SCHEMA) or checkpoint.get("vocabulary") != VOCABULARY
                or checkpoint.get("dataset_sha256") != run.get("dataset_sha256")):
            raise ValueError("Placement checkpoint input contract mismatch")
        self.extended = checkpoint["schema"] == BOARD_V2_SCHEMA
        self.model = PlacementRanker(checkpoint["hidden"], 16 if self.extended else 10).eval()
        self.model.load_state_dict(checkpoint["model"])
        self.supported = set(checkpoint["supported_cards"])
        self.deck = sorted(checkpoint["deck"])
        self.reference, self.digest = reference, run["checkpoint_sha256"]

    @torch.inference_mode()
    def scores(self, observation, profile, card, anchor):
        if sorted(profile.deck) != self.deck:
            raise ValueError("Placement checkpoint was trained for a different deck")
        if card not in self.supported:
            raise ValueError("Selected card has fewer than 20 reviewed training examples")
        x = features(observation, profile, card, anchor, extended=self.extended)
        return self.model({k: torch.as_tensor(v)[None] for k, v in x.items()})[0].numpy()


def load_placement_predictor(reference):
    path = store.contained(store.WORKSPACE / "placement-runs", reference)
    run = store.read_json(path.parent / "run.json", {})
    from royale.placement_specialist import SCHEMA as EVENT_SCHEMA, EventPlacementPredictor
    from royale.placement_long_training import SCHEMA as LONG_SCHEMA, LongPlacementPredictor
    if run.get("schema") not in (EVENT_SCHEMA, LONG_SCHEMA):
        return PlacementPredictor(reference)
    if (path.name != "best.pt" or run.get("status") != "completed"
            or store.sha256(path) != run.get("checkpoint_sha256")):
        raise ValueError("Placement specialist integrity or completion failure")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    predictor = LongPlacementPredictor if run["schema"] == LONG_SCHEMA else EventPlacementPredictor
    return predictor(reference, checkpoint, run)


def reposition(predictor, observation, profile, action, mask, replay_scores, trace, *, replay_context=None):
    """Called after card selection. A missing/uncertain prediction preserves the baseline."""
    mode = getattr(profile, "placement_mode", "baseline")
    report = {"mode": mode, "baseline_action": action, "applied": False}
    if mode == "baseline" or action < 2:
        return action, report
    slot, tile = divmod(action - 2, 576)
    card = sorted(profile.deck)[slot]
    proposal = proposal_for_card(trace, card)
    age = observation.get("observation_age_seconds")
    delay = observation.get("input_delay_seconds")
    if (predictor is None or proposal is None or not observation.get("board_ready")
            or not isinstance(age, (int, float)) or not 0 <= age <= .5
            or not isinstance(delay, (int, float)) or not 0 <= delay <= 2
            or not (observation.get("clock") or {}).get("valid")):
        return action, {**report, "fallback": "checkpoint_proposal_or_fresh_board_unavailable"}
    legal = np.flatnonzero(mask[2 + slot * 576:2 + (slot + 1) * 576])
    try:
        extra = {"replay_context": replay_context} if getattr(predictor, "uses_replay_context", False) else {}
        scores = predictor.scores(observation, profile, card, proposal.get("preferred_tile"), **extra)
        if scores.shape != (576,) or not np.isfinite(scores).all():
            raise ValueError("Invalid placement logits")
        candidate, details = rank_tile(card, observation, profile, legal,
                                       replay_scores[2 + slot * 576:2 + (slot + 1) * 576],
                                       scores, proposal, "hybrid" if mode == "shadow" else mode)
    except (ValueError, KeyError, TypeError) as exc:
        return action, {**report, "fallback": str(exc)}
    from royale.placement_diagnostics import top_tiles
    eligible = details.pop("_eligible_tiles", [])
    report.update(checkpoint=predictor.reference, checkpoint_sha256=predictor.digest,
                  neural_board_features=getattr(predictor, "neural_board_features", True),
                  supervision="ultimate_replay_placements" if extra else "reviewed_board_frames",
                  model_top_tiles=top_tiles(scores, mask[2 + slot * 576:2 + (slot + 1) * 576]),
                  constraints=details)
    if candidate is None:
        return action, {**report, "fallback": details.get("decline_reason", "no_safe_tile")}
    report["proposed_tile"] = [candidate % 18, candidate // 18]
    # A broad distribution is not evidence for moving a trusted baseline.
    if not eligible:
        return action, {**report, "fallback": "eligible_tile_distribution_unavailable"}
    logp = scores[eligible] - np.max(scores[eligible])
    probability = np.exp(logp) / np.exp(logp).sum()
    entropy = float(-(probability * np.log(np.maximum(probability, 1e-30))).sum())
    report["normalized_entropy"] = entropy / max(1., np.log(len(eligible)))
    if report["normalized_entropy"] > getattr(profile, "placement_max_entropy", .98):
        return action, {**report, "fallback": "uncertain_placement_distribution"}
    report["applied"] = mode != "shadow" and candidate != tile
    return (action if mode == "shadow" else 2 + slot * 576 + candidate), report
