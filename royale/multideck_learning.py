"""Deck-conditioned behavior cloning and conservative offline RL; never live-promoted."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from royale import store
from royale.learning import save_checkpoint
from royale.multideck_data import (ACTION_SCHEMA, HISTORY, N_ACTIONS, SCHEMA, batch_arrays,
                                   SOURCE_ORDER, dataset_dir, load_manifest, load_shard, root)
from royale.multideck_quality import demonstration_weights
from royale.sources import check_cancel
from royale.spatial import SpatialPlacement


class DeckPolicy(nn.Module):
    """Shared card embeddings and placement head transfer across arbitrary eight-card decks."""
    def __init__(self, vocabulary_size, hidden=256, spatial_placement=False):
        super().__init__()
        self.cards = nn.Embedding(vocabulary_size, 32, padding_idx=0)
        self.encoder = nn.Sequential(
            nn.Linear(8 * 32 + 8 + 1 + HISTORY * (32 + 7), hidden), nn.LayerNorm(hidden),
            nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.gate = nn.Linear(hidden, 3)
        self.slot = nn.Sequential(nn.Linear(hidden + 32, 128), nn.SiLU(), nn.Linear(128, 1))
        self.tile = nn.Sequential(nn.Linear(hidden + 32, 128), nn.SiLU(), nn.Linear(128, 576))
        self.q = nn.Linear(hidden, N_ACTIONS)
        self.spatial = SpatialPlacement(39, hidden + 32) if spatial_placement else None

    def forward(self, batch):
        deck = self.cards(batch["deck"])
        history = self.cards(batch["cards"]) * batch["history"][:, :, -1:]
        features = torch.cat((deck.flatten(1), batch["levels"], batch["clock"],
                              torch.cat((history, batch["history"]), -1).flatten(1)), -1)
        state = self.encoder(features)
        joint = torch.cat((state[:, None, :].expand(-1, 8, -1), deck), -1)
        gate = self.gate(state).log_softmax(-1)
        slot = self.slot(joint).squeeze(-1).log_softmax(-1)
        tile_logits = self.tile(joint)
        if self.spatial is not None:
            events = batch["history"]
            weights = (events[..., 5] * events[..., 6] * torch.exp(-4 * events[..., 1])
                       * batch.get("position_known", torch.ones_like(events[..., 5])))
            tile_logits = tile_logits + self.spatial(
                torch.cat((history, events), -1), events[..., 2:4], weights, joint)
        tile = tile_logits.log_softmax(-1)
        plays = gate[:, 2, None, None] + slot[:, :, None] + tile
        return torch.cat((gate[:, :2], plays.flatten(1)), -1), self.q(state)


@torch.no_grad()
def widen_policy(model, hidden, noise=.001, seed=42):
    """Replicate hidden units while preserving predictions, then break replica symmetry."""
    original = model.encoder[0].out_features
    if model.spatial is not None:
        raise ValueError("Widen the base policy before adding spatial placement")
    if (type(hidden) is not int or hidden not in (64, 128, 256, 512)
            or hidden <= original or hidden % original
            or not math.isfinite(noise) or not 0 <= noise <= .01):
        raise ValueError("Widening requires a larger supported multiple and bounded noise")
    factor = hidden // original
    device = model.cards.weight.device
    widened = DeckPolicy(model.cards.num_embeddings, hidden).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)

    def inputs(weight):
        result = weight.repeat(1, factor) / factor
        if noise:
            perturbation = torch.randn((weight.shape[0], factor, original),
                                       generator=generator, device=device, dtype=weight.dtype)
            # Replica inputs are identical, so zero-sum outgoing noise preserves the function.
            perturbation -= perturbation.mean(1, keepdim=True)
            result += noise * perturbation.flatten(1)
        return result

    state = {}
    for name, value in model.state_dict().items():
        if name in ("encoder.0.weight", "encoder.0.bias", "encoder.1.weight",
                    "encoder.1.bias", "encoder.3.bias"):
            state[name] = value.repeat((factor,) + (1,) * (value.ndim - 1))
        elif name == "encoder.3.weight":
            state[name] = inputs(value.repeat(factor, 1))
        elif name in ("gate.weight", "q.weight"):
            state[name] = inputs(value)
        elif name in ("slot.0.weight", "tile.0.weight"):
            state[name] = torch.cat((inputs(value[:, :original]), value[:, original:]), dim=1)
        else:
            state[name] = value.clone()
    widened.load_state_dict(state)
    return widened.train(model.training)


def add_spatial_placement(model):
    upgraded = DeckPolicy(model.cards.num_embeddings, model.encoder[0].out_features, True)
    upgraded.to(model.cards.weight.device)
    state = upgraded.state_dict()
    state.update(model.state_dict())
    upgraded.load_state_dict(state)
    return upgraded.train(model.training)


def imitation_losses(log_prob, actions, card_loss_weight=0., tile_smoothing=0.):
    """Optional local tile regularization leaves card identity, WAIT and ability targets intact."""
    losses = F.nll_loss(log_prob, actions, reduction="none")
    plays = actions >= 2
    if tile_smoothing:
        tile = (actions - 2).clamp_min(0) % 576
        x, y = tile % 18, tile // 18
        valid = torch.stack((y > 0, x > 0, x < 17, y < 31), dim=1)
        neighbors = actions[:, None] + actions.new_tensor([-18, -1, 1, 18])
        neighborhood = log_prob.gather(1, neighbors.clamp(0, N_ACTIONS - 1))
        local_loss = -neighborhood.masked_fill(~valid, 0).sum(1) / valid.sum(1)
        losses = torch.where(plays, (1 - tile_smoothing) * losses + tile_smoothing * local_loss, losses)
    if card_loss_weight:
        slots = (actions - 2).clamp_min(0) // 576
        slot_log_prob = log_prob[:, 2:].reshape(-1, 8, 576).logsumexp(-1)
        slot_log_prob = slot_log_prob - slot_log_prob.logsumexp(-1, keepdim=True)
        losses = losses - card_loss_weight * plays * slot_log_prob.gather(1, slots[:, None]).squeeze(1)
    return losses


@torch.no_grad()
def update_ema(average, model, decay):
    for averaged, current in zip(average.parameters(), model.parameters()):
        averaged.lerp_(current, 1 - decay)


def choose(log_prob):
    placements = log_prob[:, 2:].reshape(-1, 8, 576)
    slot = placements.logsumexp(-1).argmax(-1)
    tiles = placements[torch.arange(len(slot), device=slot.device), slot].argmax(-1)
    gate = torch.stack((log_prob[:, 0], log_prob[:, 1], log_prob[:, 2:].logsumexp(-1)), -1).argmax(-1)
    return torch.where(gate == 2, 2 + slot * 576 + tiles, gate)


def tensors(arrays, device):
    return {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}


def mirror_batch(arrays, selected):
    """Reflect current/next visible placements and targets together; leave padding unchanged."""
    result = {k: v.copy() for k, v in arrays.items()}
    for key in ("history", "next_history"):
        if key in result:
            history = result[key]
            placed = selected[:, None] & (history[:, :, 5] > 0) & (history[:, :, 6] > 0)
            history[:, :, 2] = np.where(placed, 1 - history[:, :, 2], history[:, :, 2])
    actions = result["action"]
    plays = selected & (actions >= 2)
    tile = (actions[plays] - 2) % 576
    actions[plays] += 17 - 2 * (tile % 18)
    return result


def learning_rate_at(config, step):
    if config.lr_schedule == "constant":
        return config.learning_rate
    warmup = min(config.warmup_steps, max(0, config.steps - 1))
    if step <= warmup:
        return config.learning_rate * step / warmup
    fraction = (step - warmup - 1) / max(1, config.steps - warmup - 1)
    return config.learning_rate * (.1 + .9 * .5 * (1 + math.cos(math.pi * fraction)))


class CorpusSampler:
    """Visit every training shard, giving small final shards proportionally fewer steps."""
    def __init__(self, directory, shards, seed, block_steps=32, *, batch_builder=batch_arrays):
        self.directory, self.shards = directory, shards
        self.batch_builder = batch_builder
        self.rng = np.random.default_rng(seed)
        self.block_steps = block_steps
        self.max_rows = max(s["rows"] for s in shards)
        self.schedule = []
        self.current = None
        self.data = None
        self.visited = set()
        for s in shards:
            if store.sha256(directory / s["file"]) != s["sha256"]:
                raise ValueError("Training shard integrity failure")
            if "quality_file" in s and store.sha256(directory / s["quality_file"]) != s["quality_sha256"]:
                raise ValueError("Training quality metadata integrity failure")

    def batch(self, size, with_next):
        if not self.schedule:
            self.schedule = [int(i) for i in self.rng.permutation(len(self.shards))
                             for _ in range(max(1, round(self.block_steps * self.shards[i]["rows"]
                                                       / self.max_rows)))]
            self.schedule.reverse()
        index = self.schedule.pop()
        if index != self.current:
            self.data = load_shard(self.directory, self.shards[index], verify=False)
            labels = self.data["rows"][:, 4]
            self.waits = np.flatnonzero(labels == 0)
            self.plays = np.flatnonzero(labels > 0)
            self.current = index
            self.visited.add(index)
        if len(self.waits) and len(self.plays):
            def sample(pool, count):
                weights = self.data.get("sampling_weight")
                probabilities = None
                if weights is not None:
                    weights = weights[pool].astype(np.float64)
                    if not np.isfinite(weights).all() or (weights <= 0).any():
                        raise ValueError("Invalid focused-corpus sampling weights")
                    probabilities = weights / weights.sum()
                return self.rng.choice(pool, count, p=probabilities)
            ids = np.concatenate((sample(self.waits, size // 2),
                                  sample(self.plays, size - size // 2)))
        else:
            ids = self.rng.integers(0, len(self.data["rows"]), size=size)
        return self.batch_builder(self.data, ids, with_next)


def evaluation_data(directory, shards, limit, seed, *, batch_builder=batch_arrays):
    """A fixed row-proportional sample across every shard, chosen independently of model scores."""
    total = sum(s["rows"] for s in shards)
    limit = min(limit, total)
    quotas = np.array([s["rows"] / total * limit for s in shards])
    sizes = np.floor(quotas).astype(int)
    for i in np.argsort(-(quotas - sizes))[:limit - sizes.sum()]:
        sizes[i] += 1
    rng = np.random.default_rng(seed)
    parts = {}
    sources = []
    digest = hashlib.sha256()
    for shard, size in zip(shards, sizes):
        if not size:
            continue
        data = load_shard(directory, shard)
        ids = np.sort(rng.choice(len(data["rows"]), int(size), replace=False))
        digest.update(shard["sha256"].encode())
        digest.update(ids.astype("<i8").tobytes())
        for key, value in batch_builder(data, ids, with_next=False).items():
            parts.setdefault(key, []).append(value)
        sources.extend(data["sources"][data["rows"][ids, 0]].tolist())
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    arrays["source"] = np.asarray(sources, dtype=np.int64)
    return arrays, {
        "population_rows": total, "evaluated_rows": limit, "sample_seed": seed,
        "sample_hash": digest.hexdigest(), "full_split": limit == total,
        "source_rows": {SOURCE_ORDER[s]: sources.count(s) for s in set(sources)},
    }


def summarize(labels, predicted):
    actual_class = np.minimum(labels, 2)
    predicted_class = np.minimum(predicted, 2)
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (actual_class, predicted_class), 1)
    plays = labels >= 2
    pred_play = predicted >= 2
    correct_card = plays & pred_play & ((labels - 2) // 576 == (predicted - 2) // 576)
    true_tile, pred_tile = np.maximum(labels - 2, 0) % 576, np.maximum(predicted - 2, 0) % 576
    distance = np.hypot(true_tile % 18 - pred_tile % 18, true_tile // 18 - pred_tile // 18)
    return {
        "decisions": len(labels), "exact_accuracy": float(np.mean(labels == predicted)),
        "play_precision": float((plays & pred_play).sum() / max(1, pred_play.sum())),
        "play_recall": float((plays & pred_play).sum() / max(1, plays.sum())),
        "card_accuracy_on_plays": float(correct_card.sum() / max(1, plays.sum())),
        "tile_distance_given_correct_card": float(distance[correct_card].mean()) if correct_card.any() else None,
        "ability_recall": float(confusion[1, 1] / max(1, confusion[1].sum())),
        "wait_fraction": float(np.mean(labels == 0)), "predicted_play_fraction": float(pred_play.mean()),
        "class_order": ["wait", "generic_ability", "play"], "class_confusion": confusion.tolist(),
        "macro_f1": float(np.mean([2 * confusion[i, i] / max(1, confusion[i].sum() + confusion[:, i].sum())
                                  for i in range(3)])),
        "illegal_action_rate": None, "win_rate": None,
    }


def balanced_loss(losses, labels, weights=None):
    weights = np.ones(len(labels)) if weights is None else weights
    return float(np.mean([np.average(losses[mask], weights=weights[mask])
                          for mask in (labels == 0, labels > 0) if mask.any()]))


@torch.inference_mode()
def score(model, arrays, device, batch_size=512, winner_weight=1.5, expert_weight=3.0):
    model.eval()
    predictions, losses, play_probabilities, true_card_tiles, top_cards = [], [], [], [], []
    for start in range(0, len(arrays["action"]), batch_size):
        batch = tensors({k: v[start:start + batch_size] for k, v in arrays.items()}, device)
        log_prob, _ = model(batch)
        predictions.append(choose(log_prob).cpu().numpy())
        losses.append(F.nll_loss(log_prob, batch["action"], reduction="none").cpu().numpy())
        placements = log_prob[:, 2:].reshape(-1, 8, 576)
        play_probabilities.append(placements.flatten(1).logsumexp(-1).exp().cpu().numpy())
        slots = ((batch["action"] - 2).clamp_min(0) // 576)
        true_card_tiles.append(placements[torch.arange(len(slots), device=log_prob.device),
                                          slots].argmax(-1).cpu().numpy())
        top_cards.append(placements.logsumexp(-1).topk(3, dim=-1).indices.cpu().numpy())
    labels = arrays["action"]
    losses = np.concatenate(losses)
    predictions = np.concatenate(predictions)
    result = summarize(labels, predictions)
    plays = labels >= 2
    probability = np.concatenate(play_probabilities)
    result["play_brier_score"] = float(np.mean((probability - plays) ** 2))
    if plays.any():
        target = (labels[plays] - 2) % 576
        predicted_tile = np.concatenate(true_card_tiles)[plays]
        error = np.hypot(target % 18 - predicted_tile % 18, target // 18 - predicted_tile // 18)
        result["placement"] = {
            "recorded_plays": int(plays.sum()),
            "true_card_tile_mean_error": float(error.mean()),
            "true_card_tile_p90_error": float(np.quantile(error, .9)),
            "true_card_within_1_tile": float(np.mean(error <= 1)),
            "true_card_within_2_tiles": float(np.mean(error <= 2)),
            "true_card_same_lane": float(np.mean((target % 18 < 9) == (predicted_tile % 18 < 9))),
            "card_top3_recall": float(np.mean(
                (np.concatenate(top_cards)[plays] == ((labels[plays] - 2) // 576)[:, None]).any(1))),
            "note": "Conditioned on the recorded card, not proof of correct card selection or wins.",
        }
    history = arrays.get("history")
    if history is not None:
        enemy = (history[..., 0] == 0) & (history[..., 5] > 0) & (history[..., 6] > 0)
        recent_enemy = (enemy & (history[..., 1] <= 5 / getattr(model, "age_seconds", 60.))).any(1)
        result["by_context"] = {}
        for name, mask in (("opponent_deployed_last_5s", recent_enemy),
                           ("no_recent_opponent_deployment", ~recent_enemy)):
            if mask.any():
                context = summarize(labels[mask], predictions[mask])
                context["balanced_cross_entropy"] = balanced_loss(losses[mask], labels[mask])
                result["by_context"][name] = context
    if "source" in arrays:
        result["by_source"] = {
            SOURCE_ORDER[int(s)]: summarize(labels[arrays["source"] == s], predictions[arrays["source"] == s])
            for s in np.unique(arrays["source"])
        }
    result["cross_entropy"] = float(losses.mean())
    result["balanced_cross_entropy"] = balanced_loss(losses, labels)
    if "perspective_outcome" in arrays:
        weights = demonstration_weights(arrays, winner_weight, expert_weight)
        result["quality_balanced_cross_entropy"] = balanced_loss(losses, labels, weights)
        outcomes, tiers = arrays["perspective_outcome"], arrays["quality_tier"]
        cohorts = {"winners": outcomes == 1,
                   "ultimate_champion_winners": (outcomes == 1) & (tiers == 3),
                   "royal_champion_winners": (outcomes == 1) & (tiers == 2),
                   "high_league_winners": (outcomes == 1) & (tiers >= 2),
                   "other_or_unknown": outcomes != 1}
        result["by_quality"] = {}
        for name, mask in cohorts.items():
            if mask.any():
                metrics = summarize(labels[mask], predictions[mask])
                metrics["balanced_cross_entropy"] = balanced_loss(losses[mask], labels[mask])
                result["by_quality"][name] = metrics
    return result


@dataclass
class Config:
    dataset_id: str
    algorithm: str = "bc"
    steps: int = 10000
    batch_size: int = 512
    hidden: int = 256
    learning_rate: float = 0.0003
    seed: int = 42
    device: str = "cuda:0"
    gamma: float = .997
    cql_weight: float = .05
    evaluation_rows: int = 20000
    evaluate_every: int = 1000
    initialize: str | None = None
    allow_parent_initialize: bool = False
    quality_weighting: bool = False
    winner_weight: float = 1.5
    expert_weight: float = 3.0
    mirror_probability: float = 0.0
    lr_schedule: str = "constant"
    warmup_steps: int = 200
    card_loss_weight: float = 0.0
    max_broad_regression: float = .02
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    allow_model_widening: bool = False
    widening_noise: float = .001
    ema_decay: float = 0.0
    tile_smoothing: float = 0.0
    spatial_placement: bool = False
    royal_dataset_id: str | None = None
    royal_fraction: float = 0.0
    validation_royal_fraction: float = 0.3

    def validate(self):
        if self.algorithm not in ("bc", "bc_cql") or self.device not in ("cpu", "cuda:0"):
            raise ValueError("Invalid algorithm or device")
        if not 1 <= self.steps <= 1000000 or not 8 <= self.batch_size <= 2048:
            raise ValueError("Invalid steps or batch size")
        if self.hidden not in (64, 128, 256, 512):
            raise ValueError("Invalid hidden size")
        if (not 0 < self.learning_rate <= .01 or not 0 < self.gamma <= 1
                or not math.isfinite(self.cql_weight) or not 0 <= self.cql_weight <= 10):
            raise ValueError("Invalid optimizer or RL hyperparameters")
        if not 1 <= self.evaluation_rows <= 1000000 or not 1 <= self.evaluate_every <= 100000:
            raise ValueError("Invalid evaluation settings")
        if not 1 <= self.winner_weight <= self.expert_weight <= 8:
            raise ValueError("Quality weights must satisfy 1 <= winner <= expert <= 8")
        if not 0 <= self.mirror_probability <= 1 or self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("Invalid augmentation or learning-rate schedule")
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps <= 100000:
            raise ValueError("Invalid warmup steps")
        if not 0 <= self.card_loss_weight <= 2 or not 0 <= self.max_broad_regression <= .2:
            raise ValueError("Invalid card loss weight or broad-validation guard")
        if (type(self.early_stopping_patience) is not int
                or not 0 <= self.early_stopping_patience <= 1000
                or not math.isfinite(self.early_stopping_min_delta)
                or self.early_stopping_min_delta < 0):
            raise ValueError("Invalid early-stopping settings")
        if (type(self.allow_model_widening) is not bool
                or not 0 <= self.widening_noise <= .01
                or not 0 <= self.ema_decay < 1 or not 0 <= self.tile_smoothing <= .25):
            raise ValueError("Invalid capacity or regularization settings")
        if self.ema_decay and self.algorithm != "bc":
            raise ValueError("EMA checkpoint selection currently requires behavior cloning")
        if type(self.spatial_placement) is not bool:
            raise ValueError("Invalid spatial placement setting")
        if (not math.isfinite(self.royal_fraction) or not 0 <= self.royal_fraction < 1
                or not math.isfinite(self.validation_royal_fraction)
                or not 0 < self.validation_royal_fraction < 1
                or (self.royal_fraction and not self.royal_dataset_id)):
            raise ValueError("Invalid league mixture settings")
        if self.royal_dataset_id:
            from royale.league_mixture import batch_counts
            batch_counts(self.batch_size, self.royal_fraction)
            if self.algorithm != "bc" or self.quality_weighting:
                raise ValueError("League mixture requires unweighted behavior cloning")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")


def checkpoint_path(reference):
    path = store.contained(root() / "runs", reference)
    if path.suffix != ".pt":
        raise ValueError("Select an all-deck .pt checkpoint")
    return path


def load_checkpoint(reference, device="cpu"):
    path = checkpoint_path(reference)
    integrity = store.read_json(path.with_suffix(".sha256.json"))
    if not integrity or store.sha256(path) != integrity["sha256"]:
        raise ValueError("All-deck checkpoint integrity failure")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") == "all-deck-causal-transformer-v1":
        from royale.transformer_policy import model_from_checkpoint
        return model_from_checkpoint(checkpoint).to(device).eval(), checkpoint
    if checkpoint.get("schema") != SCHEMA or checkpoint.get("action_schema") != ACTION_SCHEMA:
        raise ValueError("Incompatible all-deck checkpoint schema")
    model = DeckPolicy(len(checkpoint["vocabulary"]), checkpoint["config"]["hidden"],
                       checkpoint["config"].get("spatial_placement", False)).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint


def validate_initialization(config, manifest, parent):
    if parent.get("schema", SCHEMA) != SCHEMA:
        raise ValueError("Use the Transformer trainer for Transformer checkpoints")
    if parent["vocabulary"] != manifest["vocabulary"]:
        raise ValueError("Initialization vocabulary mismatch")
    if parent["config"].get("spatial_placement", False) and not config.spatial_placement:
        raise ValueError("Cannot discard a trained spatial placement adapter")
    parent_hidden = parent["config"]["hidden"]
    if parent_hidden != config.hidden and (
            not config.allow_model_widening or config.hidden <= parent_hidden or config.hidden % parent_hidden):
        raise ValueError("Initialization model-size mismatch")
    dataset_hash = store.sha256(dataset_dir(config.dataset_id) / "manifest.json")
    if parent["config"]["dataset_id"] == config.dataset_id:
        if parent["dataset_manifest_sha256"] != dataset_hash:
            raise ValueError("Initialization dataset changed after training")
        return
    lineage = manifest.get("parent_dataset") or {}
    audit = store.read_json(dataset_dir(config.dataset_id) / "lineage-audit.json", {})
    if (not config.allow_parent_initialize
            or lineage.get("id") != parent["config"]["dataset_id"]
            or lineage.get("sha256") != parent["dataset_manifest_sha256"]
            or not lineage.get("splits_verified") or audit.get("status") != "PASS"
            or audit.get("parent_manifest_sha256") != lineage.get("sha256")
            or store.sha256(dataset_dir(lineage["id"]) / "manifest.json") != lineage["sha256"]):
        raise ValueError("Initialization requires verified parent-dataset split lineage")


def train(config, progress=lambda **kw: None, cancel=None, heartbeat=None):
    config.validate()
    torch.set_num_threads(4)
    torch.manual_seed(config.seed)
    if config.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(.7, 0)
        torch.cuda.manual_seed_all(config.seed)
    manifest = load_manifest(config.dataset_id)
    directory = dataset_dir(config.dataset_id)
    royal_manifest = league_audit = None
    if config.royal_dataset_id:
        from royale.league_mixture import verify_pair
        if heartbeat:
            heartbeat(stage="league_audit", dataset_id=config.dataset_id,
                      royal_dataset_id=config.royal_dataset_id)
        royal_manifest = load_manifest(config.royal_dataset_id)
        league_audit = verify_pair(manifest, royal_manifest)
    if config.quality_weighting and not manifest.get("demonstration_quality"):
        raise ValueError("Quality weighting requires a quality-enriched all-deck dataset")
    model = DeckPolicy(len(manifest["vocabulary"]), config.hidden, config.spatial_placement).to(config.device)
    if config.initialize:
        model, parent = load_checkpoint(config.initialize, config.device)
        validate_initialization(config, manifest, parent)
        if config.hidden != parent["config"]["hidden"]:
            model = widen_policy(model, config.hidden, config.widening_noise, config.seed)
        if config.spatial_placement and model.spatial is None:
            model = add_spatial_placement(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    target = copy.deepcopy(model).eval()
    ema = copy.deepcopy(model).eval().requires_grad_(False) if config.ema_decay else None
    if royal_manifest is not None:
        from royale.league_mixture import LeagueSampler
        sampler = LeagueSampler(manifest, royal_manifest, config.seed, config.royal_fraction)
    else:
        sampler = CorpusSampler(directory, manifest["splits"]["train"]["shards"], config.seed)
    validation, validation_plan = evaluation_data(directory, manifest["splits"]["validation"]["shards"],
                                                   config.evaluation_rows, 8128)
    royal_validation = royal_validation_plan = None
    if royal_manifest is not None:
        royal_validation, royal_validation_plan = evaluation_data(
            dataset_dir(royal_manifest["id"]), royal_manifest["splits"]["validation"]["shards"],
            config.evaluation_rows, 8128)
    selection_metric = "quality_balanced_cross_entropy" if config.quality_weighting else "balanced_cross_entropy"
    if royal_manifest is not None:
        selection_metric = "league_balanced_cross_entropy"
    augmentation_rng = np.random.default_rng(config.seed + 1)
    run_dir = root() / "runs" / store.identifier("all-" + config.algorithm)
    run_dir.mkdir(parents=True)
    meta = {"id": run_dir.name, "status": "running", "created_at": store.utc(), "config": asdict(config),
            "schema": SCHEMA, "action_schema": ACTION_SCHEMA, "research_only": True, "live_compatible": False,
            "device_name": torch.cuda.get_device_name(0) if config.device.startswith("cuda") else "CPU",
            "selection_metric": selection_metric, "validation_plan": validation_plan,
            "sampling": "50% wait, 50% observed actions; all train shards visited cyclically",
            "quality_weighting": "bounded loss weighting; no rows removed or winner-only resampling"
            if config.quality_weighting else "disabled",
            "initialization": config.initialize or "random", "history": [],
            "dataset_manifest_sha256": store.sha256(directory / "manifest.json"),
            "dataset_selection": manifest.get("selection"),
            "spatial_inputs": "causal deployment positions, not current units" if config.spatial_placement else None,
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "best_weights": "raw",
            "capacity_transfer": (
                {"from_hidden": parent["config"]["hidden"], "to_hidden": config.hidden,
                 "method": "function-preserving replication with zero-sum outgoing noise",
                 "noise": config.widening_noise}
                if config.initialize and config.hidden != parent["config"]["hidden"] else None),
            "stopped_early": False, "stop_reason": None,
            "step": 0}
    if royal_manifest is not None:
        from royale.league_mixture import batch_counts
        counts = batch_counts(config.batch_size, config.royal_fraction)
        meta["league_mixture"] = {
            "audit": league_audit, "royal_validation_plan": royal_validation_plan,
            "training_counts_per_batch": {"ultimate": counts[0], "royal": counts[1]},
            "validation_weights": {"ultimate": 1 - config.validation_royal_fraction,
                                   "royal": config.validation_royal_fraction},
            "ultimate_validation_regression_limit": config.max_broad_regression,
        }
        meta["sampling"] = "Exact league counts per batch; 50% WAIT/actions within each league"
        if config.royal_fraction:
            meta["dataset_selection"] = {
                "processor": "league-winner-mixture-v1", "perspective_outcome": 1,
                "cohorts": [manifest["selection"], royal_manifest["selection"]],
                "royal_fraction": config.royal_fraction,
                "note": "Winning Ultimate and Royal targets; league/outcome are never policy inputs.",
            }
    store.atomic_json(run_dir / "run.json", meta)
    start = time.monotonic()
    best = float("inf")
    best_step = 0
    completed = 0
    broad_limit = float("inf")
    plateau_reference = float("inf")
    checks_without_improvement = 0

    def validation_score(network):
        metrics = score(network, validation, config.device, config.batch_size,
                        config.winner_weight, config.expert_weight)
        if royal_validation is not None:
            from royale.league_mixture import combine_validation
            metrics = combine_validation(
                metrics, score(network, royal_validation, config.device, config.batch_size),
                config.validation_royal_fraction)
        if not all(math.isfinite(metrics[k]) for k in (selection_metric, "balanced_cross_entropy")):
            raise ValueError("Nonfinite validation loss")
        return metrics

    def persist(is_best=False, selected_model=None):
        meta["early_stopping"] = {
            "patience": config.early_stopping_patience,
            "min_delta": config.early_stopping_min_delta,
            "checks_without_improvement": checks_without_improvement,
            "reference_loss": plateau_reference if math.isfinite(plateau_reference) else None,
        }
        checkpoint = {"model": model.state_dict(), "target": target.state_dict(),
                      "optimizer": optimizer.state_dict(), "config": asdict(config), "step": completed,
                      "schema": SCHEMA, "action_schema": ACTION_SCHEMA, "vocabulary": manifest["vocabulary"],
                      "dataset_manifest_sha256": meta["dataset_manifest_sha256"],
                      "dataset_selection": meta["dataset_selection"],
                      "source_manifest": manifest["sources"], "research_only": True, "live_compatible": False,
                      "best_loss": best, "history": meta["history"], "torch_rng": torch.get_rng_state(),
                      "sampler_rng": json.dumps(sampler.rng.bit_generator.state),
                      "augmentation_rng": json.dumps(augmentation_rng.bit_generator.state),
                      "selection_metric": selection_metric,
                      "league_mixture": meta.get("league_mixture"),
                      "league_sampler_state": sampler.state() if royal_manifest is not None else None,
                      "weights": "raw", "optimizer_model": "raw",
                      "ema": ema.state_dict() if ema is not None else None,
                      "capacity_transfer": meta["capacity_transfer"],
                      "early_stopping": meta["early_stopping"],
                      "cuda_rng": torch.cuda.get_rng_state_all() if config.device.startswith("cuda") else [],
                      "sampler_schedule": sampler.schedule}
        save_checkpoint(run_dir / "latest.pt", checkpoint)
        if is_best:
            best_checkpoint = {**checkpoint, "model": (model if selected_model is None else selected_model).state_dict(),
                               "weights": meta["best_weights"]}
            save_checkpoint(run_dir / "best.pt", best_checkpoint)
        meta.update(step=completed, elapsed_seconds=time.monotonic() - start, updated_at=store.utc(),
                    best_step=best_step, best_validation_loss=best if math.isfinite(best) else None,
                    sampled_decisions=completed * config.batch_size,
                    training_shards_visited=len(sampler.visited), training_shards=len(sampler.shards))
        store.atomic_json(run_dir / "run.json", meta)

    try:
        if config.initialize:
            metrics = validation_score(model)
            best = metrics[selection_metric]
            plateau_reference = best
            broad_limit = metrics["balanced_cross_entropy"] * (1 + config.max_broad_regression)
            meta["initial_validation"] = metrics
            meta["broad_validation_limit"] = broad_limit
            meta["history"].append({"step": 0, "validation": metrics})
            persist(True)
            if heartbeat:
                heartbeat(stage="initial_validation", run_id=run_dir.name, validation=metrics)
        for step in range(1, config.steps + 1):
            check_cancel(cancel)
            model.train()
            arrays = sampler.batch(config.batch_size, config.algorithm == "bc_cql")
            if config.mirror_probability:
                arrays = mirror_batch(arrays, augmentation_rng.random(config.batch_size) < config.mirror_probability)
            weights = (demonstration_weights(arrays, config.winner_weight, config.expert_weight)
                       if config.quality_weighting else np.ones(config.batch_size, dtype=np.float32))
            batch = tensors(arrays, config.device)
            quality_weights = torch.from_numpy(weights).to(config.device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_at(config, step)
            log_prob, q = model(batch)
            imitation = imitation_losses(log_prob, batch["action"], config.card_loss_weight,
                                         config.tile_smoothing)
            loss = (imitation * quality_weights).sum() / quality_weights.sum()
            td_loss = cql_loss = torch.zeros((), device=config.device)
            if config.algorithm == "bc_cql":
                valid = batch["reward_known"].bool()
                selected = q.gather(1, batch["action"][:, None]).squeeze(1)
                if valid.any():
                    with torch.no_grad():
                        nxt = {k[5:]: v for k, v in batch.items() if k.startswith("next_")}
                        next_policy, next_q = target(nxt)
                        expected = (next_policy.exp() * next_q).sum(-1)
                        target_q = batch["reward"] + config.gamma ** batch["dt"] * (1 - batch["done"]) * expected
                        baseline = (log_prob.exp() * q).sum(-1)
                        weight = torch.where(valid, (selected - baseline).clamp(-2, 2).exp(), 1.)
                    td_loss = F.smooth_l1_loss(selected[valid], target_q[valid])
                    cql_loss = (q[valid].logsumexp(-1) - selected[valid]).mean()
                    combined = quality_weights * weight
                    loss = ((imitation * combined).sum() / combined.sum()
                            + .5 * td_loss + config.cql_weight * cql_loss)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                update_ema(ema, model, config.ema_decay)
            if config.algorithm == "bc_cql":
                with torch.no_grad():
                    for p, t in zip(model.parameters(), target.parameters()):
                        t.lerp_(p, .01)
            completed = step
            if heartbeat and step % 100 == 0:
                heartbeat(stage="training_progress", run_id=run_dir.name, step=step, total=config.steps,
                          loss=loss.item(), elapsed_seconds=time.monotonic() - start,
                          best_validation_loss=best if math.isfinite(best) else None)
            if step % config.evaluate_every == 0 or step == config.steps:
                raw_metrics = validation_score(model)
                ema_metrics = validation_score(ema) if ema is not None else None
                candidates = [(raw_metrics, "raw", model)]
                if ema_metrics is not None:
                    candidates.append((ema_metrics, "ema", ema))
                admissible = [c for c in candidates if c[0]["balanced_cross_entropy"] <= broad_limit]
                metrics, weights_kind, selected_model = min(
                    admissible or candidates, key=lambda c: c[0][selection_metric])
                improved = (metrics[selection_metric] < best
                            and metrics["balanced_cross_entropy"] <= broad_limit)
                if improved:
                    best = metrics[selection_metric]
                    best_step = step
                    meta["best_weights"] = weights_kind
                # Small gains still save the best model; cumulative meaningful gains reset patience.
                if improved and best < plateau_reference - config.early_stopping_min_delta:
                    plateau_reference = best
                    checks_without_improvement = 0
                else:
                    checks_without_improvement += 1
                should_stop = (config.early_stopping_patience > 0 and step < config.steps
                               and checks_without_improvement >= config.early_stopping_patience)
                if should_stop:
                    meta.update(stopped_early=True, stop_reason="validation_plateau")
                point = {"step": step, "loss": loss.item(), "bc_loss": imitation.mean().item(),
                         "td_loss": td_loss.item(), "cql_loss": cql_loss.item(), "validation": metrics,
                         "learning_rate": optimizer.param_groups[0]["lr"],
                         "accepted_as_best": improved,
                         "validation_weights": weights_kind,
                         "raw_validation": raw_metrics, "ema_validation": ema_metrics,
                         "checks_without_improvement": checks_without_improvement,
                         "decisions_per_second": step * config.batch_size / (time.monotonic() - start)}
                meta["history"].append(point)
                persist(improved, selected_model)
                progress(stage="training", run_id=run_dir.name, **point)
                if should_stop:
                    break
        meta["status"] = "completed"
        meta["stop_reason"] = meta["stop_reason"] or "step_limit"
        persist()
        return meta
    except BaseException as exc:
        meta.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        persist()
        raise


def evaluate(reference, split="test", limit=50000, device="cuda:0", dataset_id=None):
    if split not in ("validation", "test") or not 1 <= limit <= 1000000:
        raise ValueError("Invalid evaluation split or limit")
    torch.set_num_threads(4)
    model, checkpoint = load_checkpoint(reference, device)
    if checkpoint.get("schema") == "all-deck-causal-transformer-v1":
        from royale.transformer_training import evaluate_checkpoint
        del model
        return evaluate_checkpoint(reference, split, limit, device, dataset_id=dataset_id)
    manifest = load_manifest(dataset_id or checkpoint["config"]["dataset_id"])
    directory = dataset_dir(manifest["id"])
    if manifest["id"] == checkpoint["config"]["dataset_id"]:
        if store.sha256(directory / "manifest.json") != checkpoint["dataset_manifest_sha256"]:
            raise ValueError("Dataset manifest changed after training")
    else:
        validate_initialization(Config(manifest["id"], hidden=checkpoint["config"]["hidden"],
                                       spatial_placement=checkpoint["config"].get("spatial_placement", False),
                                       allow_parent_initialize=True), manifest, checkpoint)
    arrays, plan = evaluation_data(directory, manifest["splits"][split]["shards"], limit,
                                   8128 if split == "validation" else 9137)
    report = {"created_at": store.utc(), "checkpoint": reference, "dataset_id": manifest["id"],
              "checkpoint_sha256": store.sha256(checkpoint_path(reference)),
              "split": split, "split_hash": manifest["splits"][split]["hash"], "sample": plan,
              "metrics": score(model, arrays, device,
                               winner_weight=checkpoint["config"].get("winner_weight", 1.5),
                               expert_weight=checkpoint["config"].get("expert_weight", 3.0)),
              "baselines": {"wait_only": summarize(arrays["action"], np.zeros_like(arrays["action"]))},
              "note": "Replay imitation metrics, not gameplay strength. Unknown hand/elixir; no legality or win-rate claim."}
    suffix = f"-{manifest['id']}" if dataset_id and dataset_id != checkpoint["config"]["dataset_id"] else ""
    store.atomic_json(checkpoint_path(reference).parent / f"evaluation-{split}{suffix}.json", report)
    return report
