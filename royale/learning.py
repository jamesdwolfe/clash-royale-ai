from __future__ import annotations

import copy
import csv
from dataclasses import asdict, dataclass
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from royale.contracts import ACTION_SCHEMA, DECK, FEATURES, N_ACTIONS, OBS_SCHEMA
from royale.data import load_split
from royale.sources import Cancelled, check_cancel
from royale.store import WORKSPACE, atomic_json, atomic_replace, contained, identifier, read_json, sha256, utc


@dataclass
class TrainConfig:
    dataset_id: str
    algorithm: str = "bc"
    device: str = "cuda:0"
    steps: int = 600
    batch_size: int = 256
    learning_rate: float = 0.0003
    seed: int = 42
    hidden: int = 256
    gamma: float = 0.997
    cql_weight: float = 0.05
    vram_fraction: float = 0.7
    resume: str | None = None

    def validate(self):
        if self.algorithm not in ("bc", "bc_cql"):
            raise ValueError("Choose bc or bc_cql")
        if not 1 <= self.steps <= 1000000 or not 8 <= self.batch_size <= 4096:
            raise ValueError("Steps must be 1..1000000; batch must be 8..4096")
        if not 0 < self.learning_rate <= 0.1 or not 0.1 <= self.vram_fraction <= 0.9:
            raise ValueError("Invalid learning rate or VRAM budget")
        if self.hidden not in (64, 128, 256, 512) or not 0 < self.gamma <= 1:
            raise ValueError("Unsupported model size or discount")
        if not math.isfinite(self.cql_weight) or not 0 <= self.cql_weight <= 10:
            raise ValueError("Invalid conservative loss weight")
        if self.device != "cpu" and self.device != "cuda:0":
            raise ValueError("Device must be cpu or cuda:0")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable. Install CUDA PyTorch or explicitly select CPU.")


class Policy(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(FEATURES, hidden), nn.LayerNorm(hidden),
                                     nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.actor = nn.Linear(hidden, N_ACTIONS)
        self.q = nn.Linear(hidden, N_ACTIONS)

    def forward(self, observation):
        features = self.encoder(observation)
        return self.actor(features), self.q(features)


def verify_checkpoint(checkpoint: dict, dataset=None):
    if (checkpoint.get("observation_schema") != OBS_SCHEMA
            or checkpoint.get("action_schema") != ACTION_SCHEMA or checkpoint.get("deck") != list(DECK)):
        raise ValueError("Checkpoint deck or observation/action schema mismatch")
    if dataset and checkpoint["config"]["dataset_id"] != dataset:
        raise ValueError("Resume dataset does not match checkpoint")


def checkpoint_path(reference: str) -> Path:
    path = contained(WORKSPACE / "runs", reference)
    if path.suffix != ".pt":
        raise ValueError("Select a .pt checkpoint from the run registry")
    return path


def load_checkpoint(reference: str, device="cpu"):
    path = checkpoint_path(reference)
    integrity = read_json(path.with_suffix(".sha256.json"))
    if not integrity or sha256(path) != integrity["sha256"]:
        raise ValueError("Checkpoint failed SHA-256 integrity check")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    verify_checkpoint(checkpoint)
    model = Policy(checkpoint["config"]["hidden"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.decision_rule = checkpoint.get("decision_rule", "full-argmax-legacy")
    model.eval()
    return model, checkpoint


def save_checkpoint(path: Path, data: dict):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    atomic_replace(temporary, path)
    atomic_json(path.with_suffix(".sha256.json"), {"sha256": sha256(path)})


def choose_actions(logits, hierarchical=True):
    if not hierarchical:
        return logits.argmax(-1)
    # Aggregate all placement mass before choosing a tile; WAIT must not compete
    # individually with 4,608 mutually exclusive placement labels.
    play = logits[:, 1:].logsumexp(-1) > logits[:, 0]
    placement = logits[:, 1:].argmax(-1) + 1
    return torch.where(play, placement, torch.zeros_like(placement))


def metric_summary(labels, predictions, confidence=None):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    actual_play, predicted_play = labels > 0, predictions > 0
    correct_play = actual_play & predicted_play
    true_pos = int(correct_play.sum())
    card_true = np.maximum(labels - 1, 0) // 576
    card_pred = np.maximum(predictions - 1, 0) // 576
    same_card = correct_play & (card_true == card_pred)
    true_tile = np.maximum(labels - 1, 0) % 576
    pred_tile = np.maximum(predictions - 1, 0) % 576
    distance = np.hypot(true_tile % 18 - pred_tile % 18, true_tile // 18 - pred_tile // 18)
    metrics = {
        "decisions": len(labels), "exact_accuracy": float(np.mean(labels == predictions)),
        "play_precision": true_pos / max(1, int(predicted_play.sum())),
        "play_recall": true_pos / max(1, int(actual_play.sum())),
        "wait_precision": int((~actual_play & ~predicted_play).sum()) / max(1, int((~predicted_play).sum())),
        "wait_recall": int((~actual_play & ~predicted_play).sum()) / max(1, int((~actual_play).sum())),
        "card_accuracy_on_plays": int(same_card.sum()) / max(1, int(actual_play.sum())),
        "tile_distance_given_correct_card": float(distance[same_card].mean()) if same_card.any() else None,
        "tile_samples": int(same_card.sum()), "wait_fraction": float((~actual_play).mean()),
        "predicted_play_fraction": float(predicted_play.mean()),
        "illegal_action_rate": None, "legality_note": "Replay hand/elixir unknown; not measurable",
        "confusion": {"wait_wait": int((~actual_play & ~predicted_play).sum()),
                      "wait_play": int((~actual_play & predicted_play).sum()),
                      "play_wait": int((actual_play & ~predicted_play).sum()), "play_play": true_pos},
    }
    if confidence is not None:
        confidence = np.asarray(confidence)
        correctness = labels == predictions
        ece = 0.0
        for start in np.linspace(0, 0.9, 10):
            selected = (confidence >= start) & (confidence < start + 0.1 + (1e-7 if start >= .9 else 0))
            if selected.any():
                ece += selected.mean() * abs(correctness[selected].mean() - confidence[selected].mean())
        metrics["expected_calibration_error"] = float(ece)
    return metrics


@torch.inference_mode()
def score(model, data, device="cpu", batch_size=512):
    model.eval()
    predictions, confidence = [], []
    total_loss = 0.0
    group_loss, group_count = [0.0, 0.0], [0, 0]
    for offset in range(0, len(data["action"]), batch_size):
        x = torch.from_numpy(data["obs"][offset:offset + batch_size]).to(device)
        y = torch.from_numpy(data["action"][offset:offset + batch_size]).to(device)
        logits, _ = model(x)
        prob = logits.softmax(-1)
        pred = choose_actions(logits, getattr(model, "decision_rule", "play-mass-v1") == "play-mass-v1")
        conf = prob.gather(1, pred[:, None]).squeeze(1)
        predictions.extend(pred.cpu().tolist())
        confidence.extend(conf.cpu().tolist())
        losses = F.cross_entropy(logits, y, reduction="none")
        total_loss += losses.sum().item()
        for group in (0, 1):
            selected = (y > 0) if group else (y == 0)
            group_loss[group] += losses[selected].sum().item()
            group_count[group] += int(selected.sum())
    metrics = metric_summary(data["action"], predictions, confidence)
    metrics["cross_entropy"] = total_loss / len(data["action"])
    metrics["balanced_cross_entropy"] = sum(
        loss / count for loss, count in zip(group_loss, group_count) if count
    ) / sum(count > 0 for count in group_count)
    return metrics


class ShardSampler:
    """Hold a single compressed shard in memory; bounded memory for a growing corpus."""
    def __init__(self, directory: Path, shards: list, rng):
        self.directory, self.shards, self.rng = directory, shards, rng
        self.current_index, self.data = None, None
        self.weights = np.array([s["rows"] for s in shards], dtype=float)
        self.weights /= self.weights.sum()
        for s in shards:
            if sha256(contained(directory, s["file"])) != s["sha256"]:
                raise ValueError("Training shard failed integrity check")

    def batch(self, size, step):
        # Rotate on fixed boundaries to amortize decompression, preserving resumability.
        index = (step // 32) % len(self.shards)
        if index != self.current_index:
            with np.load(self.directory / self.shards[index]["file"], allow_pickle=False) as z:
                self.data = {k: z[k] for k in z.files}
            self.current_index = index
        y = self.data["action"]
        plays, waits = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
        if len(plays) and len(waits):
            ids = np.concatenate((self.rng.choice(plays, size // 2),
                                  self.rng.choice(waits, size - size // 2)))
        else:
            ids = self.rng.integers(0, len(y), size=size)
        return {k: torch.from_numpy(v[ids]) for k, v in self.data.items()}


def train(config: TrainConfig, progress=lambda **kw: None, cancel=None):
    config.validate()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    if config.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(config.vram_fraction, 0)
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    directory = contained(WORKSPACE / "prepared", config.dataset_id)
    manifest = read_json(directory / "manifest.json")
    if not manifest or manifest["deck"] != list(DECK) or manifest["observation_schema"] != OBS_SCHEMA:
        raise ValueError("Prepare a compatible dataset first")
    model = Policy(config.hidden).to(config.device)
    model.decision_rule = "play-mass-v1"
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    start_step, best_loss, history = 0, float("inf"), []
    parent = None
    if config.resume:
        model, parent = load_checkpoint(config.resume, config.device)
        verify_checkpoint(parent, config.dataset_id)
        if parent.get("selection_metric") != "balanced_cross_entropy":
            raise ValueError("Legacy checkpoint selection objective changed; start a new run for this version")
        for key in ("hidden", "algorithm", "seed", "batch_size", "learning_rate", "gamma", "cql_weight"):
            if parent["config"][key] != asdict(config)[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        optimizer.load_state_dict(parent["optimizer"])
        start_step, best_loss, history = parent["step"], parent["best_loss"], parent["history"]
        rng.bit_generator.state = json.loads(parent["numpy_rng"])
        torch.set_rng_state(parent["torch_rng"].cpu())
        if config.device.startswith("cuda") and parent.get("cuda_rng"):
            torch.cuda.set_rng_state_all([s.cpu() for s in parent["cuda_rng"]])
    target = copy.deepcopy(model).eval()
    if parent and "target" in parent:
        target.load_state_dict(parent["target"])
    run_id = identifier(config.algorithm)
    run_dir = WORKSPACE / "runs" / run_id
    run_dir.mkdir(parents=True)
    meta = {"id": run_id, "status": "running", "created_at": utc(), "config": asdict(config),
            "device_name": torch.cuda.get_device_name(0) if config.device.startswith("cuda") else "CPU",
            "observation_schema": OBS_SCHEMA, "action_schema": ACTION_SCHEMA, "deck": list(DECK),
            "independent_initialization": "random" if not parent else "own-checkpoint-resume",
            "parent": config.resume, "research_only": True,
            "environment": {"torch": str(torch.__version__), "python": platform.python_version(),
                            "cuda": torch.version.cuda},
            "sampling": "50% play, 50% WAIT within rotating shards; evaluation unbalanced",
            "decision_rule": model.decision_rule,
            "selection_metric": "balanced_cross_entropy",
            "mixed_precision": False, "history": history}
    atomic_json(run_dir / "run.json", meta)
    validation = load_split(config.dataset_id, "validation")
    sampler = ShardSampler(directory, manifest["splits"]["train"]["shards"], rng)
    started = time.monotonic()
    step = start_step

    def persist(is_best=False):
        checkpoint = {
            "model": model.state_dict(), "target": target.state_dict(), "optimizer": optimizer.state_dict(),
            "step": step, "best_loss": best_loss, "history": history, "config": asdict(config),
            "observation_schema": OBS_SCHEMA, "action_schema": ACTION_SCHEMA, "deck": list(DECK),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()
            if config.device.startswith("cuda") else [], "numpy_rng": json.dumps(rng.bit_generator.state),
            "source_manifest": manifest, "run_id": run_id,
            "decision_rule": model.decision_rule,
            "selection_metric": "balanced_cross_entropy",
        }
        save_checkpoint(run_dir / "latest.pt", checkpoint)
        if is_best or not (run_dir / "best.pt").exists():
            save_checkpoint(run_dir / "best.pt", checkpoint)
        meta.update(step=step, history=history, updated_at=utc(),
                    elapsed_seconds=time.monotonic() - started)
        atomic_json(run_dir / "run.json", meta)

    try:
        for step in range(start_step + 1, start_step + config.steps + 1):
            check_cancel(cancel)
            model.train()
            batch = {k: v.to(config.device) for k, v in sampler.batch(config.batch_size, step - 1).items()}
            # Live opponent history may be unavailable. Train explicit missingness, never hidden elixir.
            missing = torch.rand(config.batch_size, device=config.device) < 0.3
            for key in ("obs", "next_obs"):
                for feature in (0, 2, 4):
                    batch[key][missing, feature] = 0
                    batch[key][missing, 13 + feature] = 0
            logits, q = model(batch["obs"])
            bc_loss = F.cross_entropy(logits, batch["action"])
            td_loss = torch.tensor(0., device=config.device)
            cql_loss = torch.tensor(0., device=config.device)
            loss = bc_loss
            if config.algorithm == "bc_cql":
                with torch.no_grad():
                    next_logits, next_q = target(batch["next_obs"])
                    next_value = (next_logits.softmax(-1) * next_q).sum(-1)
                    discount = config.gamma ** (batch["dt"] / manifest["interval"])
                    td_target = batch["reward"] + discount * (1 - batch["done"]) * next_value
                selected_q = q.gather(1, batch["action"][:, None]).squeeze(1)
                td_loss = F.smooth_l1_loss(selected_q, td_target)
                cql_loss = (q.logsumexp(-1) - selected_q).mean()
                # Conservative advantage-weighted imitation transfers value estimates into the actor.
                with torch.no_grad():
                    baseline = (logits.softmax(-1) * q).sum(-1)
                    weight = (selected_q - baseline).clamp(-2, 2).exp()
                bc_loss = (F.cross_entropy(logits, batch["action"], reduction="none") * weight).mean()
                loss = bc_loss + 0.5 * td_loss + config.cql_weight * cql_loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss; run stopped")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for p, t in zip(model.parameters(), target.parameters()):
                    t.lerp_(p, 0.01)
            if step % 50 == 0 or step == start_step + config.steps:
                metrics = score(model, validation, config.device)
                is_best = metrics["balanced_cross_entropy"] < best_loss
                best_loss = min(best_loss, metrics["balanced_cross_entropy"])
                point = {"step": step, "loss": loss.item(), "bc_loss": bc_loss.item(),
                         "td_loss": td_loss.item(), "cql_loss": cql_loss.item(),
                         "validation": metrics,
                         "decisions_per_second": (step - start_step) * config.batch_size
                         / max(0.001, time.monotonic() - started),
                         "gpu_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2
                         if config.device.startswith("cuda") else 0}
                history.append(point)
                persist(is_best)
                progress(stage="training", run_id=run_id, fraction=(step-start_step) / config.steps,
                         **point)
        meta["status"] = "completed"
        persist()
        return meta
    except Cancelled:
        meta["status"] = "cancelled"
        # Only completed optimizer steps are resumable.
        step = max(start_step, step - 1)
        persist()
        raise
    except BaseException as exc:
        meta.update(status="failed", error=str(exc))
        atomic_json(run_dir / "run.json", meta)
        raise
    finally:
        if config.device.startswith("cuda"):
            torch.cuda.empty_cache()


def evaluate(reference: str, split="test", progress=lambda **kw: None, cancel=None):
    check_cancel(cancel)
    model, checkpoint = load_checkpoint(reference)
    dataset_id = checkpoint["config"]["dataset_id"]
    data = load_split(dataset_id, split)
    metrics = score(model, data)
    train_dir = contained(WORKSPACE / "prepared", dataset_id)
    manifest = read_json(train_dir / "manifest.json")
    frequencies = np.zeros(N_ACTIONS, dtype=np.int64)
    for shard in manifest["splits"]["train"]["shards"]:
        check_cancel(cancel)
        with np.load(train_dir / shard["file"], allow_pickle=False) as z:
            frequencies += np.bincount(z["action"], minlength=N_ACTIONS)
    labels = data["action"]
    random_predictions = np.random.default_rng(12345).integers(0, N_ACTIONS, size=len(labels))
    report = {
        "id": identifier("eval"), "created_at": utc(), "checkpoint": reference,
        "checkpoint_sha256": sha256(checkpoint_path(reference)), "dataset_id": dataset_id,
        "split": split, "split_hash": manifest["splits"][split]["hash"], "metrics": metrics,
        "baselines": {"wait_only": metric_summary(labels, np.zeros_like(labels)),
                      "train_frequency": metric_summary(labels, np.full_like(labels, frequencies.argmax())),
                      "random_unconstrained": metric_summary(labels, random_predictions)},
        "random_legal": "Unavailable: replay hand and affordability are unknown",
        "win_rate": None, "note": "Action agreement is not gameplay strength or win rate.",
    }
    out = checkpoint_path(reference).parent
    atomic_json(out / f"evaluation-{split}.json", report)
    with (out / f"evaluation-{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            if not isinstance(v, dict):
                writer.writerow([k, v])
    progress(stage="evaluation", fraction=1, **metrics)
    return report


def list_runs():
    result = []
    for path in sorted((WORKSPACE / "runs").glob("*/run.json"), reverse=True):
        run = read_json(path)
        run["checkpoints"] = [p.name for p in path.parent.glob("*.pt")]
        run["evaluation"] = read_json(path.parent / "evaluation-test.json")
        result.append(run)
    return result
