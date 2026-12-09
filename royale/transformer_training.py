"""Versioned Transformer training with exact league sampling and protected selection."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from royale import store
from royale.cards import validate_deck
from royale.league_mixture import LeagueSampler, batch_counts, combine_validation, verify_pair
from royale.learning import save_checkpoint
from royale.multideck_data import ACTION_SCHEMA, dataset_dir, load_manifest, root
from royale.multideck_learning import (checkpoint_path, evaluation_data, imitation_losses,
                                      learning_rate_at, load_checkpoint, mirror_batch, score, tensors)
from royale.replay_demonstrations import directory as demonstration_dir, load_demonstrations
from royale.transformer_policy import (AGE_SECONDS, DELAY_BOUNDS, DELAY_CENTERS, HISTORY, SCHEMA,
                                      EventTransformer, timing_loss, transformer_batch)


@dataclass
class Config:
    dataset_id: str
    royal_dataset_id: str
    steps: int = 500000
    schedule_steps: int = 500000
    batch_size: int = 128
    hidden: int = 256
    layers: int = 4
    heads: int = 8
    dropout: float = .1
    history_length: int = HISTORY
    age_seconds: float = AGE_SECONDS
    timing_head: bool = False
    timing_loss_weight: float = .1
    royal_fraction: float = .25
    learning_rate: float = .0003
    lr_schedule: str = "cosine"
    warmup_steps: int = 2000
    card_loss_weight: float = .25
    mirror_probability: float = .5
    evaluation_rows: int = 20000
    evaluate_every: int = 5000
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = .002
    early_stopping_min_steps: int = 100000
    seed: int = 91
    device: str = "cuda:0"
    bf16: bool = True
    initialize: str | None = None
    demonstrations: str | None = None
    demonstration_batch_size: int = 16
    demonstration_loss_weight: float = .25
    target_deck: tuple[str, ...] = ()

    def validate(self):
        if (type(self.steps) is not int or type(self.schedule_steps) is not int
                or not 1 <= self.steps <= self.schedule_steps <= 1000000
                or type(self.batch_size) is not int or not 8 <= self.batch_size <= 512):
            raise ValueError("Invalid Transformer update budget or batch size")
        if (self.hidden != 256 or self.layers != 4 or self.heads != 8
                or self.history_length != HISTORY or self.age_seconds != AGE_SECONDS
                or self.royal_fraction != .25 or not 0 <= self.dropout < 1):
            raise ValueError("This campaign requires a 4-layer 256-wide 64-event 75/25 Transformer")
        batch_counts(self.batch_size, self.royal_fraction)
        if (not 0 < self.learning_rate <= .01 or self.lr_schedule != "cosine"
                or type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.schedule_steps
                or not 0 <= self.card_loss_weight <= 2 or not 0 <= self.mirror_probability <= 1
                or not 0 < self.timing_loss_weight <= 1 or type(self.timing_head) is not bool):
            raise ValueError("Invalid Transformer learning settings")
        if (type(self.evaluate_every) is not int or not 1 <= self.evaluate_every <= 100000
                or type(self.evaluation_rows) is not int or not 1 <= self.evaluation_rows <= 1000000
                or type(self.early_stopping_patience) is not int or not 0 <= self.early_stopping_patience <= 100
                or not math.isfinite(self.early_stopping_min_delta) or self.early_stopping_min_delta < 0
                or type(self.early_stopping_min_steps) is not int or self.early_stopping_min_steps < 0):
            raise ValueError("Invalid Transformer validation controls")
        if (type(self.seed) is not int or not 0 <= self.seed < 2**31
                or self.device not in ("cpu", "cuda:0") or type(self.bf16) is not bool):
            raise ValueError("Invalid Transformer device or seed")
        if self.device == "cuda:0" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        if (type(self.demonstration_batch_size) is not int or not 1 <= self.demonstration_batch_size <= 128
                or not 0 < self.demonstration_loss_weight <= 1):
            raise ValueError("Invalid reviewed demonstration settings")
        if self.target_deck:
            validate_deck(self.target_deck)
        if self.demonstrations and not self.target_deck:
            raise ValueError("Reviewed specialization requires the actual target deck")


@torch.inference_mode()
def score_transformer(model, arrays, device, batch_size=128):
    metrics = score(model, arrays, device, batch_size)
    if model.timing is None:
        metrics["timing"] = None
        return metrics
    known = arrays["delay_known"]
    logits = []
    for start in range(0, len(known), batch_size):
        batch = tensors({k: v[start:start + batch_size] for k, v in arrays.items()}, device)
        logits.append(model(batch)[1]["delay_logits"].cpu().numpy())
    values = np.concatenate(logits)
    predicted = values.argmax(-1)
    centers = np.asarray(DELAY_CENTERS)
    metrics["timing"] = {
        "observed_next_plays": int(known.sum()), "censored_rows": int((~known).sum()),
        "bin_accuracy": float(np.mean(predicted[known] == arrays["delay_bin"][known])) if known.any() else None,
        "capped_mae_seconds": float(np.mean(np.abs(
            centers[predicted[known]] - np.minimum(arrays["delay_seconds"][known], 30)))) if known.any() else None,
        "note": "Future card-play labels only; final bin and MAE cap at 30s; unknown future is excluded.",
    }
    return metrics


def validation_arrays(manifests, rows):
    arrays, plans = {}, {}
    for name, manifest in manifests.items():
        arrays[name], plans[name] = evaluation_data(
            dataset_dir(manifest["id"]), manifest["splits"]["validation"]["shards"],
            rows, 8128, batch_builder=transformer_batch)
    return arrays, plans


def validate_resume(config, checkpoint, hashes, demo_hash):
    if checkpoint.get("schema") != SCHEMA or checkpoint.get("dataset_hashes") != hashes:
        raise ValueError("Transformer continuation dataset lineage mismatch")
    if checkpoint.get("demonstration_manifest_sha256") != demo_hash:
        raise ValueError("Reviewed demonstrations changed during continuation")
    allowed = {"steps", "initialize", "early_stopping_patience", "early_stopping_min_steps"}
    previous = checkpoint["config"]
    for key, value in asdict(config).items():
        if key not in allowed and previous.get(key) != value:
            raise ValueError(f"Transformer continuation changed {key}")
    if not 0 <= checkpoint["step"] < config.steps:
        raise ValueError("Continuation cap must exceed the saved optimizer step")


def train(config, progress=lambda **point: None):
    config.validate()
    torch.set_num_threads(4)
    torch.manual_seed(config.seed)
    if config.device == "cuda:0":
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.set_per_process_memory_fraction(.65)
    manifests = {"ultimate": load_manifest(config.dataset_id),
                 "royal": load_manifest(config.royal_dataset_id)}
    progress(stage="transformer_audit")
    audit = verify_pair(manifests["ultimate"], manifests["royal"])
    hashes = audit["manifest_sha256"]
    vocabulary = manifests["ultimate"]["vocabulary"]
    demo_meta = demo_splits = demo_hash = None
    if config.demonstrations:
        demo_meta, demo_splits = load_demonstrations(config.demonstrations, vocabulary, config.target_deck)
        demo_hash = store.sha256(demonstration_dir(config.demonstrations) / "manifest.json")
    sampler = LeagueSampler(manifests["ultimate"], manifests["royal"], config.seed, .25,
                            batch_builder=transformer_batch)
    validation, plans = validation_arrays(manifests, config.evaluation_rows)
    model = EventTransformer(len(vocabulary), config.hidden, config.layers, config.heads,
                             config.dropout, config.timing_head).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=.01)
    augmentation = np.random.default_rng(config.seed + 1)
    demos_rng = np.random.default_rng(config.seed + 2)
    # Optional-head initialization must not change the common policy dropout stream.
    torch.manual_seed(config.seed + 3)
    completed, plateau_checks = 0, 0
    plateau_reference = float("inf")
    parent = None
    if config.initialize:
        loaded, parent = load_checkpoint(config.initialize, config.device)
        validate_resume(config, parent, hashes, demo_hash)
        model.load_state_dict(loaded.state_dict())
        del loaded
        optimizer.load_state_dict(parent["optimizer"])
        completed = parent["step"]
        sampler.restore(json.loads(parent["sampler_state"]))
        augmentation.bit_generator.state = json.loads(parent["augmentation_rng"])
        demos_rng.bit_generator.state = json.loads(parent["demonstrations_rng"])
        torch.set_rng_state(parent["torch_rng"])
        if config.device == "cuda:0":
            torch.cuda.set_rng_state_all(parent["cuda_rng"])
        plateau_checks = parent["early_stopping"]["checks_without_improvement"]
        plateau_reference = parent["early_stopping"]["reference_loss"]
    start_step = completed
    run_dir = root() / "runs" / store.identifier("all-transformer")
    run_dir.mkdir(parents=True)
    use_bf16 = config.bf16 and config.device == "cuda:0" and torch.cuda.is_bf16_supported()
    meta = {
        "id": run_dir.name, "status": "running", "created_at": store.utc(), "config": asdict(config),
        "schema": SCHEMA, "action_schema": ACTION_SCHEMA, "research_only": True, "live_compatible": False,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "device_name": torch.cuda.get_device_name() if config.device == "cuda:0" else "CPU",
        "training_precision": "bfloat16 autocast" if use_bf16 else "float32",
        "dataset_hashes": hashes, "league_audit": audit, "validation_plan": plans,
        "selection_metric": "league_balanced_cross_entropy",
        "dataset_selection": {"processor": "league-winner-mixture-v1", "royal_fraction": .25,
                              "perspective_outcome": 1},
        "specialization": {"status": "enabled" if demo_meta else "awaiting_reviewed_human_demonstrations",
                           "dataset": config.demonstrations, "target_deck": list(config.target_deck),
                           "training_rows": demo_meta["splits"]["train"]["rows"] if demo_meta else 0},
        "demonstration_manifest_sha256": demo_hash,
        "initialization": config.initialize or "random Transformer initialization; not a champion weight transfer",
        "optimizer_resumed": parent is not None, "start_step": start_step, "step": completed,
        "history": [], "best_step": completed, "best_validation_loss": None,
        "stop_reason": None, "live_promoted": False,
    }
    store.atomic_json(run_dir / "run.json", meta)
    start = time.monotonic()
    best, best_step, best_metrics = float("inf"), completed, None

    def validate():
        metrics = {name: score_transformer(model, arrays, config.device, config.batch_size)
                   for name, arrays in validation.items()}
        combined = combine_validation(metrics["ultimate"], metrics["royal"], .25)
        if demo_splits is not None:
            combined["reviewed_deck"] = score_transformer(
                model, demo_splits["validation"], config.device, config.batch_size)
        return combined

    def persist(save_best=False):
        meta.update(step=completed, best_step=best_step, best_validation_loss=best,
                    best_validation=best_metrics, elapsed_seconds=time.monotonic() - start,
                    updates_this_run=completed - start_step,
                    sampled_replay_decisions_this_run=(completed - start_step) * config.batch_size,
                    early_stopping={"checks_without_improvement": plateau_checks,
                                    "reference_loss": plateau_reference,
                                    "patience": config.early_stopping_patience},
                    updated_at=store.utc())
        checkpoint = {
            "schema": SCHEMA, "action_schema": ACTION_SCHEMA, "config": asdict(config),
            "vocabulary": vocabulary, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "step": completed, "dataset_hashes": hashes, "dataset_selection": meta["dataset_selection"],
            "dataset_manifest_sha256": hashes[config.dataset_id],
            "demonstration_manifest_sha256": demo_hash, "delay_bounds": list(DELAY_BOUNDS),
            "best_loss": best, "validation": best_metrics, "early_stopping": meta["early_stopping"],
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()
            if config.device == "cuda:0" else [],
            "sampler_state": json.dumps(sampler.state()),
            "augmentation_rng": json.dumps(augmentation.bit_generator.state),
            "demonstrations_rng": json.dumps(demos_rng.bit_generator.state),
            "research_only": True, "live_compatible": False,
        }
        save_checkpoint(run_dir / "latest.pt", checkpoint)
        if save_best:
            save_checkpoint(run_dir / "best.pt", checkpoint)
        store.atomic_json(run_dir / "run.json", meta)

    try:
        initial = validate()
        best = initial["league_balanced_cross_entropy"]
        if not math.isfinite(best):
            raise ValueError("Nonfinite initial Transformer validation")
        best_metrics = initial
        plateau_reference = min(plateau_reference, best)
        meta["initial_validation"] = initial
        meta["history"].append({"step": completed, "validation": initial})
        persist(True)
        progress(stage="initial_validation", run_id=run_dir.name, step=completed, validation=initial)
        for step in range(completed + 1, config.steps + 1):
            arrays = sampler.batch(config.batch_size, False)
            arrays = mirror_batch(arrays, augmentation.random(config.batch_size) < config.mirror_probability)
            batch = tensors(arrays, config.device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_at(replace(config, steps=config.schedule_steps), step)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            context = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with context:
                log_prob, auxiliary = model(batch)
                bc = imitation_losses(log_prob, batch["action"], config.card_loss_weight).mean()
                timing = timing_loss(auxiliary, batch)
                loss = bc + config.timing_loss_weight * timing
                if demo_splits is not None:
                    examples = demo_splits["train"]
                    ids = demos_rng.integers(0, len(examples["action"]), config.demonstration_batch_size)
                    reviewed = {k: v[ids] for k, v in examples.items()}
                    reviewed = mirror_batch(reviewed, demos_rng.random(len(ids)) < config.mirror_probability)
                    reviewed = tensors(reviewed, config.device)
                    demo_logp, demo_aux = model(reviewed)
                    demo_loss = imitation_losses(demo_logp, reviewed["action"], config.card_loss_weight).mean()
                    demo_loss += config.timing_loss_weight * timing_loss(demo_aux, reviewed)
                    loss += config.demonstration_loss_weight * demo_loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Transformer training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            completed = step
            if step % 100 == 0:
                progress(stage="training_progress", run_id=run_dir.name, step=step, total=config.steps,
                         loss=float(loss), timing_loss=float(timing), elapsed_seconds=time.monotonic() - start,
                         best_validation_loss=best)
            if step % config.evaluate_every == 0 or step == config.steps:
                metrics = validate()
                value = metrics["league_balanced_cross_entropy"]
                if not math.isfinite(value):
                    raise ValueError("Nonfinite Transformer validation loss")
                improved = value < best
                if improved:
                    best, best_step, best_metrics = value, step, metrics
                if best < plateau_reference - config.early_stopping_min_delta:
                    plateau_reference, plateau_checks = best, 0
                else:
                    plateau_checks += 1
                stop = (config.early_stopping_patience > 0 and step < config.steps
                        and step >= config.early_stopping_min_steps
                        and plateau_checks >= config.early_stopping_patience)
                meta["history"].append({"step": step, "validation": metrics,
                                        "training_loss": float(loss), "accepted_as_best": improved})
                if stop:
                    meta["stop_reason"] = "validation_plateau"
                persist(improved)
                progress(stage="validation", run_id=run_dir.name, step=step, validation=metrics,
                         best_validation_loss=best, plateau_checks=plateau_checks)
                if stop:
                    break
        for dataset, digest in hashes.items():
            if store.sha256(dataset_dir(dataset) / "manifest.json") != digest:
                raise ValueError("Transformer training dataset changed")
        meta.update(status="completed", stop_reason=meta["stop_reason"] or "step_limit")
        persist()
        return meta
    except BaseException as exc:
        meta.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        if math.isfinite(best):
            persist()
        else:
            store.atomic_json(run_dir / "run.json", meta)
        raise


def evaluate_checkpoint(reference, split="test", limit=50000, device="cuda:0", *, dataset_id=None):
    if split not in ("validation", "test") or not 1 <= limit <= 1000000:
        raise ValueError("Invalid Transformer evaluation request")
    model, checkpoint = load_checkpoint(reference, device)
    config = checkpoint["config"]
    ids = [dataset_id] if dataset_id else [config["dataset_id"], config["royal_dataset_id"]]
    metrics, plans = {}, {}
    for dataset in ids:
        if (dataset not in checkpoint["dataset_hashes"]
                or store.sha256(dataset_dir(dataset) / "manifest.json") != checkpoint["dataset_hashes"][dataset]):
            raise ValueError("Transformer evaluation dataset lineage mismatch")
        manifest = load_manifest(dataset)
        arrays, plans[dataset] = evaluation_data(
            dataset_dir(dataset), manifest["splits"][split]["shards"], limit,
            8128 if split == "validation" else 9137, batch_builder=transformer_batch)
        metrics[dataset] = score_transformer(model, arrays, device, config["batch_size"])
    return {"checkpoint": reference, "split": split, "sample": plans, "by_dataset": metrics,
            "metrics": (metrics[ids[0]] if dataset_id else combine_validation(
                metrics[config["dataset_id"]], metrics[config["royal_dataset_id"]], .25)),
            "note": "Replay imitation and optional timing diagnostics, not live win rate."}
