"""Train and compare placement-only models; real reviewed boards are mandatory."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from royale import store
from royale.cards import CARDS
from royale.learning import save_checkpoint
from royale.placement_data import load_dataset
from royale.placement_model import (SCHEMA, BOARD_V2_SCHEMA, VOCABULARY, PlacementRanker, category,
                                    proposal_for_card, rank_tile)
from royale.positioning import GRID


def batch(data, indices, device):
    return {k: torch.as_tensor(v[indices], device=device) for k, v in data.items()}


def role_costs(card_ids, targets):
    """Small label-relative geometric costs, not simulated defense or damage rewards."""
    names = {v: k for k, v in VOCABULARY.items()}
    xy, aim = GRID, GRID[np.asarray(targets)]
    delta = abs(xy[None] - aim[:, None])
    costs = np.linalg.norm(delta, axis=-1) / 36
    for i, token in enumerate(card_ids):
        card = names[int(token)]
        role = category(card)
        if role == "building_pull":
            costs[i] = (2 * delta[i, :, 0] + delta[i, :, 1]) / 65
        elif role == "lane_pressure":
            wrong_lane = (xy[:, 0] < 9) != (aim[i, 0] < 9)
            costs[i] = .5 * wrong_lane + .5 * costs[i]
        elif role == "spell_impact":
            from royale.spell_targeting import SPELL_RADII
            from royale.cards import base_card
            costs[i] = np.minimum(1., np.linalg.norm(delta[i], axis=-1) / SPELL_RADII.get(base_card(card), 2.5))
    return costs.astype(np.float32)


@torch.inference_mode()
def score(model, data, records, device="cpu", batch_size=128):
    model.eval()
    rows = []
    for start in range(0, len(records), batch_size):
        x = batch(data, slice(start, start + batch_size), device)
        logits = model(x).masked_fill(~x["legal"], -torch.inf)
        logp = logits.log_softmax(-1)
        pred = logits.argmax(-1).cpu().numpy()
        target = x["target"].cpu().numpy()
        top5 = logits.topk(5, dim=-1).indices.cpu().numpy()
        losses = F.nll_loss(logp, x["target"], reduction="none").cpu().numpy()
        costs = role_costs(x["card"].cpu().numpy(), target)
        for j, p in enumerate(pred):
            rows.append({"card": records[start + j]["card"], "category": records[start + j]["category"],
                         "cross_entropy": float(losses[j]), "exact_tile": float(p == target[j]),
                         "top5_tile": float(target[j] in top5[j]),
                         "distance_tiles": float(np.linalg.norm(GRID[p] - GRID[target[j]])),
                         "same_lane": float((p % 18 < 9) == (target[j] % 18 < 9)),
                         "role_cost": float(costs[j, p])})
    result = {"rows": len(rows), "by_card": {}, "by_category": {}}
    keys = ("cross_entropy", "exact_tile", "top5_tile", "distance_tiles", "same_lane", "role_cost")
    for field in ("card", "category"):
        for value in sorted({r[field] for r in rows}):
            group = [r for r in rows if r[field] == value]
            result["by_" + field][value] = {"rows": len(group), **{
                k: float(np.mean([r[k] for r in group])) for k in keys}}
    result.update({k: float(np.mean([r[k] for r in rows])) for k in keys})
    result["macro_category_cross_entropy"] = float(np.mean(
        [r["cross_entropy"] for r in result["by_category"].values()]))
    result["scope"] = "Conditional on expert card; imitation and geometry proxies, not tactical outcomes."
    return result


@dataclass
class Config:
    dataset: str
    steps: int = 20000
    batch_size: int = 64
    hidden: int = 64
    device: str = "cpu"
    seed: int = 57
    learning_rate: float = .0003
    evaluate_every: int = 500
    patience: int = 6
    min_delta: float = .001
    role_weight: float = .1
    focus_cards: tuple[str, ...] = ()
    focus_multiplier: float = 2.

    def validate(self):
        if (not self.dataset or not 1 <= self.steps <= 500000 or not 1 <= self.batch_size <= 512
                or self.hidden not in (32, 64, 128, 256) or not 1 <= self.evaluate_every <= self.steps
                or not 1 <= self.patience <= 100 or not 0 <= self.seed < 1000000
                or not 0 < self.learning_rate <= .01 or not 0 <= self.role_weight <= 1
                or not 0 <= self.min_delta <= 1):
            raise ValueError("Invalid placement training configuration")
        if (len(set(self.focus_cards)) != len(self.focus_cards) or any(c not in CARDS for c in self.focus_cards)
                or not math.isfinite(self.focus_multiplier) or not 1 <= self.focus_multiplier <= 4):
            raise ValueError("Invalid focused placement sampling")
        if self.device not in ("cpu", "cuda:0") or self.device == "cuda:0" and not torch.cuda.is_available():
            raise ValueError("Requested placement training device unavailable")


def train(config, progress=lambda **p: None):
    config.validate()
    metadata, data, records = load_dataset(config.dataset)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    schema = metadata.get("feature_schema", SCHEMA)
    if schema not in (SCHEMA, BOARD_V2_SCHEMA):
        raise ValueError("Unsupported board feature schema")
    channels = 16 if schema == BOARD_V2_SCHEMA else 10
    if any(card not in metadata["splits"]["train"]["by_card"] for card in config.focus_cards):
        raise ValueError("Focus cards need reviewed training examples")
    model = PlacementRanker(config.hidden, channels).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=.01)
    directory = store.WORKSPACE / "placement-runs" / store.identifier("placement")
    directory.mkdir(parents=True)
    dataset_hash = store.sha256(store.WORKSPACE / "placement-datasets" / config.dataset / "manifest.json")
    run = {"id": directory.name, "schema": schema, "status": "running", "config": asdict(config),
           "neural_board_features": True, "entity_features": channels,
           "dataset_sha256": dataset_hash, "created_at": store.utc(), "live_promoted": False,
           "live_win_rate": None, "history": [],
           "selection": "Validation macro-category cross-entropy only; test evaluated after selection.",
           "source_sha256": {name: store.sha256(store.ROOT / "royale" / name) for name in (
               "placement_model.py", "placement_data.py", "placement_training.py", "positioning.py")}}
    store.atomic_json(directory / "run.json", run)
    best, since_gain, significant_best = math.inf, 0, math.inf
    started = time.monotonic()
    counts = metadata["splits"]["train"]["by_card"]
    weights = np.array([(config.focus_multiplier if r["card"] in config.focus_cards else 1.)
                        / math.sqrt(counts[r["card"]]) for r in records["train"]])
    weights /= weights.sum()
    try:
        for step in range(1, config.steps + 1):
            model.train()
            indices = rng.choice(len(weights), config.batch_size, p=weights)
            x = batch(data["train"], indices, config.device)
            # Anchors are optional hints, so do not allow perfect dependence on their presence.
            x["context"][torch.rand(len(indices), device=config.device) < .2, :3] = 0
            logits = model(x).masked_fill(~x["legal"], -torch.inf)
            costs = torch.as_tensor(role_costs(data["train"]["card"][indices],
                                              data["train"]["target"][indices]), device=config.device)
            loss = F.cross_entropy(logits, x["target"]) + config.role_weight * (
                logits.softmax(-1) * costs).sum(-1).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite placement training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step % config.evaluate_every and step != config.steps:
                continue
            metrics = score(model, data["validation"], records["validation"], config.device)
            value = metrics["macro_category_cross_entropy"]
            if value < best:
                best = value
                save_checkpoint(directory / "best.pt", {
                    "schema": schema, "vocabulary": VOCABULARY, "hidden": config.hidden,
                    "entity_features": channels,
                    "deck": sorted(metadata["profile"]["deck"]),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "dataset_sha256": dataset_hash, "step": step,
                    "supported_cards": sorted(c for c, n in counts.items() if n >= 20)})
                run.update(best_step=step, best_validation=metrics)
            since_gain += 1
            if value < significant_best - config.min_delta:
                significant_best, since_gain = value, 0
            point = {"step": step, "loss": float(loss.detach()), "validation": metrics}
            run["history"].append(point)
            run.update(step=step, elapsed_seconds=time.monotonic() - started)
            store.atomic_json(directory / "run.json", run)
            progress(**point)
            if since_gain >= config.patience:
                break
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        run["selection_frozen_at"] = store.utc()
        store.atomic_json(directory / "run.json", run)
        run["test"] = score(model, data["test"], records["test"], config.device)
        run.update(status="completed", stop_reason="validation_patience" if step < config.steps else "step_cap",
                   checkpoint_sha256=store.sha256(directory / "best.pt"), finished_at=store.utc(),
                   checkpoint=directory.name + "/best.pt")
    except BaseException as exc:
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        store.atomic_json(directory / "run.json", run)
    return run


@torch.inference_mode()
def compare(reference, dataset, split="test", replay_reference=None):
    """Matched expert-card comparisons; no extra opportunities are hidden by dropping abstentions."""
    from royale.board_tactics import select
    from royale.live_policy import AllDeckPreview, visible_mask
    from royale.placement_diagnostics import start_trace
    from royale.placement_model import PlacementPredictor, reposition
    from royale.vision import Profile
    if split not in ("validation", "test"):
        raise ValueError("Comparisons require a held-out split")
    metadata, data, records = load_dataset(dataset)
    predictor = PlacementPredictor(reference)
    replay = AllDeckPreview(replay_reference.removeprefix("all/")) if replay_reference else None
    profile = Profile.model_validate(metadata["profile"])
    output = {"checkpoint": reference, "dataset": dataset, "split": split,
              "checkpoint_sha256": predictor.digest,
              "replay_policy": replay_reference or "neutral scores, NOT the live replay baseline",
              "raw_ranker": score(predictor.model, data[split], records[split]),
              "controllers": {}, "cases": [], "live_win_rate": None,
              "scope": "Same expert card and board; card-choice accuracy is deliberately not scored."}
    buckets = defaultdict(list)
    for row in records[split]:
        obs, card = row["observation"], row["card"]
        profile.levels = row["levels"]
        mask = visible_mask(obs, profile)
        replay_scores = replay.action_scores(obs, profile) if replay else np.zeros(4610)
        trace = start_trace(profile.deck, replay_scores, mask)
        select(obs, profile, mask, replay_scores, diagnostics=trace)
        proposal = proposal_for_card(trace, card)
        gold = row["tile"][1] * 18 + row["tile"][0]
        choices = {"baseline": None, "learned": None, "hybrid": None}
        details = {}
        expert_allowed = None
        if proposal:
            choices["baseline"] = (proposal["action_id"] - 2) % 576
            slot = sorted(profile.deck).index(card)
            legal = np.flatnonzero(mask[2 + slot * 576:2 + (slot + 1) * 576])
            prior = replay_scores[2 + slot * 576:2 + (slot + 1) * 576]
            for mode in ("learned", "hybrid"):
                profile.placement_mode = mode
                selected, details[mode] = reposition(
                    predictor, obs, profile, proposal["action_id"], mask, replay_scores, trace)
                choices[mode] = (selected - 2) % 576
            expert_scores = np.full(576, -100.)
            expert_scores[gold] = 0
            allowed, _ = rank_tile(card, obs, profile, legal, prior, expert_scores, proposal, "learned")
            expert_allowed = allowed == gold
        for mode, tile in choices.items():
            role_cost = role_costs([VOCABULARY[card]], [gold])[0, tile] if tile is not None else None
            ranged_pass, predicted_hits = None, None
            if tile is not None and row["category"] == "ranged_protection":
                from royale.positioning import ranged_placement_check
                ranged_pass = ranged_placement_check(card, [tile % 18, tile // 18], obs, profile)["allowed"]
            if tile is not None and row["category"] == "spell_impact":
                from royale.spell_targeting import spell_forecast
                forecast = spell_forecast(obs, profile, card, [tile % 18, tile // 18])
                predicted_hits = len(forecast["hit_track_ids"]) if forecast else None
            metric = {"abstained": tile is None, "exact_tile": tile == gold,
                      "fallback": bool(details.get(mode, {}).get("fallback")),
                      "role_cost": float(role_cost) if role_cost is not None else None,
                      "ranged_check_passed": ranged_pass, "predicted_spell_hits": predicted_hits,
                      "expert_passes_constraints": expert_allowed,
                      "distance_tiles": float(np.linalg.norm(GRID[tile] - GRID[gold])) if tile is not None else None,
                      "same_lane": bool((tile % 18 < 9) == (gold % 18 < 9)) if tile is not None else None}
            buckets[(mode, "all")].append(metric)
            buckets[(mode, "card:" + card)].append(metric)
            buckets[(mode, "category:" + row["category"])].append(metric)
        output["cases"].append({
            "battle_id": row["battle_id"], "time": row["time"], "image": row["image"], "card": card,
            "expert_tile": row["tile"], "choices": {k: list(map(int, GRID[t])) if t is not None else None
                                                  for k, t in choices.items()},
            "expert_passes_constraints": expert_allowed,
            "ranker": details,
            "fallback": None if proposal else "card_not_proposed_by_tactics"})
    for (mode, group), rows in buckets.items():
        accepted = [r for r in rows if not r["abstained"]]
        output["controllers"].setdefault(mode, {})[group] = {
            "rows": len(rows), "abstentions": len(rows) - len(accepted),
            "fallbacks": sum(r["fallback"] for r in rows),
            "exact_tile_over_all_rows": sum(r["exact_tile"] for r in rows) / len(rows),
            "mean_distance_on_accepted": float(np.mean([r["distance_tiles"] for r in accepted])) if accepted else None,
            "same_lane_on_accepted": float(np.mean([r["same_lane"] for r in accepted])) if accepted else None,
            "expert_constraint_conflicts": sum(r["expert_passes_constraints"] is False for r in rows)}
        for name in ("role_cost", "ranged_check_passed", "predicted_spell_hits"):
            values = [r[name] for r in accepted if r[name] is not None]
            output["controllers"][mode][group]["mean_" + name] = float(np.mean(values)) if values else None
    return output
