"""Recurrent actor-critic league training with outcome-selected checkpoints."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from royale import store
from royale.competitive_benchmark import wilson
from royale.competitive_policy import (CONTEXT, SCHEMA, SPATIAL_SCHEMA, V3_SCHEMA, features,
                                       load_model, make_model, tensor_sequence)
from royale.curriculum import OpponentPool, SCENARIOS, apply_scenario
from royale.decision_metrics import DecisionMetrics, aggregate
from royale.demonstrations import load_split
from royale.learning import save_checkpoint
from royale.multideck_learning import choose
from royale.opponent import OpponentBelief
from royale.policy_optimization import (clipped_objective, future_targets, generalized_advantage,
                                       mirror_episode, return_distribution)
from royale.simulator import RULES_HASH, VERSION, VOCABULARY, Sandbox, profile, scripted_action
from royale.sources import check_cancel
from royale.training_observation import ObservationNoise


@dataclass
class Config:
    iterations: int = 20
    games_per_iteration: int = 4
    evaluation_games: int = 10
    bc_steps: int = 0
    demonstrations: str | None = None
    seed: int = 42
    device: str = "cpu"
    hidden: int = 128
    duration: int = 180
    overtime: int = 120
    decision_interval: float = 1.
    learning_rate: float = .0003
    gamma: float = .997
    entropy: float = .01
    perception_dropout: float = .1
    league_size: int = 8
    algorithm: str = "ppo"
    ppo_epochs: int = 3
    clip_ratio: float = .2
    gae_lambda: float = .95
    target_kl: float = .03
    auxiliary_weight: float = .1
    warmup_games: int = 4
    warmup_steps: int = 20
    curriculum: bool = True
    robust_evaluation: bool = True
    mirror_augmentation: bool = True
    frame_drop: float = .05
    timing_jitter: float = .25
    rollout_batch_size: int = 4
    hud_dropout: float = .1
    event_dropout: float = .15
    event_delay: float = .5
    confirmation_delay: float = 2.25
    evaluate_every: int = 1
    architecture: str = SCHEMA
    tactical_defense: str = "allocated"
    initialize: str | None = None
    early_stopping_patience: int = 0
    early_stopping_min_iterations: int = 0

    def validate(self):
        integer_fields = ("iterations", "games_per_iteration", "evaluation_games", "bc_steps", "seed",
                          "hidden", "duration", "overtime", "league_size", "ppo_epochs",
                          "warmup_games", "warmup_steps", "rollout_batch_size", "evaluate_every",
                          "early_stopping_patience", "early_stopping_min_iterations")
        numeric_fields = ("decision_interval", "learning_rate", "gamma", "entropy", "perception_dropout",
                          "clip_ratio", "gae_lambda", "target_kl", "auxiliary_weight", "frame_drop", "timing_jitter",
                          "hud_dropout", "event_dropout", "event_delay", "confirmation_delay")
        if (any(type(getattr(self, k)) is not bool for k in ("curriculum", "robust_evaluation", "mirror_augmentation"))
                or any(type(getattr(self, k)) is not int for k in integer_fields)
                or any(not isinstance(getattr(self, k), (int, float))
                       or not math.isfinite(getattr(self, k)) for k in numeric_fields)):
            raise ValueError("Training counts must be integers and numeric settings finite")
        if (not 1 <= self.iterations <= 10000 or not 1 <= self.games_per_iteration <= 128
                or not 2 <= self.evaluation_games <= 1000 or not 0 <= self.bc_steps <= 100000
                or self.evaluation_games % 2
                or self.hidden not in (64, 128, 256) or not 10 <= self.duration <= 300
                or not 0 <= self.overtime <= 120 or not 0 <= self.seed < 1000000
                or not .25 <= self.decision_interval <= 2 or self.decision_interval * 4 != int(self.decision_interval * 4)
                or not 0 < self.learning_rate <= .01 or not 0 < self.gamma <= 1
                or not 0 <= self.entropy <= .1 or not 0 <= self.perception_dropout <= .5
                or not 1 <= self.league_size <= 32 or self.algorithm not in ("ppo", "a2c")
                or not 1 <= self.ppo_epochs <= 10 or not .01 <= self.clip_ratio <= .5
                or not 0 <= self.gae_lambda <= 1 or not 0 < self.target_kl <= 1
                or not 0 <= self.auxiliary_weight <= 1 or not 0 <= self.warmup_games <= 1000
                or not 0 <= self.warmup_steps <= 10000 or self.warmup_steps and not self.warmup_games
                or not 0 <= self.frame_drop <= .5 or not 0 <= self.timing_jitter <= 1
                or not 1 <= self.rollout_batch_size <= 128 or not 1 <= self.evaluate_every <= 1000
                or not 0 <= self.hud_dropout <= .5 or not 0 <= self.event_dropout <= 1
                or not 0 <= self.event_delay <= 5 or not 0 <= self.confirmation_delay <= 5):
            raise ValueError("Invalid competitive training configuration")
        if self.bc_steps and not self.demonstrations:
            raise ValueError("Expert imitation requires a reviewed demonstration dataset")
        if (not 0 <= self.early_stopping_patience <= 1000
                or not 0 <= self.early_stopping_min_iterations <= self.iterations):
            raise ValueError("Invalid early-stopping settings")
        if self.architecture not in (SCHEMA, V3_SCHEMA, SPATIAL_SCHEMA):
            raise ValueError("Select a supported competitive architecture")
        if self.tactical_defense not in ("capability", "allocated"):
            raise ValueError("Unknown tactical defense ablation")
        if self.device not in ("cpu", "cuda:0") or self.device == "cuda:0" and not torch.cuda.is_available():
            raise ValueError("Requested device unavailable")


def observed(env, side, belief, rng=None, dropout=0., *, return_observation=False, noise=None):
    obs = env.observe(side)
    # Reproduce imperfect observation without ever accessing private resources.
    if noise is not None:
        obs = noise.apply(obs)
    elif rng is not None and dropout:
        obs["entities"] = [e for e in obs["entities"] if rng.random() >= dropout]
        for entity in obs["entities"]:
            entity["tile"] = np.clip(np.array(entity["tile"]) + rng.normal(0, .15, 2), [0, 0], [17, 31]).tolist()
            entity["confidence"] = .8
            entity["position_uncertainty_tiles"] = .6
            if rng.random() < dropout:
                entity["health_fraction"] = None
        obs["events"] = [e for e in obs["events"] if e["side"] == "own"]
        obs["opponent_events_complete"] = False
    obs["opponent_belief"] = belief.observe(obs)
    # Live perception supplies inferred public events as well as the belief summary.
    if noise is not None:
        keys = {(e["side"], e["time"], e["card"], tuple(e.get("tile") or ())) for e in obs["events"]}
        obs["events"] += [dict(e) for e in belief.events
                          if (e["side"], e["time"], e["card"], tuple(e.get("tile") or ())) not in keys]
        obs["events"] = sorted(obs["events"], key=lambda e: e["time"])[-64:]
    return (features(obs, env.profile), obs) if return_observation else features(obs, env.profile)


def scripted_choice(env, side, style, rng=None):
    if style == "tactical":
        from royale.board_tactics import select
        return select(env.observe(side), env.profile, env.legal_mask(side), np.zeros(4610))[0]
    return scripted_action(env, side, style, rng)


@torch.inference_mode()
def rollout(model, opponent, config, seed, side, *, sample=False, cancel=None,
            robust=False, scenario="opening", teacher=False):
    env = Sandbox(seed, duration=config.duration, variation=.1, overtime=config.overtime)
    env.profile.defense_strategy = config.tactical_defense
    apply_scenario(env, scenario, side)
    rng = np.random.default_rng(seed)
    beliefs = [OpponentBelief(env.profile.costs), OpponentBelief(env.profile.costs)]
    hidden = [None, None]
    rows, actions, timestamps, log_probs, values = [], [], [], [], []
    plays, leaked, forced_waits = 0, 0., 0
    diagnostics = DecisionMetrics()
    initial_hp = [sum(max(0., t.hp) for t in env.towers if t.side == player) for player in (0, 1)]
    ready_at = [0., 0.]
    corrupted = sample or robust
    noise = (ObservationNoise(np.random.default_rng(seed + 10000000),
                              entities=config.perception_dropout, hud=config.hud_dropout,
                              events=config.event_dropout, event_delay=config.event_delay)
             if corrupted else None)
    model.eval()
    if not isinstance(opponent, str):
        opponent.eval()
    while not env.done:
        check_cancel(cancel)
        row, observation = observed(env, side, beliefs[side], noise=noise, return_observation=True)
        if env.elapsed < ready_at[side]:
            row["legal"][1:] = False
            forced_waits += 1
        scores, predicted_value, hidden[side] = model(tensor_sequence([row], config.device), hidden[side])
        logits = scores[0, 0]
        own = (scripted_choice(env, side, "tactical", rng) if teacher else
               int(torch.multinomial(logits.exp(), 1)[0]) if sample else int(choose(scores[:, 0])[0]))
        proposed = own
        if not row["legal"][own]:
            own = 0
        diagnostics.observe(observation, row["legal"], proposed, own)
        other_side = 1 - side
        if isinstance(opponent, str):
            other = scripted_choice(env, other_side, opponent, rng)
        else:
            other_row = observed(env, other_side, beliefs[other_side])
            if env.elapsed < ready_at[other_side]:
                other_row["legal"][1:] = False
            other_scores, _, hidden[other_side] = opponent(
                tensor_sequence([other_row], config.device), hidden[other_side])
            other = int(choose(other_scores[:, 0])[0])
        if env.elapsed < ready_at[other_side]:
            other = 0
        rows.append(row)
        actions.append(own)
        timestamps.append(env.elapsed)
        log_probs.append(float(logits[own]))
        values.append(float(predicted_value[0, 0]))
        plays += own >= 2
        # Both policies choose before either action changes the state.
        env.play(own, side)
        env.play(other, other_side)
        for player, action in ((side, own), (other_side, other)):
            if action >= 2:
                ready_at[player] = env.elapsed + config.confirmation_delay
        interval = config.decision_interval
        if corrupted and config.timing_jitter:
            interval = max(.25, round((interval + rng.uniform(-config.timing_jitter, config.timing_jitter)) * 4) / 4)
        if corrupted and rng.random() < config.frame_drop:
            interval = min(4., interval * 2)
        before = env.elapsed
        # Count cap exposure at simulator resolution, including caps reached mid-interval.
        while env.elapsed < before + interval and not env.done:
            capped = env.elixir[side] >= 9.99
            env.advance(.25)
            leaked += .25 if capped else 0.
    final_hp = [sum(max(0., t.hp) for t in env.towers if t.side == player) for player in (0, 1)]
    discounted_returns = env.outcome(side) * config.gamma ** (env.elapsed - np.array(timestamps))
    return {"rows": rows, "actions": actions, "times": timestamps, "end": env.elapsed,
            "outcome": env.outcome(side), "seed": seed, "side": side, "old_log_probs": log_probs,
            "old_values": values, "scenario": scenario, "plays": plays, "elixir_cap_seconds": leaked,
            "forced_waits": forced_waits,
            "tower_hp_difference": final_hp[side] - final_hp[1 - side],
            "tower_damage_dealt": initial_hp[1 - side] - final_hp[1 - side],
            "tower_damage_taken": initial_hp[side] - final_hp[side],
            "discounted_return_mse": float(np.mean((np.array(values) - discounted_returns) ** 2)),
            "decision_metrics": diagnostics.summary()}


def demonstration_episode(episode):
    p = profile()
    p.levels = episode.get("levels", {})
    return {"rows": [features(s["observation"], p) for s in episode["samples"]],
            "actions": [s["action"] for s in episode["samples"]],
            "times": [s["time"] for s in episode["samples"]],
            "end": episode["result"]["time"], "outcome": episode["result"]["outcome"]}


def frozen_copy(model):
    frozen = copy.deepcopy(model).eval().requires_grad_(False)
    frozen.memory.flatten_parameters()
    return frozen


def optimization_batch(episodes, config, *, imitation=False):
    if isinstance(episodes, dict):
        episodes = [episodes]
    if not episodes:
        raise ValueError("Empty training batch")
    behavior = ["old_log_probs" in e for e in episodes]
    if config.algorithm == "ppo" and not imitation and any(behavior) and not all(behavior):
        raise ValueError("Cannot mix on-policy and unrecorded trajectories")
    ppo = config.algorithm == "ppo" and not imitation and all(behavior)
    prepared = []
    for episode in episodes:
        total = len(episode["rows"])
        if not total or not (len(episode["actions"]) == len(episode["times"]) == total):
            raise ValueError("Empty or misaligned training episode")
        dt = np.diff([*episode["times"], episode["end"]])
        if not np.isfinite(dt).all() or (dt <= 0).any() or episode["outcome"] not in (-1, 0, 1):
            raise ValueError("Invalid terminal outcome or action timestamps")
        for row, action in zip(episode["rows"], episode["actions"]):
            if (not isinstance(action, (int, np.integer)) or not 0 <= action < len(row["legal"])
                    or not row["legal"][action]):
                raise ValueError("Training action is illegal under its recorded observation")
        returns = np.array([episode["outcome"] * config.gamma ** (episode["end"] - t)
                            for t in episode["times"]], np.float32)
        advantages = None
        if ppo:
            if (len(episode["old_log_probs"]) != total
                    or not np.isfinite(episode["old_log_probs"]).all()
                    or len(episode.get("old_values", [])) != total):
                raise ValueError("PPO requires finite behavior likelihoods and values for every action")
            rewards = np.zeros(total, np.float32)
            rewards[-1] = config.gamma ** dt[-1] * episode["outcome"]
            advantages, returns = generalized_advantage(rewards, episode["old_values"], dt,
                                                        config.gamma, config.gae_lambda)
        future, mask = future_targets(episode["rows"])
        prepared.append({"episode": episode, "returns": returns, "advantages": advantages,
                         "future": future, "future_mask": mask})
    if ppo:
        pooled = np.concatenate([p["advantages"] for p in prepared])
        if len(pooled) > 1 and pooled.std() > 1e-6:
            for data in prepared:
                data["advantages"] = (data["advantages"] - pooled.mean()) / (pooled.std() + 1e-8)
    return prepared, ppo


def update(model, optimizer, episodes, config, *, imitation=False):
    prepared, ppo = optimization_batch(episodes, config, imitation=imitation)
    model.train()
    total = sum(len(p["episode"]["rows"]) for p in prepared)
    labels = np.concatenate([p["episode"]["actions"] for p in prepared])
    groups = [labels == 0, labels >= 2]
    class_counts = [int(g.sum()) for g in groups]
    class_count = sum(c > 0 for c in class_counts)
    metrics, kls, epochs_completed = [], [], 0
    epochs = config.ppo_epochs if ppo else 1
    for epoch in range(epochs):
        optimizer.zero_grad()
        epoch_kl, epoch_losses = 0., []
        for data in prepared:
            episode, hidden = data["episode"], None
            length = len(episode["rows"])
            # Reset between games and recompute each epoch; detach only TBPTT boundaries.
            for start in range(0, length, 32):
                end = min(start + 32, length)
                weight = (end - start) / total
                x = tensor_sequence(episode["rows"][start:end], config.device)
                scores, values, hidden, auxiliary = model(x, hidden, auxiliary=True)
                hidden = hidden.detach()
                actions = torch.tensor(episode["actions"][start:end], device=config.device)[None]
                targets = torch.as_tensor(data["returns"][start:end], device=config.device)[None]
                selected = scores.gather(-1, actions[..., None]).squeeze(-1)
                if imitation:
                    policy_loss = sum(-selected[mask].sum() / (class_count * count)
                                      for mask, count in zip((actions == 0, actions >= 2), class_counts)
                                      if count) / weight
                elif ppo:
                    old = torch.tensor(episode["old_log_probs"][start:end], device=config.device)[None]
                    advantage = torch.as_tensor(data["advantages"][start:end], device=config.device)[None]
                    policy_loss = clipped_objective(selected, old, advantage, config.clip_ratio)
                    delta = selected.detach() - old
                    epoch_kl += float((delta.exp() - 1 - delta).mean()) * weight
                else:
                    policy_loss = -(selected * (targets - values.detach())).mean()
                value_loss = F.mse_loss(values, targets)
                distribution_loss = -(return_distribution(targets) *
                                      auxiliary["outcome_logits"].log_softmax(-1)).sum(-1).mean()
                entropy = -(scores.exp() * scores).sum(-1).mean()
                dynamics_loss = values.sum() * 0
                count = min(end, length - 1) - start
                if count > 0 and config.auxiliary_weight:
                    predicted = model.predict_next(auxiliary["memory"][:, :count], actions[:, :count],
                                                    x["deck"][:, :count])
                    target = torch.as_tensor(data["future"][start + 1:start + count + 1],
                                             device=config.device)[None]
                    mask = torch.as_tensor(data["future_mask"][start + 1:start + count + 1],
                                           device=config.device)[None]
                    if mask.any():
                        dynamics_loss = (predicted - target).square()[mask].mean()
                loss = (policy_loss + .5 * value_loss + .1 * distribution_loss
                        + config.auxiliary_weight * dynamics_loss
                        - (0 if imitation else config.entropy) * entropy) * weight
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite policy optimization loss")
                loss.backward()
                epoch_losses.append(float(loss.detach()))
        kls.append(epoch_kl)
        if ppo and epoch_kl > config.target_kl:
            optimizer.zero_grad()
            break
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if not torch.isfinite(norm):
            raise ValueError("Nonfinite policy gradient")
        optimizer.step()
        epochs_completed += 1
        metrics.append(sum(epoch_losses))
    model.optimization_metrics = {"epochs": epochs_completed, "approximate_kl": max(kls),
                                  "kl_stopped": epochs_completed < epochs,
                                  "episodes": len(prepared), "decisions": total,
                                  "advantage_normalization": "rollout_batch" if ppo else None}
    return float(np.mean(metrics)) if metrics else 0.


def evaluate(model, frozen, config, seed_base, cancel=None, *, robust=False, progress=None):
    results = []
    opponents = ["balanced", "pressure", "random", frozen, "tactical"]
    for i in range(config.evaluation_games):
        # Paired starting seeds, with both policy sides represented.
        seed = seed_base + i // 2
        opponent = opponents[(i // 2) % len(opponents)]
        episode = rollout(model, opponent, config, seed, i % 2, cancel=cancel, robust=robust)
        results.append({"seed": seed, "side": i % 2, "outcome": episode["outcome"],
                        "plays": episode["plays"], "decisions": len(episode["actions"]),
                        "forced_waits": episode["forced_waits"],
                        "elixir_cap_seconds": episode["elixir_cap_seconds"],
                        "tower_hp_difference": episode["tower_hp_difference"],
                        "tower_damage_dealt": episode["tower_damage_dealt"],
                        "tower_damage_taken": episode["tower_damage_taken"],
                        "discounted_return_mse": episode["discounted_return_mse"],
                        "decision_metrics": episode["decision_metrics"],
                        "opponent": opponent if isinstance(opponent, str) else "frozen-initial"})
        if progress:
            progress(stage="evaluating", game=i + 1, games=config.evaluation_games,
                     observation_mode="noisy" if robust else "clean", seed_base=seed_base)
    wins = sum(r["outcome"] == 1 for r in results)
    draws = sum(r["outcome"] == 0 for r in results)
    groups = {}
    for name in dict.fromkeys(r["opponent"] for r in results):
        outcomes = [r["outcome"] for r in results if r["opponent"] == name]
        wins_for_group = sum(o == 1 for o in outcomes)
        groups[name] = {"games": len(outcomes), "wins": wins_for_group,
                        "draws": sum(o == 0 for o in outcomes),
                        "losses": sum(o == -1 for o in outcomes),
                        "win_rate": wins_for_group / len(outcomes),
                        "score": float(np.mean(outcomes) + 1) / 2,
                        "wilson_95": wilson(wins_for_group, len(outcomes))}
    rng = np.random.default_rng(seed_base)
    bootstrap = np.zeros(2000)
    enough_pairs = True
    for name in groups:
        pairs = [(results[i]["outcome"] + results[i + 1]["outcome"] + 2) / 4
                 for i in range(0, len(results), 2) if results[i]["opponent"] == name]
        enough_pairs &= len(pairs) >= 2
        bootstrap += rng.choice(pairs, (2000, len(pairs)), replace=True).mean(1) * groups[name]["games"] / len(results)
    strong = [r for r in results if r["opponent"] in ("balanced", "pressure", "tactical")]
    return {"games": len(results), "wins": wins, "draws": draws, "losses": len(results) - wins - draws,
            "score": (wins + .5 * draws) / len(results), "win_rate": wins / len(results),
            "wilson_95": wilson(wins, len(results)),
            "strong_opponent_score": float(np.mean([(r["outcome"] + 1) / 2 for r in strong])),
            "worst_opponent_score": min(g["score"] for g in groups.values()),
            "paired_score_interval_95": np.quantile(bootstrap, [.025, .975]).tolist() if enough_pairs else None,
            "opponents": groups, "observation_mode": "noisy" if robust else "clean",
            "play_fraction": sum(r["plays"] for r in results) / max(1, sum(r["decisions"] for r in results)),
            "forced_wait_fraction": sum(r["forced_waits"] for r in results) / max(1, sum(r["decisions"] for r in results)),
            "mean_elixir_cap_seconds": float(np.mean([r["elixir_cap_seconds"] for r in results])),
            "diagnostics": aggregate(results),
            "matches": results, "scope": "approximate simulator only", "live_win_rate": None,
            "interval_note": "Descriptive only: Wilson treats games as independent; paired bootstrap "
                             "resamples seed pairs within opponent strata; omitted unless every stratum "
                             "has at least two pairs"}


def selection_key(clean, noisy):
    strong = [report["strong_opponent_score"] for report in (clean, noisy)]
    overall = [report["score"] for report in (clean, noisy)]
    hp = [report.get("diagnostics", {}).get("mean_tower_hp_difference", 0.) for report in (clean, noisy)]
    return min(strong), float(np.mean(strong)), min(overall), float(np.mean(overall)), min(hp)


@torch.inference_mode()
def demonstration_metrics(model, episodes, config):
    losses, errors = [], []
    model.eval()
    for episode in episodes:
        data = demonstration_episode(episode)
        scores, values, _ = model(tensor_sequence(data["rows"], config.device))
        targets = torch.tensor(data["actions"], device=config.device)
        losses.append(float(F.nll_loss(scores[0], targets)))
        errors.append(float((values - data["outcome"]).square().mean()))
    return {"episodes": len(episodes), "cross_entropy": float(np.mean(losses)),
            "outcome_mse": float(np.mean(errors)), "not_a_win_rate": True}


def train(config, progress=None, cancel=None):
    config.validate()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model = make_model(config.hidden, schema=config.architecture).to(config.device)
    parent = None
    if config.initialize:
        model, parent = load_model(config.initialize, config.device)
        if (parent["schema"] != config.architecture or parent["hidden"] != config.hidden or parent.get("seed") != config.seed
                or parent.get("demonstrations") != config.demonstrations):
            raise ValueError("Initialization requires matching architecture, seed and demonstration dataset lineage")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    demonstrations = load_split(config.demonstrations, "train") if config.demonstrations else []
    run_id = store.identifier("competitive")
    directory = store.WORKSPACE / "competitive-runs" / run_id
    directory.mkdir(parents=True)
    run = {"id": run_id, "created_at": store.utc(), "status": "running", "config": asdict(config),
           "schema": config.architecture, "rules_hash": RULES_HASH, "simulator": VERSION, "live_compatible": False,
           "algorithm": "recurrent " + config.algorithm + " + optional reviewed BC and synthetic tactical warmup",
           "selection": "worst/mean strong-opponent clean/noisy score, overall, then worst HP margin; test never selects",
           "stopped_early": False, "stop_reason": None,
           "history": [], "limitations": ["unverified approximate dynamics", "starter action deck",
                                         "not evidence of competitive live strength"]}
    if config.demonstrations:
        source = store.contained(store.WORKSPACE / "demonstrations", config.demonstrations) / "manifest.json"
        run["demonstrations_manifest_sha256"] = store.sha256(source)
    store.atomic_json(directory / "run.json", run)
    if progress:
        progress(stage="starting", run_id=run_id, config=asdict(config))
    started = time.perf_counter()
    try:
        frozen = frozen_copy(model)
        validation_seed, test_seed = config.seed + 2000000, config.seed + 4000000
        run["initial_validation"] = evaluate(model, frozen, config, validation_seed, cancel, progress=progress)
        run["initial_robust_validation"] = (evaluate(model, frozen, config, validation_seed, cancel,
                                                     robust=True, progress=progress)
                                            if config.robust_evaluation else run["initial_validation"])
        best_score = selection_key(run["initial_validation"], run["initial_robust_validation"])
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_step = -1
        run["validation"], run["robust_validation"] = run["initial_validation"], run["initial_robust_validation"]

        def save_best():
            save_checkpoint(directory / "best.pt", {
                "schema": config.architecture, "rules_hash": RULES_HASH, "vocabulary": VOCABULARY,
                "context_features": CONTEXT, "hidden": config.hidden, "model": best_state,
                "step": best_step, "live_compatible": False, "demonstrations": config.demonstrations,
                "seed": config.seed, "initialization": config.initialize})
            run.update(best_step=best_step, elapsed_seconds=time.perf_counter() - started)
            store.atomic_json(directory / "run.json", run)

        save_best()
        if config.warmup_games and config.warmup_steps:
            lessons = []
            for i in range(config.warmup_games):
                check_cancel(cancel)
                lessons.append(rollout(model, ("balanced", "pressure", "tactical")[i % 3], config,
                                       config.seed + 6000000 + i, i % 2, teacher=True,
                                       scenario=SCENARIOS[i % len(SCENARIOS)], cancel=cancel))
                if progress:
                    progress(stage="tactical_lessons", game=i + 1, games=config.warmup_games)
            priorities = np.ones(len(lessons))
            for step in range(config.warmup_steps):
                check_cancel(cancel)
                i = int(rng.choice(len(lessons), p=priorities / priorities.sum()))
                lesson = lessons[i]
                if config.mirror_augmentation and rng.random() < .5:
                    lesson = mirror_episode(lesson)
                loss = update(model, optimizer, lesson, config, imitation=True)
                priorities[i] = 1 + min(10., max(0., loss))
                if progress and (step + 1) % 10 == 0:
                    progress(stage="warmup", step=step + 1, total=config.warmup_steps, loss=loss)
            run["warmup"] = {"episodes": len(lessons), "steps": config.warmup_steps,
                             "source": "synthetic scripted tactical lessons, not human experts",
                             "scenario_counts": {s: sum(e["scenario"] == s for e in lessons) for s in SCENARIOS},
                             "final_sampling_weights": priorities.tolist()}
        expert_priorities = np.ones(len(demonstrations))
        for step in range(config.bc_steps):
            check_cancel(cancel)
            index = int(rng.choice(len(demonstrations), p=expert_priorities / expert_priorities.sum()))
            episode = demonstrations[index]
            episode = demonstration_episode(episode)
            if config.mirror_augmentation and rng.random() < .5:
                episode = mirror_episode(episode)
            loss = update(model, optimizer, episode, config, imitation=True)
            expert_priorities[index] = 1 + min(10., max(0., loss))
        if config.bc_steps:
            run["expert_sampling"] = {"method": "bounded recent-loss priority over training episodes only",
                                      "weights": expert_priorities.tolist()}
        league = {"initial": frozen, "warmup": frozen_copy(model)}
        pool = OpponentPool(["balanced", "pressure", "random", "tactical", *league])

        def checkpoint_candidate(step):
            nonlocal best_score, best_state, best_step
            clean = evaluate(model, frozen, config, validation_seed, cancel, progress=progress)
            noisy = evaluate(model, frozen, config, validation_seed, cancel, robust=True,
                             progress=progress) if config.robust_evaluation else clean
            key = selection_key(clean, noisy)
            if key > best_score:
                best_score, best_step = key, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                run["validation"], run["robust_validation"] = clean, noisy
                save_best()
            return clean, noisy

        checkpoint_candidate(0)
        checks_without_improvement = 0
        for iteration in range(1, config.iterations + 1):
            losses, outcomes, optimization = [], [], []
            batch = []
            for game in range(config.games_per_iteration):
                check_cancel(cancel)
                name = pool.sample(rng)
                number = (iteration - 1) * config.games_per_iteration + game
                scenario = (SCENARIOS[number % len(SCENARIOS)]
                            if config.curriculum and iteration <= max(1, config.iterations // 2) else "opening")
                episode = rollout(model, league.get(name, name), config,
                                  config.seed + number, number % 2, sample=True, cancel=cancel, scenario=scenario)
                batch.append(episode)
                outcomes.append(episode["outcome"])
                if progress:
                    progress(stage="rollout", iteration=iteration, total=config.iterations,
                             game=game + 1, games=config.games_per_iteration, outcome=episode["outcome"])
                pool.record(name, episode["outcome"])
                if len(batch) == config.rollout_batch_size or game + 1 == config.games_per_iteration:
                    losses.append(update(model, optimizer, batch, config))
                    optimization.append(model.optimization_metrics)
                    batch.clear()
            evaluated = iteration % config.evaluate_every == 0 or iteration == config.iterations
            validation, robust = checkpoint_candidate(iteration) if evaluated else (None, None)
            if evaluated:
                checks_without_improvement = 0 if best_step == iteration else checks_without_improvement + 1
            name = f"generation-{iteration}"
            league[name] = frozen_copy(model)
            pool.add(name)
            while len(league) > config.league_size + 1:
                oldest = next(key for key in league if key != "initial")
                del league[oldest]
                pool.remove(oldest)
            point = {"iteration": iteration, "loss": float(np.mean(losses)),
                     "training_outcomes": outcomes, "validation_score": validation["score"] if evaluated else None,
                     "robust_validation_score": robust["score"] if evaluated else None,
                     "strong_validation_score": validation["strong_opponent_score"] if evaluated else None,
                     "league_members": len(league), "evaluated": evaluated,
                     "validation": validation, "robust_validation": robust,
                     "checks_without_improvement": checks_without_improvement,
                     "optimization": optimization}
            run["history"].append(point)
            run["opponent_sampling"] = pool.summary()
            run.update(step=iteration, best_step=best_step)
            store.atomic_json(directory / "run.json", run)
            if progress:
                progress(**point)
            if (evaluated and config.early_stopping_patience
                    and iteration >= config.early_stopping_min_iterations
                    and checks_without_improvement >= config.early_stopping_patience):
                run.update(stopped_early=iteration < config.iterations, stop_reason="validation_plateau")
                break
        model.load_state_dict(best_state)
        run["selection_frozen_at"] = store.utc()
        store.atomic_json(directory / "run.json", run)
        run["test"] = evaluate(model, frozen, config, test_seed, cancel, progress=progress)
        if config.robust_evaluation:
            run["robust_test"] = evaluate(model, frozen, config, test_seed, cancel, robust=True, progress=progress)
        if config.demonstrations:
            run["expert_validation"] = demonstration_metrics(model, load_split(config.demonstrations, "validation"), config)
            run["expert_test"] = demonstration_metrics(model, load_split(config.demonstrations, "test"), config)
        checkpoint = {"schema": config.architecture, "rules_hash": RULES_HASH, "vocabulary": VOCABULARY,
                      "context_features": CONTEXT, "hidden": config.hidden, "model": best_state,
                      "step": best_step, "live_compatible": False, "demonstrations": config.demonstrations,
                      "seed": config.seed,
                      "initialization": config.initialize}
        save_checkpoint(directory / "best.pt", checkpoint)
        for index, member in enumerate([frozen, *league.values()]):
            name = "initial" if index == 0 else f"league-{index}"
            save_checkpoint(directory / (name + ".pt"),
                            {**checkpoint, "step": None, "role": "frozen-opponent",
                             "model": {k: v.detach().cpu().clone() for k, v in member.state_dict().items()}})
        run["frozen_opponents"] = ["initial.pt", *[f"league-{i + 1}.pt" for i in range(len(league))]]
        run.update(status="completed", best_step=best_step, elapsed_seconds=time.perf_counter() - started)
        run["stop_reason"] = run["stop_reason"] or "iteration_limit"
    except BaseException as exc:
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else
                   "cancelled" if cancel is not None and cancel.is_set() else "failed", error=str(exc))
        raise
    finally:
        store.atomic_json(directory / "run.json", run)
    return run
