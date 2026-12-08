"""Board attention + recurrent memory, trained only on explicitly synthetic sandbox games."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from royale import store
from royale.board_state import encode_board
from royale.learning import save_checkpoint
from royale.multideck_learning import choose
from royale.simulator import CARDS, DECK, RULES_HASH, VERSION, VOCABULARY, Sandbox, scripted_action
from royale.sources import check_cancel

SCHEMA = "sandbox-board-gru-v1"


def features(env, side=0):
    observation = env.observe(side)
    # Float32 normalization can round 3.999999 elixir up to four. Preserve the
    # conservative integer affordability used by the runtime legal mask.
    observation["elixir"] = math.floor(observation["elixir"])
    encoded = encode_board(observation, env.profile, VOCABULARY)
    encoded["deck"] = np.array([VOCABULARY[c] for c in sorted(env.profile.deck)], dtype=np.int64)
    return encoded


def properties(vocabulary):
    result = np.zeros((len(vocabulary), 14), np.float32)
    for card, token in vocabulary.items():
        if card in CARDS:
            s = CARDS[card]
            result[token] = [s.cost / 10, s.hp / 3000, s.damage / 600, s.interval / 3,
                             s.speed / 2, s.reach / 8, s.count / 5, s.air, s.hits_air,
                             s.buildings_only, s.spell, s.radius / 5, s.delay / 3, 1]
    return result


class BoardPolicy(nn.Module):
    """Shared card properties, spatial attention, GRU memory, policy and outcome-value heads."""
    def __init__(self, vocabulary=VOCABULARY, hidden=128, context_features=0):
        super().__init__()
        self.hidden_size = hidden
        self.cards = nn.Embedding(len(vocabulary), 32, padding_idx=0)
        self.register_buffer("card_properties", torch.tensor(properties(vocabulary)))
        self.properties = nn.Linear(14, 32, bias=False)
        self.context_features = context_features
        self.global_encoder = nn.Sequential(nn.Linear(32 + 8 * 32 + context_features, hidden),
                                            nn.LayerNorm(hidden), nn.SiLU())
        self.entity_encoder = nn.Sequential(nn.Linear(42, hidden), nn.SiLU())
        self.attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.memory = nn.GRU(hidden * 2, hidden, batch_first=True)
        self.gate = nn.Linear(hidden, 2)
        self.slot = nn.Linear(hidden + 32, 1)
        self.tile = nn.Sequential(nn.Linear(hidden + 32, hidden), nn.SiLU(), nn.Linear(hidden, 576))
        self.value = nn.Linear(hidden, 1)

    def embed(self, ids):
        return self.cards(ids) + self.properties(self.card_properties[ids])

    def forward(self, batch, hidden=None):
        # All inputs have [batch, time, ...]; an explicit null token handles empty boards.
        b, t = batch["board"].shape[:2]
        deck = self.embed(batch["deck"])
        inputs = [batch["board"], deck.flatten(-2)]
        if self.context_features:
            inputs.append(batch["context"])
        state = self.global_encoder(torch.cat(inputs, -1))
        entities = self.entity_encoder(torch.cat((batch["entities"], self.embed(batch["entity_cards"])), -1))
        entities = entities.reshape(b * t, 32, -1)
        entities = torch.cat((entities, torch.zeros_like(entities[:, :1])), 1)
        missing = batch["entities"][..., 8].reshape(b * t, 32) == 0
        missing = torch.cat((missing, torch.zeros((b * t, 1), dtype=torch.bool, device=missing.device)), 1)
        attended, _ = self.attention(state.reshape(b * t, 1, -1), entities, entities,
                                    key_padding_mask=missing, need_weights=False)
        memory, hidden = self.memory(torch.cat((state, attended.reshape(b, t, -1)), -1), hidden)
        joint = torch.cat((memory[:, :, None].expand(-1, -1, 8, -1), deck), -1)
        gate = self.gate(memory).log_softmax(-1)
        plays = (gate[..., 1, None, None] + self.slot(joint).squeeze(-1).log_softmax(-1)[..., None]
                 + self.tile(joint).log_softmax(-1))
        scores = torch.cat((gate[..., :1], torch.full_like(gate[..., :1], -1e9), plays.flatten(-2)), -1)
        legal = batch["legal"] if "legal" in batch else legal_masks(batch["board"])
        scores = scores.masked_fill(~legal, -1e9).log_softmax(-1)
        return scores, self.value(memory).squeeze(-1).tanh(), hidden


def legal_masks(board):
    """Same conservative starter deployment geometry as visible_mask; no hidden resources."""
    home = torch.zeros((32, 18), dtype=torch.bool, device=board.device)
    home[18:31, 1:17] = True
    home[24:27, 2:5] = home[24:27, 13:16] = home[27:31, 7:11] = False
    positions = torch.stack([torch.ones_like(home) if CARDS[c].spell else home for c in DECK]).flatten(1)
    costs = torch.tensor([CARDS[c].cost for c in DECK], device=board.device)
    valid = (board[..., 4] > .5) & (board[..., 5] > .5) & (board[..., 6] > .5)
    cards = (board[..., 8:16] > .5) & (board[..., 3, None] * 10 + 1e-5 >= costs)
    plays = (cards[..., None] & positions & valid[..., None, None]).flatten(-2)
    return torch.cat((torch.ones_like(valid[..., None]), torch.zeros_like(valid[..., None]), plays), -1)


def collect(games, seed_base, duration, progress=None, cancel=None):
    records, episode_ids, actions, outcomes, ranges = {}, [], [], [], []
    for game in range(games):
        check_cancel(cancel)
        env = Sandbox(seed_base + game, duration=duration, variation=.1)
        styles = ("balanced", ("pressure", "balanced", "random")[game % 3])
        per_side = [[], []]
        while not env.done:
            check_cancel(cancel)
            chosen = [scripted_action(env, side, styles[side]) for side in (0, 1)]
            # Record both perspectives before either simultaneous decision is applied.
            for side in (0, 1):
                per_side[side].append((features(env, side), chosen[side]))
            env.play(chosen[0], 0)
            env.play(chosen[1], 1)
            env.advance(2.)
        for side, episode in enumerate(per_side):
            start = len(actions)
            for observation, action in episode:
                for key, value in observation.items():
                    records.setdefault(key, []).append(value)
                actions.append(action)
                outcomes.append(env.outcome(side))
                episode_ids.append(seed_base + game)
            ranges.append((start, len(actions)))
        if progress and (game + 1) % max(1, games // 20) == 0:
            progress(stage="simulation", games=game + 1, total_games=games)
    result = {k: np.stack(v) for k, v in records.items()}
    result.update(action=np.array(actions, np.int64), outcome=np.array(outcomes, np.float32),
                  episode=np.array(episode_ids, np.int64), ranges=np.array(ranges, np.int64))
    return result


def batch(data, starts, length, device):
    indices = np.array([np.minimum(np.arange(start, start + length), end - 1)
                        for start, end in starts])
    valid = np.array([np.arange(start, start + length) < end for start, end in starts])
    keys = ("board", "entities", "entity_cards", "deck", "action", "outcome")
    result = {k: torch.as_tensor(data[k][indices], device=device) for k in keys}
    result["valid"] = torch.as_tensor(valid, device=device)
    return result


@torch.inference_mode()
def evaluate_rows(model, data, device, length=16):
    model.eval()
    loss_sum, value_sum, count, plays, card_correct = 0., 0., 0, 0, 0
    windows = [(s, end) for start, end in data["ranges"] for s in range(start, end, length)]
    for i in range(0, len(windows), 32):
        x = batch(data, windows[i:i + 32], length, device)
        logp, value, _ = model(x)
        valid = x["valid"]
        target = x["action"][valid]
        pred = choose(logp[valid])
        loss_sum += F.nll_loss(logp[valid], target, reduction="sum").item()
        value_sum += ((value[valid] - x["outcome"][valid])**2).sum().item()
        is_play = target >= 2
        card_correct += ((pred >= 2) & is_play & ((pred - 2) // 576 == (target - 2) // 576)).sum().item()
        plays += is_play.sum().item()
        count += len(target)
    return {"rows": count, "cross_entropy": loss_sum / count, "outcome_mse": value_sum / count,
            "card_accuracy_on_scripted_plays": card_correct / max(1, plays),
            "source": "held-out synthetic games, not real replays"}


class SandboxAgent:
    """Simulation-only loader; this class is never accepted by the live controller."""
    def __init__(self, reference, device="cpu"):
        if reference == "latest":
            runs = sorted((store.WORKSPACE / "board-runs").glob("*/run.json"), reverse=True)
            completed = [p for p in runs if store.read_json(p).get("status") == "completed"]
            if not completed:
                raise ValueError("No completed board run; use sim-train first")
            reference = completed[0].parent.name
        directory = store.contained(store.WORKSPACE / "board-runs", reference.removesuffix("/best.pt"))
        path = directory / "best.pt"
        if store.read_json(directory / "run.json", {}).get("status") != "completed":
            raise ValueError("Select a completed, evaluated sandbox run")
        integrity = store.read_json(directory / "best.sha256.json", {})
        if not path.exists() or store.sha256(path) != integrity.get("sha256"):
            raise ValueError("Board checkpoint integrity failure")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint.get("schema") != SCHEMA or checkpoint.get("rules_hash") != RULES_HASH
                or checkpoint.get("vocabulary") != VOCABULARY or checkpoint.get("live_compatible") is not False):
            raise ValueError("Sandbox checkpoint schema/rules mismatch")
        self.device = device
        self.model = BoardPolicy(hidden=checkpoint["hidden"]).to(device).eval()
        self.model.load_state_dict(checkpoint["model"])

    @torch.inference_mode()
    def act(self, env, hidden=None):
        x = {k: torch.as_tensor(v, device=self.device)[None, None] for k, v in features(env).items()}
        logp, _, hidden = self.model(x, hidden)
        return int(choose(logp[:, 0])[0]), hidden


@torch.inference_mode()
def evaluate_matches(model, device, seeds, duration, cancel=None):
    model.eval()
    results = []
    for seed in seeds:
        check_cancel(cancel)
        env, hidden = Sandbox(seed, duration=duration, variation=.1), None
        opponent = ("balanced", "pressure", "random")[seed % 3]
        while not env.done:
            check_cancel(cancel)
            x = {k: torch.as_tensor(v, device=device)[None, None] for k, v in features(env).items()}
            logp, _, hidden = model(x, hidden)
            own = int(choose(logp[:, 0])[0])
            other = scripted_action(env, 1, opponent)
            env.play(own)
            env.play(other, 1)
            env.advance(2.)
        results.append({"seed": seed, "opponent": opponent, "outcome": env.outcome()})
    return {"games": len(results), "wins": sum(r["outcome"] == 1 for r in results),
            "draws": sum(r["outcome"] == 0 for r in results), "losses": sum(r["outcome"] == -1 for r in results),
            "matches": results, "scope": "approximate simulator only", "live_win_rate": None}


@dataclass
class Config:
    games: int = 500
    steps: int = 1000
    seed: int = 42
    device: str = "cuda:0"
    hidden: int = 128
    batch_size: int = 32
    sequence: int = 16
    duration: int = 180
    evaluation_games: int = 12

    def validate(self):
        if (not 4 <= self.games <= 10000 or not 1 <= self.steps <= 1000000
                or not 1 <= self.batch_size <= 128 or not 2 <= self.sequence <= 32
                or self.hidden not in (64, 128, 256) or not 10 <= self.duration <= 300
                or not 1 <= self.evaluation_games <= 1000 or not 0 <= self.seed < 1000000):
            raise ValueError("Invalid board-training configuration")
        if self.device not in ("cpu", "cuda:0") or self.device == "cuda:0" and not torch.cuda.is_available():
            raise ValueError("Requested training device is unavailable")


def train(config, progress=None, cancel=None):
    config.validate()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    run_id = store.identifier("board")
    directory = store.WORKSPACE / "board-runs" / run_id
    directory.mkdir(parents=True)
    started = time.monotonic()
    run = {"id": run_id, "created_at": store.utc(), "status": "running", "config": asdict(config),
           "schema": SCHEMA, "simulator": VERSION, "rules_hash": RULES_HASH,
           "device_name": torch.cuda.get_device_name(0) if config.device == "cuda:0" else "CPU",
           "live_compatible": False, "supervision": "scripted imitation + terminal simulator outcome regression",
           "limitations": ["approximate unvalidated mechanics", "eight supported starter cards",
                           "not expert demonstrations", "not PPO/self-play or professional-level strength"]}
    store.atomic_json(directory / "run.json", run)
    try:
        populations = {}
        sizes = {"train": config.games, "validation": max(4, config.games // 10),
                 "test": max(4, config.games // 10)}
        for split, offset in (("train", 0), ("validation", 1000000), ("test", 2000000)):
            data = collect(sizes[split], config.seed + offset, config.duration, progress, cancel)
            populations[split] = data
            np.savez_compressed(directory / f"{split}.npz", **data)
        run["dataset"] = {s: {"games": sizes[s], "perspectives": len(d["ranges"]), "rows": len(d["action"]),
                              "sha256": store.sha256(directory / f"{s}.npz")}
                          for s, d in populations.items()}
        run["split_policy"] = "disjoint seed ranges; both perspectives of a game stay together"
        store.atomic_json(directory / "run.json", run)
        model = BoardPolicy(hidden=config.hidden).to(config.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        train_data = populations["train"]
        best, best_state, best_step = float("inf"), None, 0
        for step in range(1, config.steps + 1):
            check_cancel(cancel)
            model.train()
            ranges = train_data["ranges"][rng.integers(len(train_data["ranges"]), size=config.batch_size)]
            starts = [(int(rng.integers(start, max(start + 1, end - config.sequence + 1))), int(end))
                      for start, end in ranges]
            x = batch(train_data, starts, config.sequence, config.device)
            logp, value, _ = model(x)
            valid = x["valid"]
            targets = x["action"][valid]
            losses = F.nll_loss(logp[valid], targets, reduction="none")
            pools = [losses[targets == 0], losses[targets >= 2]]
            policy_loss = torch.stack([p.mean() for p in pools if p.numel()]).mean()
            value_loss = F.mse_loss(value[valid], x["outcome"][valid])
            loss = policy_loss + .25 * value_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step % max(1, config.steps // 10) == 0 or step == config.steps:
                metrics = evaluate_rows(model, populations["validation"], config.device, config.sequence)
                if metrics["cross_entropy"] < best:
                    best, best_step = metrics["cross_entropy"], step
                    best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                    run["validation"] = metrics
                run.update(step=step, best_step=best_step)
                store.atomic_json(directory / "run.json", run)
                if progress:
                    progress(stage="training", step=step, fraction=step / config.steps,
                             loss=float(loss.detach()), validation=metrics)
        model.load_state_dict(best_state)
        checkpoint = {"schema": SCHEMA, "rules_hash": RULES_HASH, "vocabulary": VOCABULARY,
                      "hidden": config.hidden, "model": best_state, "step": best_step,
                      "live_compatible": False}
        save_checkpoint(directory / "best.pt", checkpoint)
        run["test"] = evaluate_rows(model, populations["test"], config.device, config.sequence)
        run["simulation_evaluation"] = evaluate_matches(
            model, config.device, range(config.seed + 3000000,
                                        config.seed + 3000000 + config.evaluation_games),
            config.duration, cancel)
        run.update(status="completed", step=config.steps, best_step=best_step,
                   elapsed_seconds=time.monotonic() - started)
    except Exception as exc:
        run.update(status="cancelled" if cancel is not None and cancel.is_set() else "failed", error=str(exc))
        raise
    finally:
        store.atomic_json(directory / "run.json", run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(train(Config(**vars(args)), progress=lambda **p: print(json.dumps(p), flush=True)), indent=2))


if __name__ == "__main__":
    main()
