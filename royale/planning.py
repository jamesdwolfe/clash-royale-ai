"""Bounded public-state lookahead in approximate dynamics, never hidden-state cloning."""
from __future__ import annotations

import time

import numpy as np

from royale.board_tactics import select
from royale.simulator import CARDS, DECK, Sandbox, Unit, scripted_action


def public_state(observation, profile, seed=0):
    if sorted(profile.deck) != list(DECK) or not observation.get("board_ready"):
        raise ValueError("Planner requires a readable supported board")
    env = Sandbox(seed, duration=180, overtime=120)
    clock = observation.get("clock") or {}
    if not clock.get("valid") or not 0 <= clock["elapsed"] < 300:
        raise ValueError("Planner clock unavailable")
    env.elapsed = float(clock["elapsed"])
    own = observation.get("hand", [])
    if len(set(own)) != 4 or any(c not in DECK for c in own):
        raise ValueError("Planner hand unavailable")
    env.hands[0] = list(own)
    env.queues[0] = [c for c in DECK if c not in own]
    env.rng.shuffle(env.queues[0])
    next_card = observation.get("next_card")
    if next_card in env.queues[0]:
        env.queues[0].remove(next_card)
        env.queues[0].insert(0, next_card)
    env.elixir[0] = float(observation["elixir"])
    belief = observation.get("opponent_belief") or {}
    interval = belief.get("elixir") or {"lower": 0, "upper": 10}
    env.elixir[1] = float(env.rng.uniform(interval["lower"], interval["upper"]))
    excluded = {c for c, entry in belief.get("cards", {}).items()
                if entry.get("cycle_known") and not entry.get("could_be_in_hand", True)}
    possible = [c for c in DECK if c not in excluded]
    if len(possible) < 4:
        raise ValueError("Inconsistent opponent cycle belief")
    env.hands[1] = list(env.rng.choice(possible, 4, replace=False))
    env.queues[1] = [c for c in DECK if c not in env.hands[1]]
    env.rng.shuffle(env.queues[1])
    for tower in env.towers:
        name = tower.name if tower.side == 0 or tower.name == "king" else (
            "right" if tower.name == "left" else "left")
        reading = (observation.get("towers") or {}).get(("own_" if tower.side == 0 else "enemy_") + name, {})
        if not reading.get("valid") or not reading.get("max_hp"):
            raise ValueError("Planner requires observed tower health and reviewed maxima")
        tower.hp, tower.max_hp = reading["hp"], reading["max_hp"]
    env.units = []
    for entity in observation.get("entities", []):
        if not entity.get("visible"):
            continue
        card = entity.get("card")
        if card not in CARDS or entity.get("team") not in ("own", "enemy"):
            raise ValueError("Planner cannot simulate an unsupported unit")
        spec = CARDS[card]
        x, y = entity["tile"]
        hp = entity.get("health_fraction")
        env.units.append(Unit(len(env.units) + 1, card, int(entity["team"] == "enemy"),
                              x, y, spec.hp * (hp if hp is not None else env.rng.uniform(.4, 1.)),
                              spec.hp, env.elapsed, cooldown=float(env.rng.uniform(0, spec.interval))))
    env.next_id = len(env.units) + 1
    return env


def value(env):
    if env.done:
        return 100 * env.outcome()
    towers = [sum(t.hp / t.max_hp for t in env.towers if t.side == s) for s in (0, 1)]
    material = [sum(CARDS[u.card].cost * u.hp / u.max_hp / CARDS[u.card].count
                    for u in env.units if u.side == s) for s in (0, 1)]
    return 12 * (towers[0] - towers[1]) + .35 * (material[0] - material[1]) + .1 * (env.elixir[0] - env.elixir[1])


def search_worthwhile(observation):
    entities = [e for e in observation.get("entities", []) if e.get("visible")]
    return (any(e.get("team") == "enemy" and e["tile"][1] >= 13 for e in entities)
            or any(e.get("team") == "own" and e["tile"][1] <= 16 for e in entities)
            or any(t.get("valid") and 0 < t.get("hp", 0) <= 600
                   for t in (observation.get("towers") or {}).values()))


def plan(observation, profile, mask, neural_scores, *, budget_ms=40, horizon=2., seed=0):
    if not 0 < budget_ms <= 1000 or not .25 <= horizon <= 10 or horizon * 4 != int(horizon * 4):
        raise ValueError("Invalid bounded planning configuration")
    selected, reason, candidates = select(observation, profile, mask, neural_scores)
    legal = np.flatnonzero(mask & np.isfinite(neural_scores))
    ranked = legal[np.argsort(np.asarray(neural_scores)[legal])[-2:][::-1]]
    actions = list(dict.fromkeys([selected, 0, *map(int, ranked),
                                 *[c["action_id"] for c in candidates]]))[:6]
    started = time.perf_counter()
    scores = {action: [] for action in actions}
    try:
        worlds = [public_state(observation, profile, seed + i) for i in range(3)]
    except ValueError as exc:
        return selected, {"fallback": str(exc), "reason": reason, "evaluated": 0}
    # Every committed round uses the same sampled world for every candidate.
    # A timeout cannot favor an action merely because it was evaluated first.
    for i, world in enumerate(worlds):
        current = {}
        for action in actions:
            if (time.perf_counter() - started) * 1000 >= budget_ms:
                break
            env = world.clone()
            other = scripted_action(env, 1, ("balanced", "pressure", "random")[i])
            env.play(action)
            env.play(other, 1)
            remaining = horizon
            while remaining > 0 and not env.done:
                step = min(.5, remaining)
                env.advance(step)
                remaining -= step
                if remaining > 0 and not env.done:
                    own = scripted_action(env, 0, "balanced")
                    other = scripted_action(env, 1, ("balanced", "pressure", "random")[i])
                    env.play(own)
                    env.play(other, 1)
            current[action] = value(env)
        if len(current) != len(actions) or (time.perf_counter() - started) * 1000 >= budget_ms:
            break
        for action, result in current.items():
            scores[action].append(result)
    completed = len(scores[actions[0]])
    utilities = {a: .5 * min(v) + .5 * float(np.mean(v)) for a, v in scores.items() if v}
    chosen = max(actions, key=lambda a: utilities[a]) if completed else selected
    return chosen, {"evaluated": len(actions) if completed else 0, "response_rounds": completed,
                    "candidate_values": [{"action_id": a, "utility": v} for a, v in utilities.items()],
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "horizon_seconds": horizon, "source": "approximate public-state lookahead",
                    "assumptions": ["starter mirror matchup", "unknown cooldowns and HP sampled",
                                    "opponent resources and hand sampled, not observed"]}
