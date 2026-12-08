"""Deterministic research sandbox. Approximate mechanics, NOT the Clash Royale engine."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from royale.spell_targeting import SPELL_DELAYS, SPELL_RADII, spell_targets

VERSION = "oracle-sandbox-v2"


@dataclass(frozen=True)
class Card:
    cost: int
    hp: float = 0
    damage: float = 0
    interval: float = 1
    speed: float = 0
    reach: float = 1
    count: int = 1
    air: bool = False
    hits_air: bool = False
    buildings_only: bool = False
    spell: bool = False
    radius: float = 0
    delay: float = 1
    projectile_speed: float = 0
    collision_radius: float = .35
    building: bool = False
    lifetime: float = 0


# Hand-authored research parameters, not verified patch/level statistics.
CARDS = {
    "knight": Card(3, 900, 110, 1.2, .9),
    "archers": Card(3, 220, 65, 1.1, .9, 5, 2, hits_air=True, projectile_speed=12),
    "minions": Card(3, 190, 70, 1, 1.3, 1.5, 3, air=True, hits_air=True),
    "arrows": Card(3, damage=250, spell=True, hits_air=True,
                   radius=SPELL_RADII["arrows"], delay=SPELL_DELAYS["arrows"]),
    "fireball": Card(4, damage=500, spell=True, hits_air=True,
                     radius=SPELL_RADII["fireball"], delay=SPELL_DELAYS["fireball"]),
    "giant": Card(5, 2400, 150, 1.5, .65, buildings_only=True),
    "mini-pekka": Card(4, 850, 420, 1.6, 1.2),
    "musketeer": Card(4, 500, 150, 1.1, .9, 6, hits_air=True, projectile_speed=14),
    "cannon": Card(3, 700, 130, .9, 0, 5.5, building=True, lifetime=30, projectile_speed=14),
}
DECK = tuple(sorted(set(CARDS) - {"cannon"}))
VOCABULARY = {"<pad>": 0, "<ability>": 1, "<unknown>": 2,
              **{card: i + 3 for i, card in enumerate(sorted(CARDS))}}
RULES_HASH = hashlib.sha256(json.dumps(
    {"version": VERSION, "cards": {k: asdict(v) for k, v in CARDS.items()},
     "engine": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    sort_keys=True).encode()).hexdigest()


def profile(deck=DECK):
    if len(deck) != 8 or len(set(deck)) != 8 or set(deck) - CARDS.keys():
        raise ValueError("Sandbox supports eight-card decks from its catalog; other mechanics are unsupported")
    return SimpleNamespace(deck=list(deck), costs={c: CARDS[c].cost for c in deck},
                           levels={c: 0 for c in deck}, spells=[c for c in deck if CARDS[c].spell],
                           spell_delays={c: CARDS[c].delay for c in deck if CARDS[c].spell},
                           card_rules={}, ability_card=None, ability_region=None)


def flip(point):
    return 17 - point[0], 31 - point[1]


@dataclass
class Unit:
    id: int
    card: str
    side: int
    x: float
    y: float
    hp: float
    max_hp: float
    ready_at: float
    cooldown: float = 0
    target: tuple | None = None
    vx: float = 0
    vy: float = 0


@dataclass
class Tower:
    name: str
    side: int
    x: float
    y: float
    hp: float
    max_hp: float
    cooldown: float = 0
    target: int | None = None


class Sandbox:
    """Two-player seeded environment; public observations exclude opponent hand/elixir."""
    dt = .25

    def __init__(self, seed=0, deck=DECK, duration=180, variation=0., overtime=0):
        if not 10 <= duration <= 300 or not 0 <= variation <= .2 or not 0 <= overtime <= 120:
            raise ValueError("Invalid sandbox duration or domain variation")
        self.profile = profile(deck)
        self.seed, self.duration, self.variation = seed, duration, variation
        self.overtime = overtime
        self.reset(seed)

    def reset(self, seed=None):
        self.seed = self.seed if seed is None else int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.elapsed, self.done, self.winner = 0., False, None
        self.elixir = [5., 5.]
        self.cycles = [list(self.rng.permutation(self.profile.deck)) for _ in range(2)]
        self.hands = [cycle[:4] for cycle in self.cycles]
        self.queues = [cycle[4:] for cycle in self.cycles]
        self.units, self.spells, self.events = [], [], []
        self.projectiles = []
        self.next_id = 1
        self.scale = float(self.rng.uniform(1 - self.variation, 1 + self.variation))
        self.towers = []
        for side in (0, 1):
            for name, position, hp in (("left", (3., 25.), 1400.),
                                       ("right", (14., 25.), 1400.),
                                       ("king", (8.5, 29.), 2400.)):
                x, y = position if side == 0 else flip(position)
                self.towers.append(Tower(name, side, x, y, hp, hp))
        return self.observe()

    def clone(self):
        return copy.deepcopy(self)

    def observe(self, side=0):
        if side not in (0, 1):
            raise ValueError("Invalid side")
        entities = []
        for unit in self.units:
            point = (unit.x, unit.y) if side == 0 else flip((unit.x, unit.y))
            entities.append({"card": unit.card, "unit": {"archers": "archer", "minions": "minion"}.get(unit.card, unit.card),
                             "team": "own" if unit.side == side else "enemy",
                             "tile": list(point), "health_fraction": unit.hp / unit.max_hp,
                             "confidence": 1., "visible": True,
                             "velocity": [unit.vx, unit.vy] if side == 0 else [-unit.vx, -unit.vy],
                             "position_uncertainty_tiles": 0, "track_id": unit.id})
        towers = {}
        for tower in self.towers:
            own = tower.side == side
            # Enemy's left tower appears on the observer's right after rotation.
            name = tower.name if own or tower.name == "king" else (
                "right" if tower.name == "left" else "left")
            towers[("own_" if own else "enemy_") + name] = {
                "hp": max(0., tower.hp), "max_hp": tower.max_hp,
                "valid": True, "destroyed": tower.hp <= 0}
        events = []
        for event in self.events[-64:]:
            events.append({**event, "side": "own" if event["side"] == side else "enemy",
                           "tile": event["tile"] if side == 0 else list(flip(event["tile"]))})
        return {"schema": "visible-board-v1", "source": VERSION, "valid": not self.done,
                "battle": not self.done, "board_ready": not self.done, "confidence": 1.,
                "hand": list(self.hands[side]), "next_card": self.queues[side][0],
                "elixir": self.elixir[side], "clock": {"valid": True, "elapsed": self.elapsed,
                "remaining": max(0., self.duration + (self.overtime if self.elapsed >= self.duration else 0)
                                 - self.elapsed),
                "double_elixir_at": min(120, self.duration * 2 / 3),
                "triple_elixir_at": self.duration + 60,
                "phase": "overtime" if self.elapsed >= self.duration and self.overtime else "regulation"},
                "towers": towers, "entities": entities, "events": events,
                "opponent_events_complete": True,
                "ability": {"known": False, "ready": False}, "history_complete": True,
                "frame_id": round(self.elapsed / self.dt)}

    def legal_mask(self, side=0):
        from royale.live_policy import visible_mask
        return visible_mask(self.observe(side), self.profile)

    def play(self, action, side=0):
        if self.done or side not in (0, 1) or type(action) is not int or not 0 <= action < 4610 or not self.legal_mask(side)[action]:
            raise ValueError("Illegal sandbox action")
        if action == 0:
            return
        slot, tile = divmod(action - 2, 576)
        card = sorted(self.profile.deck)[slot]
        spec = CARDS[card]
        x, y = tile % 18, tile // 18
        if side == 1:
            x, y = flip((x, y))
        hand_slot = self.hands[side].index(card)
        self.hands[side][hand_slot] = self.queues[side].pop(0)
        self.queues[side].append(card)
        self.elixir[side] -= spec.cost
        self.events.append({"side": side, "card": card, "tile": [x, y], "time": self.elapsed,
                            "kind": "play", "source": VERSION})
        if spec.spell:
            self.spells.append((self.elapsed + spec.delay, card, side, x, y))
        else:
            for index in range(spec.count):
                self.units.append(Unit(self.next_id, card, side,
                                       max(0., min(17., x + (index - (spec.count - 1) / 2) * .7)),
                                       float(y), spec.hp, spec.hp, self.elapsed + spec.delay))
                self.next_id += 1

    def advance(self, seconds=1.):
        ticks = round(seconds / self.dt)
        if not math.isfinite(seconds) or not 0 < seconds <= 10 or not math.isclose(ticks * self.dt, seconds):
            raise ValueError("Advance in quarter-second increments, at most ten seconds")
        for _ in range(ticks):
            if self.done:
                break
            self._tick()
        return self.observe()

    def _tick(self):
        positions = {u.id: (u.x, u.y) for u in self.units}
        self.elapsed = round(self.elapsed + self.dt, 6)
        multiplier = 3 if self.elapsed >= self.duration + 60 else 2 if self.elapsed >= min(120, self.duration * 2 / 3) else 1
        regen = self.dt * multiplier / 2.8
        self.elixir = [min(10., e + regen) for e in self.elixir]
        damage = {}

        def hit(target, amount):
            key = id(target)
            damage[key] = (target, damage.get(key, (None, 0))[1] + amount * self.scale)

        for due, target, amount in self.projectiles:
            if due <= self.elapsed and target.hp > 0:
                hit(target, amount)
        self.projectiles = [p for p in self.projectiles if p[0] > self.elapsed]

        def attack(attacker, target, amount, speed):
            if speed:
                travel = math.hypot(target.x - attacker.x, target.y - attacker.y) / speed
                self.projectiles.append((self.elapsed + max(self.dt, travel), target, amount))
            else:
                hit(target, amount)

        for due, card, side, x, y in self.spells:
            if due <= self.elapsed:
                spec = CARDS[card]
                for target in [*self.units, *self.towers]:
                    if target.side != side and target.hp > 0 and math.hypot(target.x - x, target.y - y) <= spec.radius:
                        hit(target, spec.damage * (.3 if isinstance(target, Tower) else 1))
        self.spells = [s for s in self.spells if s[0] > self.elapsed]
        for unit in self.units:
            spec = CARDS[unit.card]
            if unit.ready_at > self.elapsed:
                continue
            if spec.building and spec.lifetime:
                unit.hp = max(0., unit.hp - unit.max_hp * self.dt / spec.lifetime)
                if unit.hp <= 0:
                    continue
            unit.cooldown = max(0., unit.cooldown - self.dt)
            foes = [t for t in self.towers if t.side != unit.side and t.hp > 0]
            nearby = [u for u in self.units if u.side != unit.side and u.hp > 0
                      and (spec.hits_air or not CARDS[u.card].air)
                      and (not spec.buildings_only or CARDS[u.card].building)
                      and math.hypot(u.x - unit.x, u.y - unit.y) <= max(5.5, spec.reach)]
            if nearby:
                foes = nearby
            if not foes:
                continue
            def identity(target):
                return ("unit", target.id) if isinstance(target, Unit) else ("tower", target.side, target.name)
            locked = next((t for t in [*self.units, *self.towers]
                           if identity(t) == unit.target and t.hp > 0 and t.side != unit.side), None)
            # A building-targeting troop can be pulled off a distant tower by a nearby building.
            if locked is not None and math.hypot(locked.x - unit.x, locked.y - unit.y) <= max(5.5, spec.reach):
                target = locked
            else:
                target = min(foes, key=lambda t: (math.hypot(t.x - unit.x, t.y - unit.y), t.x, t.y))
            unit.target = identity(target)
            distance = math.hypot(target.x - unit.x, target.y - unit.y)
            if distance <= spec.reach:
                if unit.cooldown <= 0:
                    attack(unit, target, spec.damage, spec.projectile_speed)
                    unit.cooldown = spec.interval
                continue
            tx, ty = target.x, target.y
            if not spec.air and (unit.y - 15.5) * (ty - 15.5) < 0:
                bridge = min((3., 14.), key=lambda x: abs(x - unit.x))
                tx = bridge
                ty = 15. if unit.y > 15.5 else 16.
            dx, dy = tx - unit.x, ty - unit.y
            norm = math.hypot(dx, dy)
            if norm:
                step = min(norm, spec.speed * self.scale * self.dt)
                unit.x += dx / norm * step
                unit.y += dy / norm * step
        # Resolve overlap within the same movement layer; this remains an approximate solver.
        active = [u for u in self.units if u.ready_at <= self.elapsed and u.hp > 0]
        for i, a in enumerate(active):
            for b in active[i + 1:]:
                sa, sb = CARDS[a.card], CARDS[b.card]
                if sa.air != sb.air or sa.building and sb.building:
                    continue
                radius = sa.collision_radius + sb.collision_radius
                dx, dy = b.x - a.x, b.y - a.y
                distance = math.hypot(dx, dy)
                if distance >= radius:
                    continue
                nx, ny = (dx / distance, dy / distance) if distance else (1., 0.)
                overlap = radius - distance
                share_a = 0. if sa.building else 1. if sb.building else .5
                share_b = 1 - share_a
                a.x, a.y = np.clip(a.x - nx * overlap * share_a, 0, 17), np.clip(a.y - ny * overlap * share_a, 0, 31)
                b.x, b.y = np.clip(b.x + nx * overlap * share_b, 0, 17), np.clip(b.y + ny * overlap * share_b, 0, 31)
        for tower in self.towers:
            if tower.hp <= 0:
                continue
            tower.cooldown = max(0., tower.cooldown - self.dt)
            # King activation is approximated by damage or a lost allied princess.
            if (tower.name == "king" and tower.hp == tower.max_hp
                    and not any(t.side == tower.side and t.hp <= 0 for t in self.towers)):
                continue
            foes = [u for u in self.units if u.side != tower.side
                    and math.hypot(u.x - tower.x, u.y - tower.y) <= 7.5]
            if foes and tower.cooldown <= 0:
                target = next((u for u in foes if u.id == tower.target), None)
                target = target or min(foes, key=lambda u: math.hypot(u.x - tower.x, u.y - tower.y))
                tower.target = target.id
                attack(tower, target, 70, 15.)
                tower.cooldown = .8
        for target, amount in damage.values():
            target.hp = max(0., target.hp - amount)
        self.units = [u for u in self.units if u.hp > 0]
        for unit in self.units:
            x, y = positions.get(unit.id, (unit.x, unit.y))
            unit.vx, unit.vy = (unit.x - x) / self.dt, (unit.y - y) / self.dt
        dead_kings = [t.side for t in self.towers if t.name == "king" and t.hp <= 0]
        if dead_kings:
            self.done = True
            self.winner = None if len(dead_kings) == 2 else 1 - dead_kings[0]
        elif self.elapsed >= self.duration:
            crowns = [sum(t.side != s and t.hp <= 0 for t in self.towers) for s in (0, 1)]
            if crowns[0] != crowns[1] or self.elapsed >= self.duration + self.overtime:
                self.done = True
                self.winner = 0 if crowns[0] > crowns[1] else 1 if crowns[1] > crowns[0] else None
                if self.winner is None and self.overtime:
                    weakest = [min(t.hp for t in self.towers if t.side == s and t.hp > 0) for s in (0, 1)]
                    self.winner = 0 if weakest[0] > weakest[1] else 1 if weakest[1] > weakest[0] else None

    def outcome(self, side=0):
        if not self.done:
            raise ValueError("Outcome is unavailable before termination")
        return 0. if self.winner is None else 1. if self.winner == side else -1.


def scripted_action(env, side=0, style="balanced", rng=None):
    """Public-observation baseline/teacher, not an expert or neural opponent."""
    if style not in ("balanced", "pressure", "random"):
        raise ValueError("Unknown scripted opponent")
    obs, mask = env.observe(side), env.legal_mask(side)
    rng = rng or env.rng
    if env.done:
        return 0
    available = [c for c in obs["hand"] if CARDS[c].cost <= obs["elixir"]]
    if style == "random":
        legal = np.flatnonzero(mask)
        return int(rng.choice(legal)) if obs["elixir"] >= 6 and rng.random() < .5 else 0
    enemy = [e for e in obs["entities"] if e["team"] == "enemy"]
    threats = [e for e in enemy if e["tile"][1] >= 14]
    own = [e for e in obs["entities"] if e["team"] == "own"]
    choices = []
    for e in threats:
        nearby = sum(o["card"] != "giant" and math.dist(o["tile"], e["tile"]) < 5 for o in own)
        if nearby >= 3:
            continue
        for card in available:
            spec = CARDS[card]
            if spec.spell or card == "giant" or (CARDS[e["card"]].air and not spec.hits_air):
                continue
            utility = (6 if card == "mini-pekka" and e["card"] == "giant" else 4) - nearby
            choices.append((utility, card, (e["tile"][0], min(29, e["tile"][1] + 2))))
    for card in ("arrows", "fireball"):
        if card not in available:
            continue
        offset = 2 + sorted(env.profile.deck).index(card) * 576
        legal = np.flatnonzero(mask[offset:offset + 576])
        spec = CARDS[card]
        targets = spell_targets(enemy, legal, delay=spec.delay, radius=spec.radius, minimum_targets=3)
        if targets:
            target, _ = max(targets, key=lambda candidate: len(candidate[1]))
            choices.append((5, card, target))
    if not threats:
        lane = 3 if obs["towers"]["enemy_left"]["hp"] <= obs["towers"]["enemy_right"]["hp"] else 14
        tanks = [u for u in own if u["card"] == "giant"]
        if "giant" in available and not tanks and obs["elixir"] >= (5 if style == "pressure" else 7):
            choices.append((4, "giant", (lane, 19 if style == "pressure" else 28)))
        if tanks:
            for card in ("musketeer", "archers", "minions"):
                if card in available and len(own) < 6:
                    choices.append((3, card, (tanks[0]["tile"][0], max(18, tanks[0]["tile"][1] + 3))))
        if obs["elixir"] >= 9:
            for card in available:
                if not CARDS[card].spell:
                    choices.append((2, card, (lane, 28)))
    if not choices:
        return 0
    _, card, (x, y) = max(choices, key=lambda c: c[0])
    offset = 2 + sorted(env.profile.deck).index(card) * 576
    legal = np.flatnonzero(mask[offset:offset + 576])
    tile = int(legal[np.argmin((legal % 18 - x)**2 + (legal // 18 - y)**2)])
    return offset + tile
