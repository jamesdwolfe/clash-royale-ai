"""Explicitly synthetic tactical board lessons; no simulated wins or human labels."""
from __future__ import annotations

from collections import Counter
import hashlib
from types import SimpleNamespace

import numpy as np

from royale import store
from royale.anydeck_model import VOCABULARY
from royale.board_state import TOWERS
from royale.board_tactics import select
from royale.cards import CARDS, base_card, validate_deck
from royale.competitive_policy import features
from royale.live_policy import visible_mask

SCENARIOS = ("quiet", "ground", "air", "split", "support", "cluster", "low_resources", "mixed")


def deck_key(deck):
    # Forms of an otherwise identical deck cannot cross the unseen-deck holdout.
    return ",".join(sorted(base_card(c) for c in deck))


def partition(deck, anchors=()):
    key = deck_key(deck)
    if key in {deck_key(d) for d in anchors}:
        return "train"
    bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def deck_population(split, count, seed, anchors=(), cover_catalog=False):
    rng = np.random.default_rng(seed)
    catalog = sorted(CARDS)
    result, used = [], set()
    for deck in anchors if split == "train" else ():
        deck = sorted(validate_deck(deck))
        if deck_key(deck) not in used:
            result.append(deck)
            used.add(deck_key(deck))
    coverage = set(c for d in result for c in d)
    for _ in range(count * 1000):
        missing = sorted(set(catalog) - coverage) if cover_catalog else []
        deck = [missing[0]] if missing else []
        for candidate in rng.permutation(catalog):
            if base_card(candidate) not in {base_card(c) for c in deck}:
                deck.append(str(candidate))
            if len(deck) == 8:
                break
        key = deck_key(deck)
        if key in used or partition(deck, anchors) != split:
            continue
        result.append(sorted(deck))
        used.add(key)
        coverage.update(deck)
        if len(result) >= count:
            if cover_catalog and set(catalog) - coverage:
                raise ValueError("Increase training deck count to cover every catalog identity")
            return result
    raise ValueError("Could not construct disjoint deck populations")


def scene(deck, seed, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown synthetic tactical scenario")
    rng = np.random.default_rng(seed)
    deck = sorted(validate_deck(deck))
    profile = SimpleNamespace(
        deck=deck, costs={c: CARDS[c].cost for c in deck}, levels={c: int(rng.integers(1, 17)) for c in deck},
        spells=[c for c in deck if CARDS[c].kind == "spell"], card_rules={},
        spell_delays={}, spell_tower_damage={}, ability_card=None, ability_region=None,
        defense_strategy="capability", planning_budget_ms=0)
    units = []
    troop_cards = [c for c, spec in CARDS.items() if spec.kind != "spell"]
    ground = [c for c in troop_cards if not CARDS[c].air]
    air = [c for c in troop_cards if CARDS[c].air]
    lane = float(rng.choice([3, 14]))

    def entity(card, team, x, y):
        identity = base_card(card)
        units.append({"card": card, "unit": {"archers": "archer", "minions": "minion"}.get(identity, identity),
                      "team": team, "tile": [float(np.clip(x, 0, 17)), float(np.clip(y, 0, 31))],
                      "visible": True, "confidence": float(rng.uniform(.7, 1)),
                      "health_fraction": float(rng.uniform(.1, 1)) if rng.random() > .15 else None,
                      "velocity": [0., 0. if CARDS[card].kind == "building" else
                                   float(rng.uniform(0, 1.2)) * (1 if team == "enemy" else -1)],
                      "position_uncertainty_tiles": float(rng.uniform(0, .6)), "track_id": len(units) + 1})

    if scenario not in ("quiet", "support"):
        for i in range(int(rng.integers(1, 5))):
            pool = air if scenario == "air" else ground if scenario in ("ground", "low_resources") else troop_cards
            x = 17 - lane if scenario == "split" and i % 2 else lane
            entity(str(rng.choice(pool)), "enemy", x + rng.uniform(-1, 1), rng.uniform(14, 25))
    if scenario == "cluster":
        for _ in range(4):
            entity(str(rng.choice(["minions", "archers", "skeletons"])), "enemy",
                   lane + rng.uniform(-1, 1), 20 + rng.uniform(-1, 1))
    for _ in range(int(rng.integers(0, 5)) if scenario != "support" else 4):
        own = [c for c in deck if CARDS[c].kind != "spell"] or ground
        entity(str(rng.choice(own)), "own", lane + rng.uniform(-2, 2),
               rng.uniform(7, 14) if scenario == "support" else rng.uniform(19, 28))
    towers = {name: {"hp": int(rng.integers(150, 2401)), "max_hp": 2400, "valid": True}
              for name in TOWERS}
    elapsed = float(rng.integers(5, 290))
    obs = {
        "schema": "visible-board-v1", "source": "synthetic-tactical-scenes-v1",
        "valid": True, "battle": True, "board_ready": True, "confidence": 1.,
        "hand": [str(c) for c in rng.choice(deck, 4, replace=False)],
        "elixir": float(rng.integers(0, 3) if scenario == "low_resources" else rng.integers(3, 11)),
        "clock": {"valid": True, "elapsed": elapsed, "remaining": 300 - elapsed,
                  "phase": "overtime" if elapsed >= 180 else "regulation"},
        "entities": units, "towers": towers, "events": [], "history_complete": False,
        "opponent_events_complete": False, "frame_id": seed + 1,
        "ability": {"known": False, "ready": False},
    }
    legal = visible_mask(obs, profile)
    action, reason, _ = select(obs, profile, legal, np.zeros(len(legal)))
    if not legal[action]:
        raise ValueError("Synthetic teacher produced an illegal action")
    row = features(obs, profile, any_deck=True)
    return row, action, reason


def collect(decks, scenes_per_deck, seed, progress=lambda **kw: None):
    rows, actions, targets, reasons = [], [], Counter(), Counter()
    for i, deck in enumerate(decks):
        for j in range(scenes_per_deck):
            row, action, reason = scene(deck, seed + i * scenes_per_deck + j,
                                        SCENARIOS[j % len(SCENARIOS)])
            rows.append(row)
            actions.append(action)
            reasons[reason] += 1
            if action >= 2:
                targets[sorted(deck)[(action - 2) // 576]] += 1
        if (i + 1) % 16 == 0 or i + 1 == len(decks):
            progress(stage="generating_scenes", decks=i + 1, total_decks=len(decks), rows=len(rows))
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    arrays["action"] = np.asarray(actions, np.int64)
    return arrays, {"rows": len(rows), "decks": len(decks), "target_card_counts": dict(targets),
                    "waits": int((arrays["action"] == 0).sum()), "teacher_reasons": dict(reasons),
                    "input_card_counts": dict(Counter(c for d in decks for c in d)),
                    "cards_without_action_labels": sorted(set(CARDS) - targets.keys()),
                    "seed_start": seed, "seed_end_exclusive": seed + len(rows)}


def prepare(directory, anchors, *, train_decks=512, holdout_decks=64, scenes_per_deck=32,
            seed=71, progress=lambda **kw: None):
    anchors = [sorted(validate_deck(d)) for d in anchors]
    populations = {split: deck_population(split, train_decks if split == "train" else holdout_decks,
                                          seed + i, anchors, cover_catalog=split == "train")
                   for i, split in enumerate(("train", "validation", "test"))}
    keys = {s: {deck_key(d) for d in decks} for s, decks in populations.items()}
    if any(keys[a] & keys[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Deck composition leaked across splits")
    data, audit = {}, {}
    for i, (split, decks) in enumerate(populations.items()):
        data[split], audit[split] = collect(decks, scenes_per_deck, seed + i * 1000000, progress)
        np.savez_compressed(directory / (split + ".npz"), **data[split])
        audit[split].update(sha256=store.sha256(directory / (split + ".npz")), deck_lists=decks)
    # Anchored deck validation tests new positions, not unseen deck generalization.
    for split, offset in (("anchor_validation", 3000000), ("anchor_test", 4000000)):
        data[split], audit[split] = collect(anchors, max(128, scenes_per_deck), seed + offset, progress)
        np.savez_compressed(directory / (split + ".npz"), **data[split])
        audit[split].update(sha256=store.sha256(directory / (split + ".npz")), deck_lists=anchors)
    store.atomic_json(directory / "dataset.json", {
        "schema": "synthetic-tactical-scenes-v1", "vocabulary": VOCABULARY,
        "split_policy": "Base deck composition disjoint; anchor cohorts reuse training decks with disjoint scene seeds",
        "splits": audit, "human_demonstrations": False, "outcomes_available": False})
    return data, audit
