from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from royale.contracts import ACTION_SCHEMA, DECK, OBS_SCHEMA, History, encode_action, source_tile
from royale.sources import check_cancel
from royale.store import WORKSPACE, atomic_json, contained, identifier, read_json, sha256, utc

PROCESSOR = "causal-event-grid-v3"


def split_for(identity: str) -> str:
    bucket = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def cochon_battles(directory: Path):
    # Only decision metadata is retained; usernames, tags, URLs and local source paths are discarded.
    matches = {}
    with (directory / "cleaned-legacy/matches.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            matches[row["battle_id"]] = {
                "id": row["battle_id"], "decks": row["decks"], "crowns": row["crowns"], "events": [],
                "patch": "legacy-2025-12-unverified", "source": directory.name,
            }
    with (directory / "cleaned-legacy/events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["battle_id"] in matches:
                matches[row["battle_id"]]["events"].append({
                    "time": row["seconds"], "side": row["side"], "card": row.get("card"),
                    "x": row.get("x"), "y": row.get("y"),
                    "kind": row["event_type"], "sequence": row["sequence"],
                })
    yield from matches.values()


def normalized_battles(path: Path):
    """Import normalized JSONL or Parquet with the documented oracle-battle-v1 contract."""
    if path.suffix == ".parquet":
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=128):
            yield from batch.to_pylist()
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)
    else:
        raise ValueError("Import requires .jsonl or .parquet normalized battles")


def validate_battle(b: dict) -> None:
    if not isinstance(b.get("id"), str) or not b["id"]:
        raise ValueError("missing_battle_id")
    for side in ("team", "opponent"):
        deck = b["decks"][side]
        if len(deck) != 8 or len(set(deck)) != 8 or not all(isinstance(c, str) for c in deck):
            raise ValueError("invalid_deck")
        if b["crowns"][side] not in range(4):
            raise ValueError("invalid_outcome")
    if not b["events"]:
        raise ValueError("no_events")
    previous = -1.0
    for e in b["events"]:
        t = e["time"]
        if (not isinstance(t, (int, float)) or not math.isfinite(t)
                or not 0 <= t <= 600 or t < previous):
            raise ValueError("invalid_event_time")
        previous = t
        if e["side"] not in ("team", "opponent"):
            raise ValueError("invalid_side")
        if e["kind"] == "card_play":
            source_tile(e["x"], e["y"], e["side"])
            if e["card"] not in b["decks"][e["side"]]:
                raise ValueError("unsupported_card_form")


def fingerprint(b: dict) -> str:
    # Canonicalize both perspectives so mirrored duplicates cannot cross split boundaries.
    versions = []
    for reverse in (False, True):
        sides = ("opponent", "team") if reverse else ("team", "opponent")
        events = []
        for e in b["events"]:
            x, y = e.get("x"), e.get("y")
            if reverse and x is not None and y is not None:
                x, y = 17999 - x, 31999 - y
            events.append([round(e["time"], 3), sides.index(e["side"]), e["card"],
                           e["kind"], x, y])
        versions.append(json.dumps([[(sorted(b["decks"][s]), b["crowns"][s]) for s in sides],
                                    events], separators=(",", ":")))
    return hashlib.sha256(min(versions).encode()).hexdigest()


def trajectory(b: dict, side: str, interval=0.5):
    history = History()
    events = b["events"]
    end = float(events[-1]["time"])
    # Do not invent play-free time after the last observed event, or a terminal timestamp.
    # Reward is attached to the final observed transition and flagged as a truncation proxy.
    times = sorted(set([round(t * interval, 6) for t in range(int(end / interval) + 1)]
                       + [float(e["time"]) for e in events if e["side"] == side]))
    position = 0
    rows = []
    for t in times:
        while position < len(events) and events[position]["time"] < t:
            e = events[position]
            if e["side"] == side:
                if e["kind"] == "card_play":
                    history.own.append((e["time"], DECK.index(e["card"])))
            else:
                history.enemy.append(e["time"])
            position += 1
        own = [e for e in events[position:position + 8]
               if e["time"] == t and e["side"] == side and e["kind"] == "card_play"]
        if len(own) > 1:
            raise ValueError("simultaneous_actions")
        action = 0
        if own:
            e = own[0]
            x, y = source_tile(e["x"], e["y"], side)
            action = encode_action(DECK.index(e["card"]), x, y)
        rows.append((history.features(t), action, t))
    if len(rows) < 2:
        raise ValueError("trajectory_too_short")
    other = "opponent" if side == "team" else "team"
    reward = float(np.sign(b["crowns"][side] - b["crowns"][other]))
    for i, (obs, action, t) in enumerate(rows):
        done = i == len(rows) - 1
        next_obs = np.zeros_like(obs) if done else rows[i + 1][0]
        dt = interval if done else max(0.001, rows[i + 1][2] - t)
        yield obs, action, reward if done else 0.0, next_obs, done, dt


def prepare(source_ids=("cochon",), progress=lambda **kw: None, cancel=None, imports=()) -> dict:
    manifests = []
    iterators = []
    for source in source_ids:
        directory = contained(WORKSPACE / "datasets", source)
        manifest = read_json(directory / "manifest.json")
        if not manifest or manifest.get("usage") != "personal-research-only":
            raise ValueError("Download and review an eligible source before preparation")
        for file in manifest["files"]:
            if sha256(contained(directory, file["path"])) != file["sha256"]:
                raise ValueError("Source file hash mismatch; download again")
        manifests.append(manifest)
        iterators.append(cochon_battles(directory))
    for path, manifest in imports:
        if not manifest.get("usage_review") or not manifest.get("license"):
            raise ValueError("Local imports need a license and a usage review")
        manifests.append(manifest)
        iterators.append(normalized_battles(path))
    if not iterators:
        raise ValueError("No input sources")
    dataset_id = identifier("data")
    directory = WORKSPACE / "prepared" / dataset_id
    directory.mkdir(parents=True)
    counts = Counter()
    reasons = Counter()
    cards = Counter()
    split_ids = defaultdict(list)
    buffers = defaultdict(list)
    shards = defaultdict(list)
    seen_ids, seen_content = set(), set()
    quarantined = directory / "quarantine.jsonl"

    def flush(split):
        values = buffers[split]
        if not values:
            return
        filename = f"{split}-{len(shards[split]):04d}.npz"
        obs, action, reward, nxt, done, dt = zip(*values)
        np.savez_compressed(directory / filename, obs=np.array(obs, dtype=np.float32),
                            action=np.array(action, dtype=np.int64), reward=np.array(reward, dtype=np.float32),
                            next_obs=np.array(nxt, dtype=np.float32), done=np.array(done, dtype=np.float32),
                            dt=np.array(dt, dtype=np.float32))
        shards[split].append({"file": filename, "rows": len(values), "sha256": sha256(directory / filename)})
        values.clear()

    try:
        with quarantined.open("w", encoding="utf-8") as rejected:
            for battles in iterators:
                for b in battles:
                    check_cancel(cancel)
                    counts["scanned_battles"] += 1
                    try:
                        validate_battle(b)
                        fp = fingerprint(b)
                        if b["id"] in seen_ids or fp in seen_content:
                            raise ValueError("duplicate_battle")
                        seen_ids.add(b["id"])
                        seen_content.add(fp)
                        sides = [s for s in ("team", "opponent") if set(b["decks"][s]) == set(DECK)]
                        if not sides:
                            raise ValueError("unsupported_deck")
                        if any(e["kind"] != "card_play" for e in b["events"] if e["side"] in sides):
                            raise ValueError("unsupported_ability")
                        extracted = [(s, list(trajectory(b, s))) for s in sides]
                        split = split_for(fp)
                        split_ids[split].append(fp)
                        counts["accepted_battles"] += 1
                        for side, values in extracted:
                            cards.update(b["decks"][side])
                            counts["perspectives"] += 1
                            counts[f"{split}_decisions"] += len(values)
                            counts["decisions"] += len(values)
                            counts["waits"] += sum(v[1] == 0 for v in values)
                            counts["plays"] += sum(v[1] > 0 for v in values)
                            buffers[split].extend(values)
                            if len(buffers[split]) >= 32768:
                                flush(split)
                    except (ValueError, KeyError, TypeError, IndexError) as exc:
                        reason = str(exc)
                        reasons[reason] += 1
                        counts["excluded_battles"] += 1
                        rejected.write(json.dumps({"id": b.get("id"), "reason": reason}) + "\n")
                    if counts["scanned_battles"] % 100 == 0:
                        progress(stage="prepare", **dict(counts))
        for split in ("train", "validation", "test"):
            flush(split)
        if not all(shards[s] for s in ("train", "validation", "test")):
            raise ValueError("Not enough eligible battles for nonempty train/validation/test splits")
        result = {
            "id": dataset_id, "created_at": utc(), "processor": PROCESSOR, "sources": manifests,
            "observation_schema": OBS_SCHEMA, "action_schema": ACTION_SCHEMA, "deck": list(DECK),
            "interval": 0.5, "counts": dict(counts), "exclusions": dict(reasons), "cards": dict(cards),
            "splits": {s: {"battles": len(split_ids[s]), "ids": sorted(split_ids[s]),
                          "hash": hashlib.sha256("".join(sorted(split_ids[s])).encode()).hexdigest(),
                          "shards": shards[s]} for s in ("train", "validation", "test")},
            "quality": {
                "hand": "unknown", "elixir": "unknown", "units": "unknown", "tower_hp": "unknown",
                "legality": "unknown in replays; not fabricated", "patch": "legacy-2025-12-unverified",
                "terminal": "last observed event is a truncated outcome proxy, not an observed match end",
                "timing": "0.5 s grid plus exact play times; action-enriched, not natural-frequency timing",
                "coordinates": "native team y=0 reflected to bottom; needs visible-frame orientation audit",
                "release_gate_a": False,
            },
        }
        atomic_json(directory / "manifest.json", result)
        progress(stage="prepare", fraction=1, **dict(counts))
        return result
    except BaseException as exc:
        atomic_json(directory / "failure.json", {"error": str(exc), "time": utc(), "counts": dict(counts)})
        raise


def list_prepared() -> list:
    return [read_json(p) for p in sorted((WORKSPACE / "prepared").glob("*/manifest.json"), reverse=True)]


def load_split(dataset_id: str, split: str) -> dict[str, np.ndarray]:
    directory = contained(WORKSPACE / "prepared", dataset_id)
    m = read_json(directory / "manifest.json")
    if not m or m["observation_schema"] != OBS_SCHEMA or m["action_schema"] != ACTION_SCHEMA:
        raise ValueError("Incompatible prepared dataset")
    if split not in ("train", "validation", "test"):
        raise ValueError("Invalid split")
    parts = defaultdict(list)
    for shard in m["splits"][split]["shards"]:
        path = contained(directory, shard["file"])
        if sha256(path) != shard["sha256"]:
            raise ValueError("Prepared shard failed integrity check")
        with np.load(path, allow_pickle=False) as data:
            for k in data:
                parts[k].append(data[k])
    return {k: np.concatenate(v) for k, v in parts.items()}
