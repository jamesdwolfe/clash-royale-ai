"""Compact battle-separated trajectories for deck-conditioned offline research."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import zipfile

import numpy as np

from royale import store
from royale.replay_adapters import battle_fingerprint, iter_source
from royale.replay_sources import verify_source
from royale.sources import check_cancel

SCHEMA = "all-deck-visible-event-history-v1"
ACTION_SCHEMA = "wait-generic-ability-deckslot8-tile18x32-v1"
N_ACTIONS = 4610
HISTORY = 16
SOURCE_ORDER = ("il-1115", "il-replay", "cochon")


def root():
    return store.WORKSPACE / "multideck"


def dataset_dir(dataset_id):
    return store.contained(root() / "datasets", dataset_id)


def split_for(fingerprint):
    bucket = int(fingerprint[:8], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def encode_play(slot, x, y, side):
    col, row = x // 1000, y // 1000
    col, row = (col, 31 - row) if side == 0 else (17 - col, row)
    return 2 + slot * 576 + row * 18 + col


def make_shard(battles, vocabulary, interval_ticks=40):
    """Rows hold pointers into shared event arrays, never expanded overlapping histories."""
    deck, levels, starts, rows, events, dt = [], [], [], [], [], []
    rewards, known, sources, fingerprints = [], [], [], []
    event_offset = row_offset = 0

    def token(card):
        if card not in vocabulary:
            vocabulary[card] = len(vocabulary)
        return vocabulary[card]

    for battle_index, b in enumerate(battles):
        deck.append([[token(c) for c in d] for d in b["decks"]])
        levels.append(b["levels"])
        rewards.append(b["outcome"] or 0)
        known.append(b["outcome"] is not None)
        sources.append(SOURCE_ORDER.index(b["source"]))
        fingerprints.append(bytes.fromhex(b["fingerprint"]))
        starts.append(event_offset)
        event = np.array([[e["tick"], e["side"], token(e["card"]), e["kind"],
                           e["x"] // 1000 if e["kind"] == 2 else -1,
                           e["y"] // 1000 if e["kind"] == 2 else -1]
                          for e in b["events"]], dtype=np.int32)
        events.append(event)
        end = int(event[-1, 0])
        for side in (0, 1):
            own = [e for e in b["events"] if e["side"] == side]
            ticks = np.unique(np.concatenate((np.arange(0, end + 1, interval_ticks),
                                             [e["tick"] for e in own], [end]))).astype(np.int32)
            row = np.zeros((len(ticks), 6), dtype=np.int32)
            row[:, 0] = battle_index
            row[:, 1] = side
            row[:, 2] = ticks
            row[:, 3] = event_offset + np.searchsorted(event[:, 0], ticks, side="left")
            for e in own:
                row[np.searchsorted(ticks, e["tick"]), 4] = (
                    1 if e["kind"] == 1 else encode_play(e["slot"], e["x"], e["y"], side))
            row[:, 5] = row_offset + np.minimum(np.arange(len(ticks)) + 1, len(ticks) - 1)
            rows.append(row)
            dt.append(np.diff(ticks, append=ticks[-1] + 1).astype(np.uint16))
            row_offset += len(ticks)
        event_offset += len(event)
    return {
        "decks": np.asarray(deck, dtype=np.uint16), "levels": np.asarray(levels, dtype=np.uint8),
        "event_start": np.asarray(starts, dtype=np.int32), "events": np.concatenate(events),
        "rows": np.concatenate(rows), "dt": np.concatenate(dt),
        "outcomes": np.asarray(rewards, dtype=np.int8), "outcome_known": np.asarray(known, dtype=bool),
        "sources": np.asarray(sources, dtype=np.uint8), "fingerprints": np.asarray(fingerprints, dtype="S32"),
        "battle_quality": np.asarray([b.get("quality_tier", 0) for b in battles], dtype=np.uint8),
    }


def prepare_all(sources=SOURCE_ORDER, progress=lambda **kw: None, cancel=None,
                interval_ticks=40, shard_battles=2048, iterators=None, source_manifests=None):
    if type(interval_ticks) is not int or not 1 <= interval_ticks <= 200:
        raise ValueError("Interval must be 1..200 ticks")
    if not sources or len(set(sources)) != len(sources) or any(s not in SOURCE_ORDER for s in sources):
        raise ValueError("Select unique supported sources")
    if not 1 <= shard_battles <= 4096:
        raise ValueError("Shard size must be 1..4096 battles")
    sources = [s for s in SOURCE_ORDER if s in sources]
    manifests = source_manifests or [verify_source(s) for s in sources]
    directory = root() / "datasets" / store.identifier("multideck")
    directory.mkdir(parents=True)
    vocabulary = {"<pad>": 0, "<ability>": 1, "<unknown>": 2}
    buffers = defaultdict(list)
    shards = defaultdict(list)
    counts, rejected = Counter(), Counter()
    per_source = defaultdict(Counter)
    split_hashers = {s: hashlib.sha256() for s in ("train", "validation", "test")}
    seen = set()
    deck_sets = set()
    card_coverage = Counter()

    def flush(split):
        if not buffers[split]:
            return
        data = make_shard(buffers[split], vocabulary, interval_ticks)
        filename = f"{split}-{len(shards[split]):04d}.npz"
        # Low-level compression keeps corpus preparation CPU-bounded for less time;
        # the archive still uses the standard, pickle-free NumPy NPZ format.
        with zipfile.ZipFile(directory / filename, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=1, allowZip64=True) as archive:
            for key, value in data.items():
                with archive.open(key + ".npy", "w", force_zip64=True) as member:
                    np.save(member, value, allow_pickle=False)
        labels = data["rows"][:, 4]
        entry = {"file": filename, "sha256": store.sha256(directory / filename),
                 "battles": len(buffers[split]), "rows": len(labels),
                 "waits": int((labels == 0).sum()), "abilities": int((labels == 1).sum()),
                 "plays": int((labels >= 2).sum())}
        shards[split].append(entry)
        for key in ("rows", "waits", "abilities", "plays"):
            counts[key] += entry[key]
        buffers[split].clear()

    try:
        with (directory / "quarantine.jsonl").open("w", encoding="utf-8") as quarantine:
            for source in sources:
                iterator = iterators[source] if iterators is not None else iter_source(source)
                for b, error in iterator:
                    check_cancel(cancel)
                    counts["scanned_battles"] += 1
                    per_source[source]["scanned"] += 1
                    if error:
                        rejected[error] += 1
                        per_source[source]["rejected"] += 1
                        quarantine.write(json.dumps({"source": source, "record": per_source[source]["scanned"],
                                                     "reason": error}) + "\n")
                    else:
                        fp = battle_fingerprint(b)
                        if fp in seen:
                            counts["duplicate_battles"] += 1
                            per_source[source]["duplicates"] += 1
                        else:
                            seen.add(fp)
                            b["fingerprint"] = fp
                            split = split_for(fp)
                            split_hashers[split].update(bytes.fromhex(fp))
                            buffers[split].append(b)
                            counts["accepted_battles"] += 1
                            per_source[source]["accepted"] += 1
                            per_source[source][split] += 1
                            counts["known_outcomes"] += b["outcome"] is not None
                            counts["unknown_forms_battles"] += not b["forms_known"]
                            for deck in b["decks"]:
                                deck_sets.add(tuple(deck))
                                card_coverage.update(deck)
                            if len(buffers[split]) >= shard_battles:
                                flush(split)
                    if counts["scanned_battles"] % 1000 == 0:
                        store.atomic_json(directory / "progress.json",
                                          {"source": source, "counts": dict(counts), "updated_at": store.utc()})
                        progress(stage="prepare", source=source, **dict(counts))
                progress(stage="source_prepared", source=source, source_counts=dict(per_source[source]))
        for split in ("train", "validation", "test"):
            flush(split)
        if not all(shards[s] for s in ("train", "validation", "test")):
            raise ValueError("Need nonempty battle-separated train, validation and test splits")
        manifest = {
            "id": directory.name, "created_at": store.utc(), "schema": SCHEMA, "action_schema": ACTION_SCHEMA,
            "sources": manifests, "source_counts": {s: dict(c) for s, c in per_source.items()},
            "counts": dict(counts), "rejections": dict(rejected), "unique_decks": len(deck_sets),
            "card_coverage": dict(card_coverage), "vocabulary": vocabulary,
            "interval_ticks": interval_ticks, "history_length": HISTORY,
            "splits": {s: {"shards": shards[s], "rows": sum(f["rows"] for f in shards[s]),
                           "battles": sum(f["battles"] for f in shards[s]), "hash": split_hashers[s].hexdigest()}
                       for s in ("train", "validation", "test")},
            "quality": {
                "policy_inputs": "own deck/forms/levels, clock, last 16 strictly earlier visible action events",
                "unknown": ["live units", "hand", "elixir", "tower HP", "play-time evolution state"],
                "abilities": "generic activation label; unidentified ability sources are NOT assigned a card",
                "terminal": "last observed event, truncated outcome proxy; no exact engine termination claim",
                "unknown_outcomes": "BC only; excluded from offline-RL TD/value weighting",
                "dates": "exact battle dates unavailable; no chronological or patch-generalization claim",
                "deduplication": "both base decks and complete 20-Hz action sequence; side invariant",
                "timing": f"{interval_ticks / 20:g}s grid plus exact own actions; action-enriched evaluation",
                "live_compatible": False, "research_only": True,
            },
        }
        store.atomic_json(directory / "manifest.json", manifest)
        progress(stage="prepared", dataset_id=directory.name, **dict(counts))
        return manifest
    except BaseException as exc:
        store.atomic_json(directory / "failure.json", {"error": str(exc), "counts": dict(counts)})
        raise


def load_manifest(dataset_id):
    manifest = store.read_json(dataset_dir(dataset_id) / "manifest.json")
    if not manifest or manifest.get("schema") != SCHEMA or manifest.get("action_schema") != ACTION_SCHEMA:
        raise ValueError("Select a completed, compatible all-deck dataset")
    return manifest


def load_shard(directory, descriptor, verify=True):
    path = store.contained(directory, descriptor["file"])
    if verify and store.sha256(path) != descriptor["sha256"]:
        raise ValueError("All-deck shard failed integrity verification")
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    if "quality_file" in descriptor:
        quality_path = store.contained(directory, descriptor["quality_file"])
        if verify and store.sha256(quality_path) != descriptor["quality_sha256"]:
            raise ValueError("All-deck quality metadata failed integrity verification")
        with np.load(quality_path, allow_pickle=False) as archive:
            data["battle_quality"] = archive["battle_quality"]
    if "battle_quality" in data:
        quality = data["battle_quality"]
        if (quality.shape != (len(data["decks"]),) or quality.dtype != np.uint8 or (quality > 4).any()):
            raise ValueError("Invalid all-deck quality metadata")
    return data


def observations(data, ids, *, history_length=HISTORY, age_seconds=60.):
    if type(history_length) is not int or not 1 <= history_length <= 256 or age_seconds <= 0:
        raise ValueError("Invalid event-history contract")
    row = data["rows"][ids]
    battle, side, tick, end = row[:, 0], row[:, 1], row[:, 2], row[:, 3]
    start = data["event_start"][battle]
    indices = end[:, None] + np.arange(-history_length, 0)
    valid = indices >= start[:, None]
    e = data["events"][np.maximum(indices, 0)]
    card = np.where(valid, e[:, :, 2], 0).astype(np.int64)
    # Opponent forms/levels are never recovered from the private full opponent deck.
    relative_side = (e[:, :, 1] == side[:, None]).astype(np.float32)
    x = np.where(side[:, None] == 0, e[:, :, 4], 17 - e[:, :, 4])
    y = np.where(side[:, None] == 0, 31 - e[:, :, 5], e[:, :, 5])
    placed = (e[:, :, 3] == 2) & valid
    numeric = np.stack((relative_side, np.minimum((tick[:, None] - e[:, :, 0]) / (20 * age_seconds), 1),
                        np.where(placed, x / 17, 0), np.where(placed, y / 31, 0),
                        (e[:, :, 3] == 1), placed, valid), axis=-1).astype(np.float32)
    numeric *= valid[:, :, None]
    return {"deck": data["decks"][battle, side].astype(np.int64),
            "levels": data["levels"][battle, side].astype(np.float32) / 16,
            "cards": card, "history": numeric, "clock": (tick[:, None] / 7200).astype(np.float32)}


def batch_arrays(data, ids, with_next=True, *, history_length=HISTORY, age_seconds=60.):
    ids = np.asarray(ids)
    row = data["rows"][ids]
    result = observations(data, ids, history_length=history_length, age_seconds=age_seconds)
    result["action"] = row[:, 4].astype(np.int64)
    # These are supervision metadata. observations() and the policy never consume them.
    result["perspective_outcome"] = np.where(
        data["outcome_known"][row[:, 0]],
        data["outcomes"][row[:, 0]] * (1 - 2 * row[:, 1]), 2).astype(np.int64)
    result["quality_tier"] = data.get("battle_quality", np.zeros(len(data["decks"]), dtype=np.uint8))[
        row[:, 0]].astype(np.int64)
    if "cohort" in data:
        result["cohort"] = data["cohort"][ids].astype(np.int64)
    if with_next:
        result.update({f"next_{k}": v for k, v in observations(
            data, row[:, 5], history_length=history_length, age_seconds=age_seconds).items()})
        done = row[:, 5] == ids
        result["done"] = done.astype(np.float32)
        result["reward"] = (data["outcomes"][row[:, 0]] * (1 - 2 * row[:, 1]) * done).astype(np.float32)
        result["reward_known"] = data["outcome_known"][row[:, 0]].astype(np.float32)
        result["dt"] = data["dt"][ids].astype(np.float32) / 20
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=SOURCE_ORDER, default=list(SOURCE_ORDER))
    parser.add_argument("--interval-ticks", type=int, default=40)
    args = parser.parse_args()
    manifest = prepare_all(args.sources, interval_ticks=args.interval_ticks,
                           progress=lambda **d: print(json.dumps(d), flush=True))
    print(json.dumps({"dataset": manifest["id"], "counts": manifest["counts"],
                      "sources": manifest["source_counts"]}, indent=2))


if __name__ == "__main__":
    main()
