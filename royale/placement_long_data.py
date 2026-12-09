"""Memory-mapped causal placement features with training-only form pooling and mirroring."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from royale import store
from royale.cards import base_card, validate_deck
from royale.multideck_data import dataset_dir, load_manifest, load_shard, observations
from royale.multideck_learning import checkpoint_path, load_checkpoint, mirror_batch
from royale.transformer_policy import AGE_SECONDS, HISTORY, SCHEMA as TRANSFORMER_SCHEMA

SCHEMA = "ultimate-placement-memmap-v2"


def token_groups(vocabulary, cards, pool_forms):
    identities = {base_card(c) if pool_forms else c: i for i, c in enumerate(cards)}
    return {token: identities[base_card(name) if pool_forms else name]
            for name, token in vocabulary.items()
            if (base_card(name) if pool_forms else name) in identities}


def select_rows(data, groups, per_card, rng):
    rows = data["rows"]
    plays = np.flatnonzero(rows[:, 4] >= 2)
    tokens = data["decks"][rows[plays, 0], rows[plays, 1], (rows[plays, 4] - 2) // 576]
    families = np.array([groups.get(int(token), -1) for token in tokens], dtype=np.int16)
    selected = [rng.choice(plays[families == group], min(per_card, int((families == group).sum())),
                           replace=False) for group in sorted(set(groups.values()))]
    return np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)


@torch.inference_mode()
def prepare(dataset, replay, cards, *, train_rows=1000000, heldout_rows=40000,
            device="cuda:0", seed=107, progress=lambda **p: None, cancel=None):
    cards = sorted(validate_deck(cards))
    if not 100 <= train_rows <= 2000000 or not 100 <= heldout_rows <= 200000:
        raise ValueError("Invalid long-run feature budget")
    manifest = load_manifest(dataset)
    if manifest.get("selection", {}).get("processor") != "ultimate-champion-winners-v1":
        raise ValueError("Use the strict Ultimate Champion winning-perspective corpus")
    model, parent = load_checkpoint(replay.removeprefix("all/"), device)
    if parent.get("schema") != TRANSFORMER_SCHEMA or parent["vocabulary"] != manifest["vocabulary"]:
        raise ValueError("Incompatible frozen replay encoder")
    if any(c not in manifest["vocabulary"] for c in cards):
        raise ValueError("Target deck has a card missing from the replay vocabulary")
    torch.set_num_threads(4)
    model.eval()
    width = parent["config"]["hidden"] + 32
    capacity_bytes = (train_rows * 2 + heldout_rows * 2) * (width * 4 + 48)
    if shutil.disk_usage(store.WORKSPACE).free < capacity_bytes + 8 * 1024**3:
        raise ValueError("Insufficient disk space for bounded placement features")
    directory = store.WORKSPACE / "placement-long-datasets" / store.identifier("ultimate-tiles-v2")
    directory.mkdir(parents=True)
    parent_hash = store.sha256(checkpoint_path(replay.removeprefix("all/")))
    metadata = {
        "id": directory.name, "schema": SCHEMA, "status": "preparing", "created_at": store.utc(),
        "cards": cards, "hidden": parent["config"]["hidden"], "source_dataset": dataset,
        "source_manifest_sha256": store.sha256(dataset_dir(dataset) / "manifest.json"),
        "replay_reference": "all/" + replay.removeprefix("all/"), "replay_sha256": parent_hash,
        "seed": seed, "splits": {}, "neural_board_features": False,
        "scope": "Ultimate Champion deployment events; no invented board, hand or elixir.",
        "training": "Pool base/evolved/hero card families but retain actual encoder tokens. "
                    "Re-encode horizontal reflection of history and target; no feature-space mirroring.",
        "holdout": "Original battle splits; exact configured card forms only; unmirrored.",
        "test_note": "Existing event corpus benchmark, not a fresh live or independent outcome benchmark.",
        "source_sha256": {name: store.sha256(Path(__file__).with_name(name)) for name in
                          ("placement_long_data.py", "transformer_policy.py", "multideck_data.py")},
    }
    store.atomic_json(directory / "manifest.json", metadata)
    rng, seen = np.random.default_rng(seed), {}
    names = {v: k for k, v in manifest["vocabulary"].items()}
    try:
        for split in ("train", "validation", "test"):
            training = split == "train"
            descriptors = manifest["splits"][split]["shards"]
            maximum = train_rows if training else heldout_rows
            per_card = maximum // (8 * len(descriptors))
            if per_card < 1:
                raise ValueError("Feature budget must cover each card in every shard")
            capacity = maximum * (2 if training else 1)
            specs = {"joint": ((capacity, width), np.float32), "target": ((capacity,), np.int64),
                     "card": ((capacity,), np.int64), "battle": ((capacity,), "S32"),
                     "tick": ((capacity,), np.int32), "mirrored": ((capacity,), bool)}
            arrays = {k: np.lib.format.open_memmap(directory / f"{split}-{k}.npy",
                                                  mode="w+", dtype=dtype, shape=shape)
                      for k, (shape, dtype) in specs.items()}
            groups = token_groups(manifest["vocabulary"], cards, training)
            count, counts, actual_forms, audit = 0, Counter(), Counter(), []
            seen[split] = set()
            for shard_index, descriptor in enumerate(descriptors):
                if cancel is not None and cancel.is_set():
                    raise KeyboardInterrupt("Feature preparation cancelled")
                data = load_shard(dataset_dir(dataset), descriptor)
                ids = select_rows(data, groups, per_card, rng)
                selected = data["rows"][ids]
                battles = selected[:, 0]
                if (not np.all(data["battle_quality"][battles] == 3)
                        or not np.all(data["outcome_known"][battles])
                        or not np.all(data["outcomes"][battles] * (1 - 2 * selected[:, 1]) == 1)):
                    raise ValueError("Wrong league or non-winning placement target")
                fingerprints = set(data["fingerprints"][battles].tolist())
                if any(fingerprints & other for name, other in seen.items() if name != split):
                    raise ValueError("Cross-split battle leakage")
                seen[split].update(fingerprints)
                for start in range(0, len(ids), 128):
                    if cancel is not None and cancel.is_set():
                        raise KeyboardInterrupt("Feature preparation cancelled")
                    chunk = ids[start:start + 128]
                    source = observations(data, chunk, history_length=HISTORY, age_seconds=AGE_SECONDS)
                    source["action"] = data["rows"][chunk, 4].astype(np.int64)
                    if (source["history"][..., 1] < 0).any():
                        raise ValueError("Future event in placement features")
                    target_cards = source["deck"][np.arange(len(chunk)), (source["action"] - 2) // 576]
                    family = np.array([groups[int(token)] for token in target_cards], dtype=np.int64)
                    counts.update(cards[int(i)] for i in family)
                    actual_forms.update(names[int(token)] for token in target_cards)
                    for mirrored in ((False, True) if training else (False,)):
                        values = mirror_batch(source, np.ones(len(chunk), dtype=bool)) if mirrored else source
                        batch = {k: torch.as_tensor(v, device=device) for k, v in values.items() if k != "action"}
                        tokens, deck = model.encode(batch)
                        slots = torch.as_tensor((values["action"] - 2) // 576, device=device)
                        joint = torch.cat((tokens[:, -1], deck[torch.arange(len(chunk), device=device), slots]), -1)
                        end = count + len(chunk)
                        arrays["joint"][count:end] = joint.float().cpu().numpy()
                        arrays["target"][count:end] = (values["action"] - 2) % 576
                        arrays["card"][count:end] = family
                        arrays["battle"][count:end] = data["fingerprints"][data["rows"][chunk, 0]]
                        arrays["tick"][count:end] = data["rows"][chunk, 2]
                        arrays["mirrored"][count:end] = mirrored
                        count = end
                audit.append({"file": descriptor["file"], "sha256": descriptor["sha256"], "selected": len(ids)})
                progress(stage="encoding", dataset=directory.name, split=split, shard=shard_index + 1,
                         shards=len(descriptors), feature_rows=count)
            if not count:
                raise ValueError("A placement split is empty")
            for value in arrays.values():
                value.flush()
            del arrays
            metadata["splits"][split] = {
                "rows": count, "original_plays": count // (2 if training else 1),
                "games": len(seen[split]), "by_card_original": dict(counts),
                "actual_forms": dict(actual_forms), "source_shards": audit,
                "files": {k: {"file": f"{split}-{k}.npy",
                              "sha256": store.sha256(directory / f"{split}-{k}.npy")} for k in specs}}
            store.atomic_json(directory / "manifest.json", metadata)
        if store.sha256(checkpoint_path(replay.removeprefix("all/"))) != parent_hash:
            raise ValueError("Replay encoder changed during preparation")
        metadata.update(status="completed", completed_at=store.utc())
    except BaseException as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        store.atomic_json(directory / "manifest.json", metadata)
    return metadata


def load(reference, splits=("train", "validation", "test")):
    directory = store.contained(store.WORKSPACE / "placement-long-datasets", reference)
    metadata = store.read_json(directory / "manifest.json", {})
    if metadata.get("schema") != SCHEMA or metadata.get("status") != "completed":
        raise ValueError("Completed v2 placement features required")
    output = {}
    for split in splits:
        descriptor = metadata["splits"][split]
        rows = descriptor["rows"]
        arrays = {}
        for key, entry in descriptor["files"].items():
            path = store.contained(directory, entry["file"])
            if store.sha256(path) != entry["sha256"]:
                raise ValueError("Placement feature integrity failure")
            arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)[:rows]
            if len(arrays[key]) != rows:
                raise ValueError("Placement feature row mismatch")
        if arrays["joint"].shape != (rows, metadata["hidden"] + 32):
            raise ValueError("Placement feature width mismatch")
        if not np.all((arrays["target"] >= 0) & (arrays["target"] < 576)):
            raise ValueError("Invalid placement target")
        output[split] = arrays
    return metadata, output
