"""Reviewed human recordings for exact-deck replay-policy specialization."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from royale import store
from royale.demonstrations import finite
from royale.live_policy import _history_tensors, visible_mask
from royale.multideck_data import load_manifest
from royale.transformer_policy import AGE_SECONDS, DELAY_BOUNDS, HISTORY
from royale.vision import Profile, critical_ready

SCHEMA = "reviewed-replay-demonstrations-v1"


def directory(dataset_id):
    return store.contained(store.WORKSPACE / "replay-demonstrations", dataset_id)


def import_demonstrations(path, vocabulary, profile):
    path = Path(path).resolve()
    manifest = store.read_json(path, {})
    if (manifest.get("schema") != SCHEMA
            or manifest.get("provenance") != "authorized-real-recordings"
            or not manifest.get("authorization") or not manifest.get("annotation_review")):
        raise ValueError("Reviewed, authorized human recordings are required")
    profile = Profile.model_validate(profile) if isinstance(profile, dict) else profile
    deck = sorted(profile.deck)
    if any(card not in vocabulary for card in deck):
        raise ValueError("Demonstration deck is absent from the replay vocabulary")
    parts = {s: [] for s in ("train", "validation", "test")}
    groups, frames, episodes, records = {}, set(), set(), []
    for episode in manifest.get("episodes", []):
        split = episode.get("split")
        if (split not in parts or sorted(episode.get("deck", [])) != deck
                or episode.get("controller") != "human"
                or episode.get("recording_origin") != "new-human-session"
                or not all(episode.get(k) for k in (
                    "battle_id", "recording_id", "player_id", "patch", "consent",
                    "skill_evidence", "corpus_overlap_review"))):
            raise ValueError("Human provenance, exact current deck and overlap review are required")
        try:
            recorded = datetime.fromisoformat(episode["recorded_at"])
            if recorded.tzinfo is None:
                raise ValueError
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("Recording needs a timezone-aware date") from exc
        key = (episode["battle_id"], episode.get("perspective"))
        if key in episodes or key[1] not in (0, 1):
            raise ValueError("Duplicate demonstration perspective")
        episodes.add(key)
        for group in ("battle:" + key[0], "recording:" + episode["recording_id"]):
            if group in groups and groups[group] != split:
                raise ValueError("Battle or recording leakage across demonstration splits")
            groups[group] = split
        levels = episode.get("levels", {})
        if (set(levels) != set(deck) or any(type(v) is not int or not 0 <= v <= 20 for v in levels.values())):
            raise ValueError("Explicit card levels (zero for unknown) are required")
        previous = -1.
        if not episode.get("samples"):
            raise ValueError("Empty human demonstration episode")
        for sample in episode["samples"]:
            obs = sample.get("observation") or {}
            when, action_time, action = sample.get("time"), sample.get("action_time"), sample.get("action")
            if (sample.get("label_source") != "human-reviewed" or not sample.get("reviewer")
                    or not finite(when) or when <= previous or when < 0
                    or not finite(action_time) or not 0 <= action_time - when <= .5
                    or type(action) is not int or not 0 <= action < 4610
                    or not obs.get("valid") or not obs.get("battle")
                    or not obs.get("clock", {}).get("valid") or obs["clock"].get("elapsed") != when):
                raise ValueError("Causal, synchronized and human-reviewed action labels are required")
            hand = obs.get("hand", [])
            if (len(hand) != 4 or len(set(hand)) != 4 or any(card not in deck for card in hand)
                    or not finite(obs.get("elixir")) or not 0 <= obs["elixir"] <= 10
                    or not critical_ready(obs)):
                raise ValueError("Reviewed samples require readable hand and elixir, including WAIT")
            if any(k.startswith(("enemy_hand", "enemy_elixir", "opponent_hand", "opponent_elixir"))
                   for k in obs):
                raise ValueError("Private opponent telemetry is forbidden")
            for event in obs.get("events", []):
                if (not finite(event.get("time")) or not 0 <= event["time"] < when
                        or event.get("side") not in ("own", "enemy")
                        or event.get("kind") not in ("play", "ability", "generic_ability")):
                    raise ValueError("Event history must be public and strictly earlier")
                if event.get("kind") == "play":
                    tile = event.get("tile")
                    if (event.get("card") not in vocabulary or not isinstance(tile, list) or len(tile) != 2
                            or not all(finite(v) for v in tile)
                            or not 0 <= tile[0] <= 17 or not 0 <= tile[1] <= 31):
                        raise ValueError("Reviewed deployment event needs a known card and valid tile")
            if not visible_mask(obs, profile)[action]:
                raise ValueError("Reviewed action is not legal in the observed hand/elixir")
            image = store.contained(path.parent, sample["image"])
            digest = store.sha256(image)
            if digest != sample.get("image_sha256") or cv2.imread(str(image)) is None:
                raise ValueError("Reviewed frame checksum or decoding failure")
            if digest in frames:
                raise ValueError("Duplicate frame across demonstration examples")
            frames.add(digest)
            history = _history_tensors(obs, vocabulary, history_length=HISTORY,
                                       age_seconds=AGE_SECONDS, strictly_before=True)
            arrays = {key: value.numpy() for key, value in history.items()}
            known = sample.get("delay_reviewed") is True
            seconds = sample.get("delay_seconds") if known else 0.
            if known and (not sample.get("timing_reviewer") or not finite(seconds) or seconds < 0
                          or (action >= 2 and seconds != 0)):
                raise ValueError("Timing supervision needs a reviewed nonnegative observed delay")
            arrays.update(deck=np.array([[vocabulary[c] for c in deck]], dtype=np.int64),
                          levels=np.array([[levels[c] / 16 for c in deck]], dtype=np.float32),
                          clock=np.array([[when / 360]], dtype=np.float32),
                          action=np.array([action], dtype=np.int64),
                          delay_seconds=np.array([seconds], dtype=np.float32),
                          delay_known=np.array([known], dtype=bool),
                          delay_bin=np.array([np.searchsorted(DELAY_BOUNDS, seconds)], dtype=np.int64))
            parts[split].append(arrays)
            previous = when
        records.append({k: episode[k] for k in (
            "battle_id", "recording_id", "player_id", "recorded_at", "patch", "skill_evidence",
            "consent", "corpus_overlap_review", "split")})
    if any(not rows for rows in parts.values()):
        raise ValueError("Independent reviewed train, validation and test recordings are required")
    dataset_id = store.identifier("reviewed-replay")
    target = directory(dataset_id)
    target.mkdir(parents=True)
    metadata = {"id": dataset_id, "schema": SCHEMA, "created_at": store.utc(),
                "source_sha256": store.sha256(path), "vocabulary": vocabulary, "deck": deck,
                "authorization": manifest["authorization"], "annotation_review": manifest["annotation_review"],
                "records": records, "history_length": HISTORY, "age_seconds": AGE_SECONDS,
                "splits": {}, "limitations": [
                    "Human review and corpus non-overlap are annotator attestations, not independent certification.",
                    "Real hand/elixir check label legality; this replay model does not encode them."]}
    for split, rows in parts.items():
        arrays = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
        filename = split + ".npz"
        np.savez_compressed(target / filename, **arrays)
        metadata["splits"][split] = {"file": filename, "rows": len(rows),
                                    "sha256": store.sha256(target / filename)}
    store.atomic_json(target / "manifest.json", metadata)
    return metadata


def load_demonstrations(dataset_id, vocabulary, deck):
    target = directory(dataset_id)
    metadata = store.read_json(target / "manifest.json", {})
    if (metadata.get("schema") != SCHEMA or metadata.get("vocabulary") != vocabulary
            or metadata.get("deck") != sorted(deck)
            or metadata.get("history_length") != HISTORY or metadata.get("age_seconds") != AGE_SECONDS):
        raise ValueError("Reviewed demonstration deck or input contract mismatch")
    splits = {}
    for split in ("train", "validation", "test"):
        descriptor = metadata["splits"][split]
        path = store.contained(target, descriptor["file"])
        if store.sha256(path) != descriptor["sha256"]:
            raise ValueError("Reviewed demonstration integrity failure")
        with np.load(path, allow_pickle=False) as archive:
            splits[split] = {k: archive[k] for k in archive.files}
        if len(splits[split]["action"]) != descriptor["rows"]:
            raise ValueError("Reviewed demonstration row count mismatch")
    return metadata, splits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--replay-dataset", required=True)
    args = parser.parse_args(argv)
    vocabulary = load_manifest(args.replay_dataset)["vocabulary"]
    result = import_demonstrations(args.manifest, vocabulary, store.read_json(args.profile))
    print(result["id"], flush=True)


if __name__ == "__main__":
    main()
