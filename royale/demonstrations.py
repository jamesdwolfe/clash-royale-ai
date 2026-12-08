"""Import reviewed, synchronized expert demonstrations without inventing labels."""
from __future__ import annotations

import copy
import json
import math
from datetime import datetime
from pathlib import Path

import cv2

from royale import store
from royale.live_policy import visible_mask
from royale.opponent import OpponentBelief
from royale.simulator import DECK, profile

SCHEMA = "reviewed-board-demonstrations-v1"
OBSERVABLE = {"schema", "valid", "battle", "board_ready", "confidence", "hand", "elixir",
              "clock", "towers", "entities", "events", "ability", "frame_id", "history_complete",
              "next_card", "hand_source", "hand_accepted", "elixir_verified", "battle_score",
              "battle_corroboration"}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def import_demonstrations(manifest_path):
    path = Path(manifest_path).resolve()
    manifest = store.read_json(path)
    if (not manifest or manifest.get("schema") != SCHEMA
            or manifest.get("provenance") != "authorized-real-recordings"
            or not manifest.get("authorization") or not manifest.get("annotation_review")):
        raise ValueError("Reviewed authorized real recordings and provenance are required")
    splits = {name: [] for name in ("train", "validation", "test")}
    groups, frames, ids, players = {}, {}, set(), {}
    times = {name: [] for name in splits}
    holdout = manifest.get("holdout") or {}
    if (not isinstance(holdout, dict) or set(holdout) - {"player_disjoint", "chronological"}
            or any(type(v) is not bool for v in holdout.values())):
        raise ValueError("Holdout options must be explicit boolean player_disjoint/chronological flags")
    for episode in manifest.get("episodes", []):
        split, battle = episode.get("split"), episode.get("battle_id")
        if split not in splits or not battle or not episode.get("recording_id"):
            raise ValueError("Each episode needs a split, battle ID and recording ID")
        key = (battle, episode.get("perspective"))
        if key in ids or key[1] not in (0, 1):
            raise ValueError("Duplicate episode or missing perspective")
        ids.add(key)
        for group in ("battle:" + battle, "recording:" + episode["recording_id"]):
            if group in groups and groups[group] != split:
                raise ValueError("Battle/recording leakage across splits")
            groups[group] = split
        if (not episode.get("patch") or not episode.get("player_id")
                or not episode.get("skill_evidence") or not episode.get("consent")):
            raise ValueError("Patch, player, skill evidence and consent must be documented")
        player = episode["player_id"]
        if holdout.get("player_disjoint") and player in players and players[player] != split:
            raise ValueError("Player leakage across requested player-disjoint splits")
        players[player] = split
        if holdout.get("chronological"):
            try:
                stamp = datetime.fromisoformat(episode.get("recorded_at", ""))
                if stamp.tzinfo is None:
                    raise ValueError("Timestamp needs timezone")
                times[split].append(stamp)
            except (ValueError, TypeError) as exc:
                raise ValueError("Chronological splits require timezone-aware recorded_at") from exc
        result = episode.get("result") or {}
        if (type(result.get("outcome")) is not int or result.get("outcome") not in (-1, 0, 1) or not result.get("reviewed")
                or not finite(result.get("time"))):
            raise ValueError("A reviewed terminal result is required")
        if sorted(episode.get("deck", [])) != list(DECK):
            raise ValueError("Board demonstrations currently support the eight starter cards")
        p = profile()
        costs = episode.get("costs")
        if costs != p.costs:
            raise ValueError("Demonstration costs must match the supported action contract")
        p.levels = episode.get("levels", {})
        if any(type(v) is not int or not 0 <= v <= 20 for v in p.levels.values()):
            raise ValueError("Invalid card levels")
        belief, previous_time, previous_frame = OpponentBelief(costs), -1., -1
        samples = []
        for sample in episode.get("samples", []):
            obs = sample.get("observation") or {}
            when, action_time = sample.get("time"), sample.get("action_time")
            frame_id, action = obs.get("frame_id"), sample.get("action")
            if (not finite(when) or not finite(action_time) or when <= previous_time
                    or not 0 <= action_time - when <= .5 or action_time > result["time"]
                    or type(frame_id) is not int or frame_id <= previous_frame
                    or sample.get("label_source") != "human-reviewed"
                    or type(action) is not int or not 0 <= action < 4610):
                raise ValueError("Samples need causal reviewed labels and increasing synchronized timestamps")
            if any(k.startswith(("enemy_hand", "enemy_elixir", "opponent_hand", "opponent_elixir"))
                   for k in obs):
                raise ValueError("Private opponent telemetry is not an observation")
            image = store.contained(path.parent, sample["image"])
            checksum = store.sha256(image)
            if checksum != sample.get("image_sha256"):
                raise ValueError("Recording frame checksum mismatch")
            if cv2.imread(str(image)) is None:
                raise ValueError("Unreadable recording frame")
            if checksum in frames and frames[checksum] != split:
                raise ValueError("Duplicate frame leakage across splits")
            frames[checksum] = split
            obs = {k: copy.deepcopy(v) for k, v in obs.items() if k in OBSERVABLE}
            clock = obs.get("clock") or {}
            if not clock.get("valid") or clock.get("elapsed") != when:
                raise ValueError("Observation clock must match the synchronized sample")
            if any(not finite(e.get("time")) or e["time"] > when for e in obs.get("events", [])):
                raise ValueError("Future or untimed events cannot be policy inputs")
            if not obs.get("board_ready") or not visible_mask(obs, p)[action]:
                raise ValueError("Demonstration action is illegal or board is unreadable")
            obs["opponent_belief"] = belief.observe(obs)
            from royale.competitive_policy import features
            features(obs, p)
            samples.append({"observation": obs, "action": action, "time": when,
                            "action_time": action_time, "image_sha256": checksum})
            previous_time, previous_frame = when, frame_id
        if not samples:
            raise ValueError("Empty demonstration episode")
        splits[split].append({k: copy.deepcopy(episode[k]) for k in (
            "battle_id", "recording_id", "perspective", "patch", "player_id", "skill_evidence",
            "consent", "deck", "costs", "result")} | {"samples": samples, "levels": p.levels,
                                                   "recorded_at": episode.get("recorded_at")})
    if any(not episodes for episodes in splits.values()):
        raise ValueError("Independent train, validation and test recordings are required")
    if holdout.get("chronological") and (max(times["train"]) >= min(times["validation"])
                                         or max(times["validation"]) >= min(times["test"])):
        raise ValueError("Chronological split boundaries overlap or are reversed")
    dataset_id = store.identifier("expert-board")
    directory = store.WORKSPACE / "demonstrations" / dataset_id
    directory.mkdir(parents=True)
    metadata = {"id": dataset_id, "schema": SCHEMA, "created_at": store.utc(),
                "source_sha256": store.sha256(path), "authorization": manifest["authorization"],
                "annotation_review": manifest["annotation_review"], "splits": {},
                "holdout": holdout,
                "limitations": ["Review and skill evidence are supplied by the annotator, not independently certified"]}
    for split, episodes in splits.items():
        target = directory / (split + ".json")
        store.atomic_json(target, episodes)
        metadata["splits"][split] = {"episodes": len(episodes), "sha256": store.sha256(target)}
    store.atomic_json(directory / "manifest.json", metadata)
    return metadata


def load_split(dataset_id, split):
    if split not in ("train", "validation", "test"):
        raise ValueError("Invalid demonstration split")
    directory = store.contained(store.WORKSPACE / "demonstrations", dataset_id)
    metadata = store.read_json(directory / "manifest.json", {})
    path = directory / (split + ".json")
    if (metadata.get("schema") != SCHEMA or not path.exists()
            or store.sha256(path) != metadata.get("splits", {}).get(split, {}).get("sha256")):
        raise ValueError("Demonstration dataset integrity failure")
    return json.loads(path.read_text(encoding="utf-8"))
