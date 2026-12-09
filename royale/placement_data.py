"""Audited Ultimate Champion placement examples from reviewed pre-play frames."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from royale import store
from royale.board_state import TOWERS
from royale.cards import CARDS
from royale.demonstrations import OBSERVABLE, finite
from royale.placement_model import BOARD_V2_SCHEMA, category, features, proposal_for_card

SCHEMA = "reviewed-ultimate-placement-v1"
SPLITS = ("train", "validation", "test")
EXTRA_OBSERVABLE = {"observation_age_seconds", "input_delay_seconds", "recent_enemy_positions",
                    "live_spell_timing"}


def audit_replay(dataset_id):
    from royale.multideck_data import dataset_dir, load_manifest, load_shard
    manifest = load_manifest(dataset_id)
    if manifest.get("selection", {}).get("processor") != "ultimate-champion-winners-v1":
        raise ValueError("Audit requires the Ultimate Champion winner corpus")
    inspected = {}
    for split in SPLITS:
        descriptor = manifest["splits"][split]["shards"][0]
        data = load_shard(dataset_dir(dataset_id), descriptor)
        inspected[split] = {"file": descriptor["file"], "sha256_verified": True,
                            "arrays": {k: list(v.shape) for k, v in data.items()}}
    unknown = manifest.get("quality", {}).get("unknown", [])
    required = {"live units", "hand", "elixir", "tower HP"}
    return {"dataset": dataset_id, "manifest_sha256": store.sha256(dataset_dir(dataset_id) / "manifest.json"),
            "counts": manifest["counts"], "declared_unknown": unknown, "sampled_shards": inspected,
            "scope": "Input contract plus one checksum-verified shard per split, not a full raw-corpus audit.",
            "board_training_ready": False,
            "reason": ("Required board fields are explicitly absent from the event-history contract."
                       if required <= set(unknown) else "No reviewed pre-play board observations verified."),
            "required_collection": ["authorized pre-play video frames", "reviewed current units and tower HP",
                                    "readable own hand and elixir", "league and outcome evidence"],
            "not_reconstructable_exactly": [
                "Current unit positions, health, targets and deaths from deployment events alone.",
                "Tower HP and true hand/elixir without additional observations or verified engine state."]}


def validate_observation(obs, when):
    if (not obs.get("valid") or not obs.get("battle") or not obs.get("board_ready")
            or not (obs.get("clock") or {}).get("valid") or obs["clock"].get("elapsed") != when
            or not finite(obs["clock"].get("remaining")) or not 0 <= obs["clock"]["remaining"] <= 600
            or not finite(obs.get("elixir")) or not 0 <= obs["elixir"] <= 10):
        raise ValueError("A readable synchronized board, clock and own elixir are required")
    if any(k.startswith(("enemy_hand", "enemy_elixir", "opponent_hand", "opponent_elixir")) for k in obs):
        raise ValueError("Private opponent state is forbidden")
    for name in TOWERS:
        tower = (obs.get("towers") or {}).get(name)
        if not isinstance(tower, dict) or type(tower.get("valid")) is not bool:
            raise ValueError("All towers need explicit observed/unknown status")
        if tower["valid"] and (not finite(tower.get("hp")) or not 0 <= tower["hp"] <= 50000
                               or tower.get("max_hp") is not None and (
                                   not finite(tower["max_hp"]) or not tower["hp"] <= tower["max_hp"] <= 50000
                                   or tower["max_hp"] <= 0)):
            raise ValueError("Invalid observed tower health")
    for key in ("observation_age_seconds", "input_delay_seconds"):
        if not finite(obs.get(key)) or not 0 <= obs[key] <= (.5 if key.startswith("observation") else 2):
            raise ValueError("Explicit bounded observation and input timing are required")
    if not isinstance(obs.get("entities"), list):
        raise ValueError("Reviewed visible entities must be explicit, including an empty board")
    for entity in obs["entities"]:
        xy = entity.get("tile")
        velocity = entity.get("velocity", [0., 0.])
        hp = entity.get("health_fraction")
        if (entity.get("visible") is not True or entity.get("team") not in ("own", "enemy")
                or not isinstance(xy, list) or len(xy) != 2 or not all(finite(v) for v in xy)
                or not 0 <= xy[0] <= 17 or not 0 <= xy[1] <= 31
                or not finite(entity.get("confidence")) or not .5 <= entity["confidence"] <= 1
                or not isinstance(velocity, list) or len(velocity) != 2
                or not all(finite(v) and abs(v) <= 10 for v in velocity)
                or type(entity.get("motion_samples", 0)) is not int
                or not 0 <= entity.get("motion_samples", 0) <= 100
                or hp is not None and (not finite(hp) or not 0 <= hp <= 1)
                or not finite(entity.get("position_uncertainty_tiles", 0))
                or not 0 <= entity.get("position_uncertainty_tiles", 0) <= 6):
            raise ValueError("Invalid reviewed entity position, team, motion or health")
    for event in obs.get("events", []):
        if not finite(event.get("time")) or not 0 <= event["time"] < when:
            raise ValueError("Events must be strictly before the decision frame")
    if obs.get("recent_enemy_positions"):
        raise ValueError("Import visible frames only; unreviewed lost-track history is not accepted")


def import_examples(path, profile):
    from royale.board_tactics import select
    from royale.live_policy import decode, visible_mask
    from royale.placement_diagnostics import start_trace
    from royale.vision import Profile
    path = Path(path).resolve()
    source = store.read_json(path, {})
    profile = Profile.model_validate(profile) if isinstance(profile, dict) else profile.model_copy(deep=True)
    profile.positioning_strategy = "threat_aware"
    if (source.get("schema") != SCHEMA or source.get("provenance") != "authorized-real-recordings"
            or not source.get("authorization") or not source.get("annotation_review")):
        raise ValueError("Authorized and reviewed real-frame provenance is required")
    parts, records = {s: [] for s in SPLITS}, {s: [] for s in SPLITS}
    groups, images, episodes, times = {}, set(), set(), {s: [] for s in SPLITS}
    holdout = source.get("holdout", {})
    if (not isinstance(holdout, dict) or set(holdout) - {"player_disjoint", "chronological"}
            or any(type(v) is not bool for v in holdout.values())):
        raise ValueError("Invalid holdout flags")
    for episode in source.get("episodes", []):
        split = episode.get("split")
        if (split not in parts or sorted(episode.get("deck", [])) != sorted(profile.deck)
                or episode.get("league") != "Ultimate Champion" or episode.get("controller") != "human"
                or episode.get("coordinate_system") != "own-bottom-18x32"
                or not all(episode.get(k) for k in (
                    "battle_id", "recording_id", "player_id", "patch", "consent", "league_evidence",
                    "corpus_overlap_review"))):
            raise ValueError("Exact-deck Ultimate Champion human provenance and coordinate review are required")
        result = episode.get("result") or {}
        if result.get("outcome") != 1 or result.get("reviewed") is not True or not result.get("evidence"):
            raise ValueError("Winner-only training needs a reviewed result with evidence")
        try:
            date = datetime.fromisoformat(episode["recorded_at"])
            if date.tzinfo is None:
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Timezone-aware recording date is required") from exc
        times[split].append(date)
        key = (episode["battle_id"], episode.get("perspective"))
        if key in episodes or type(key[1]) is not int or key[1] not in (0, 1):
            raise ValueError("Duplicate battle perspective")
        episodes.add(key)
        for field in ("battle_id", "recording_id", *(("player_id",) if holdout.get("player_disjoint") else ())):
            group = (field, episode[field])
            if group in groups and groups[group] != split:
                raise ValueError("Battle, recording or player leakage across splits")
            groups[group] = split
        levels = episode.get("levels", {})
        if set(levels) != set(profile.deck) or any(type(v) is not int or not 0 <= v <= 20 for v in levels.values()):
            raise ValueError("Explicit levels, with zero for unknown, are required")
        profile.levels = levels
        previous, previous_frame = -1., -1
        if not episode.get("samples"):
            raise ValueError("Empty placement episode")
        for sample in episode["samples"]:
            when, action_time, action = sample.get("time"), sample.get("action_time"), sample.get("action")
            obs = sample.get("observation") or {}
            frame = obs.get("frame_id")
            if (sample.get("label_source") != "human-reviewed" or not sample.get("reviewer")
                    or sample.get("board_source") != "reviewed-preplay-frame"
                    or sample.get("board_coverage_reviewed") is not True
                    or not finite(when) or not 0 <= when <= 600 or when <= previous
                    or not finite(action_time) or not 0 < action_time - when <= .5
                    or type(frame) is not int or frame <= previous_frame
                    or type(action) is not int or not 2 <= action < 4610):
                raise ValueError("Placement labels require reviewed frames strictly before the play")
            validate_observation(obs, when)
            obs = {k: v for k, v in obs.items() if k in OBSERVABLE | EXTRA_OBSERVABLE}
            obs["entities"] = [{**e, "motion_samples": e.get("motion_samples", 0)} for e in obs["entities"]]
            legal = visible_mask(obs, profile)
            if not legal[action]:
                raise ValueError("Expert label fails conservative live legality; review or quarantine it")
            image = store.contained(path.parent, sample["image"])
            digest = store.sha256(image)
            if digest != sample.get("image_sha256") or cv2.imread(str(image)) is None:
                raise ValueError("Pre-play image integrity failure")
            if digest in images:
                raise ValueError("Duplicate pre-play frame")
            images.add(digest)
            card, tile = decode(action, sorted(profile.deck))
            neutral = np.zeros(4610)
            trace = start_trace(profile.deck, neutral, legal)
            select(obs, profile, legal, neutral, diagnostics=trace)
            proposal = proposal_for_card(trace, card)
            anchor = proposal.get("preferred_tile") if proposal else None
            values = features(obs, profile, card, anchor, extended=True)
            slot = sorted(profile.deck).index(card)
            values.update(legal=legal[2 + slot * 576:2 + (slot + 1) * 576],
                          target=np.int64(tile[1] * 18 + tile[0]))
            parts[split].append(values)
            records[split].append({
                "battle_id": episode["battle_id"], "recording_id": episode["recording_id"],
                "player_id": episode["player_id"], "patch": episode["patch"],
                "recorded_at": episode["recorded_at"], "league_evidence": episode["league_evidence"],
                "result": result, "corpus_overlap_review": episode["corpus_overlap_review"],
                "perspective": episode["perspective"], "image_sha256": digest,
                "image": str(image), "reviewer": sample["reviewer"], "time": when,
                "action_time": action_time, "card": card, "tile": list(tile),
                "lane": "left" if tile[0] < 9 else "right", "category": category(card),
                "observation": obs, "levels": levels, "anchor_source": "neutral_baseline_no_label_input"})
            previous, previous_frame = when, frame
    if any(not rows for rows in parts.values()):
        raise ValueError("Independent train, validation and test recordings are required")
    if holdout.get("chronological") and (
            max(times["train"]) >= min(times["validation"]) or max(times["validation"]) >= min(times["test"])):
        raise ValueError("Chronological split boundaries overlap")
    target = store.WORKSPACE / "placement-datasets" / store.identifier("ultimate-placement")
    target.mkdir(parents=True)
    metadata = {"id": target.name, "schema": SCHEMA, "created_at": store.utc(),
                "feature_schema": BOARD_V2_SCHEMA, "entity_features": 16,
                "entity_extra_features": ["motion_known", "uncertainty_known", "track_age",
                                          "track_age_known", "team_known", "identity_known"],
                "source_sha256": store.sha256(path), "profile": profile.model_dump(),
                "authorization": source["authorization"], "annotation_review": source["annotation_review"],
                "holdout": holdout, "splits": {}, "live_promoted": False,
                "limitations": ["League, visual review and overlap are annotator attestations.",
                                "Conservative live legality excludes some expert actions.",
                                "Winning-game actions are demonstrations, not proven optimal actions."]}
    for split in SPLITS:
        arrays = {k: np.stack([r[k] for r in parts[split]]) for k in parts[split][0]}
        np.savez_compressed(target / (split + ".npz"), **arrays)
        store.atomic_json(target / (split + ".json"), records[split])
        metadata["splits"][split] = {
            "rows": len(records[split]), "sha256": store.sha256(target / (split + ".npz")),
            "records_sha256": store.sha256(target / (split + ".json")),
            "by_card": dict(Counter(r["card"] for r in records[split])),
            "by_category": dict(Counter(r["category"] for r in records[split])),
            "games": len({r["battle_id"] for r in records[split]})}
    store.atomic_json(target / "manifest.json", metadata)
    return metadata


def load_dataset(reference):
    directory = store.contained(store.WORKSPACE / "placement-datasets", reference)
    metadata = store.read_json(directory / "manifest.json", {})
    if metadata.get("schema") != SCHEMA:
        raise ValueError("Reviewed placement dataset required; action-only replays cannot substitute")
    arrays, records = {}, {}
    for split in SPLITS:
        item = metadata["splits"][split]
        for suffix, key in ((".npz", "sha256"), (".json", "records_sha256")):
            if store.sha256(directory / (split + suffix)) != item[key]:
                raise ValueError("Placement dataset integrity failure")
        with np.load(directory / (split + ".npz"), allow_pickle=False) as archive:
            arrays[split] = {k: archive[k] for k in archive.files}
        records[split] = store.read_json(directory / (split + ".json"))
        if len(records[split]) != item["rows"] or len(arrays[split]["target"]) != item["rows"]:
            raise ValueError("Placement row count mismatch")
    return metadata, arrays, records
