"""Prepare strict single-league winner trajectories from verified league metadata."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import zipfile

import numpy as np

from royale import store
from royale.deck_focus import project_shard
from royale.multideck_data import SOURCE_ORDER, dataset_dir, load_manifest, load_shard, root
from royale.sources import check_cancel

PROCESSOR = "ultimate-champion-winners-v1"
ROYAL_PROCESSOR = "royal-champion-winners-v1"
LEAGUES = {2: ("Royal Champion", ROYAL_PROCESSOR, "royal-winners"),
           3: ("Ultimate Champion", PROCESSOR, "ultimate-winners")}
SPLITS = ("train", "validation", "test")


def winner_perspectives(data, quality_tier=3):
    """League is a collection label; outcome is interpreted from each actor's side."""
    if type(quality_tier) is not int or quality_tier not in LEAGUES:
        raise ValueError("Choose Royal or Ultimate Champion quality tier")
    quality = data.get("battle_quality")
    if quality is None or quality.shape != (len(data["decks"]),):
        raise ValueError("Winner selection requires battle quality metadata")
    if not np.isin(data["outcomes"][data["outcome_known"]], [-1, 0, 1]).all():
        raise ValueError("Invalid known battle outcome")
    eligible = ((quality == quality_tier) & (data["sources"] == SOURCE_ORDER.index("il-1115"))
                & data["outcome_known"])
    return eligible[:, None] & (data["outcomes"][:, None] * np.array([1, -1]) == 1)


def prepare_winners(parent_id, progress=lambda **kw: None, cancel=None, *, quality_tier=3):
    if type(quality_tier) is not int or quality_tier not in LEAGUES:
        raise ValueError("Choose Royal or Ultimate Champion quality tier")
    league, processor, prefix = LEAGUES[quality_tier]
    parent = load_manifest(parent_id)
    quality = parent.get("demonstration_quality", {})
    if (quality.get("version") != "league-winner-v1"
            or parent.get("focus") or parent.get("selection")):
        raise ValueError("Choose a complete league-enriched broad corpus")
    parent_dir = dataset_dir(parent_id)
    parent_hash = store.sha256(parent_dir / "manifest.json")
    directory = root() / "datasets" / store.identifier(prefix)
    directory.mkdir(parents=True)
    counts, exclusions, source_counts = Counter(), Counter(), Counter()
    coverage, splits, parent_ids, selected_ids = {}, {}, {}, {}
    deck_sets, card_counts = set(), Counter()
    names = {i: name for name, i in parent["vocabulary"].items()}
    try:
        for split in SPLITS:
            info = parent["splits"][split]
            descriptors, totals = [], Counter()
            parent_ids[split], selected_ids[split] = set(), set()
            parent_hasher, selected_hasher = hashlib.sha256(), hashlib.sha256()
            for number, descriptor in enumerate(info["shards"]):
                check_cancel(cancel)
                data = load_shard(parent_dir, descriptor)
                fingerprints = [fp.tobytes().ljust(32, b"\0") for fp in data["fingerprints"]]
                if (len(set(fingerprints)) != len(fingerprints)
                        or parent_ids[split].intersection(fingerprints)):
                    raise ValueError("Duplicate battle fingerprints in parent split")
                parent_ids[split].update(fingerprints)
                parent_hasher.update(b"".join(fingerprints))
                selected = winner_perspectives(data, quality_tier)
                counts["scanned_battles"] += len(fingerprints)
                is_source = data["sources"] == SOURCE_ORDER.index("il-1115")
                is_ultimate = is_source & (data["battle_quality"] == quality_tier)
                exclusions["other_source"] += int((~is_source).sum())
                exclusions["other_or_unknown_league"] += int((is_source & ~is_ultimate).sum())
                exclusions["unknown_outcome"] += int((is_ultimate & ~data["outcome_known"]).sum())
                exclusions["draw"] += int(
                    (is_ultimate & data["outcome_known"] & (data["outcomes"] == 0)).sum())
                if selected.any():
                    projected = project_shard(data, selected)
                    chosen = [fingerprints[b] for b in np.flatnonzero(selected.any(-1))]
                    selected_ids[split].update(chosen)
                    selected_hasher.update(b"".join(chosen))
                    filename = f"{split}-{len(descriptors):04d}.npz"
                    with zipfile.ZipFile(directory / filename, "w", compression=zipfile.ZIP_DEFLATED,
                                         compresslevel=1, allowZip64=True) as archive:
                        for key, value in projected.items():
                            with archive.open(key + ".npy", "w", force_zip64=True) as member:
                                np.save(member, value, allow_pickle=False)
                    labels = projected["rows"][:, 4]
                    entry = {
                        "file": filename, "sha256": store.sha256(directory / filename),
                        "battles": len(chosen), "perspectives": int(selected.sum()), "rows": len(labels),
                        "waits": int((labels == 0).sum()), "abilities": int((labels == 1).sum()),
                        "plays": int((labels >= 2).sum()),
                        "parent_file": descriptor["file"], "parent_sha256": descriptor["sha256"],
                        "parent_quality_sha256": descriptor.get("quality_sha256"),
                    }
                    descriptors.append(entry)
                    totals.update({k: entry[k] for k in
                                   ("battles", "perspectives", "rows", "waits", "abilities", "plays")})
                    for b, side in np.argwhere(selected):
                        deck = tuple(names[int(i)] for i in data["decks"][b, side])
                        deck_sets.add(deck)
                        card_counts.update(deck)
                if number == 0 or (number + 1) % 10 == 0 or number + 1 == len(info["shards"]):
                    progress(stage="winner_prepare", split=split, shard=number + 1,
                             total_shards=len(info["shards"]), **dict(totals))
            if parent_hasher.hexdigest() != info["hash"]:
                raise ValueError("Parent battle split hash mismatch")
            if not totals["rows"]:
                raise ValueError("Winner corpus needs nonempty inherited train/validation/test splits")
            splits[split] = {**dict(totals), "shards": descriptors, "hash": selected_hasher.hexdigest()}
            coverage[split] = dict(totals)
            source_counts[split] = totals["battles"]
            counts["accepted_battles"] += totals["battles"]
            for key in ("perspectives", "rows", "waits", "abilities", "plays"):
                counts[key] += totals[key]
        if (parent_ids["train"] & parent_ids["validation"] or parent_ids["train"] & parent_ids["test"]
                or parent_ids["validation"] & parent_ids["test"]):
            raise ValueError("Parent contains overlapping battle splits")
        if any(not selected_ids[s] <= parent_ids[s] for s in SPLITS):
            raise ValueError("Selected battle is absent from its parent split")
        if store.sha256(parent_dir / "manifest.json") != parent_hash:
            raise ValueError("Parent manifest changed during preparation")
        counts["known_outcomes"] = counts["accepted_battles"]
        source_counts["accepted"] = counts["accepted_battles"]
        result = copy.deepcopy(parent)
        result.update(
            id=directory.name, created_at=store.utc(), counts=dict(counts), splits=splits,
            source_counts={"il-1115": dict(source_counts)}, unique_decks=len(deck_sets),
            card_coverage=dict(card_counts), rejections={},
            parent_dataset={"id": parent_id, "sha256": parent_hash, "splits_verified": True},
            selection={
                "processor": processor, "league": league, "quality_tier": quality_tier,
                "perspective_outcome": 1, "source": "il-1115", "coverage": coverage,
                "excluded_battles": dict(exclusions),
                "rule": f"Exact tier {quality_tier} and a known win from the actor's perspective; no other leagues.",
                "opponent_events": "Retained as strictly earlier public history, never imitation targets.",
                "split_policy": "Whole winning trajectories inherit their parent's battle split.",
            },
            demonstration_quality={
                "version": processor, "metadata_source": quality["metadata_source"],
                "tiers": {str(quality_tier): league}, "coverage": coverage,
                "exact_ratings_available": False,
                "inputs": "League and outcome are selection/evaluation metadata, never policy inputs.",
                "retention": f"Only winning perspectives of {league}-labeled matches.",
            },
        )
        result["quality"].update(
            cohort=f"Winners of {league} collection matches, not verified individual ratings.",
            training="Winner-only behavior cloning; not evidence of live win rate or champion-level skill.",
            vocabulary="Parent token IDs retained for compatibility; card_coverage counts winning decks only.",
        )
        store.atomic_json(directory / "lineage-audit.json", {
            "status": "PASS", "parent": parent_id, "parent_manifest_sha256": parent_hash,
            "checks": ["all parent shard and quality sidecar hashes", "parent battle split hashes",
                       "no duplicate or overlapping parent battles",
                       f"exact tier {quality_tier} and known winning side",
                       "whole-perspective projection with remapped transitions",
                       "each child split is a subset of the corresponding parent split"],
            "counts": dict(counts),
        })
        store.atomic_json(directory / "manifest.json", result)
        return result
    except BaseException as exc:
        store.atomic_json(directory / "failure.json", {"error": str(exc), "counts": dict(counts)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, help="Completed league-enriched broad dataset ID")
    parser.add_argument("--quality-tier", type=int, choices=(2, 3), default=3)
    args = parser.parse_args(argv)
    from royale.multideck import progress
    result = prepare_winners(args.parent, progress, quality_tier=args.quality_tier)
    progress(stage="complete", dataset_id=result["id"], counts=result["counts"],
             coverage=result["selection"]["coverage"])


if __name__ == "__main__":
    main()
