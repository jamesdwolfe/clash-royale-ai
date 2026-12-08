"""League-aware replay weighting without dropping decks or changing battle splits."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import os
import shutil

import numpy as np

from royale import store
from royale.multideck_data import SOURCE_ORDER, dataset_dir, load_manifest, load_shard, root
from royale.replay_adapters import QUALITY_TIERS as TIERS, battle_fingerprint, iter_source, replay_tier
from royale.replay_sources import verify_source
from royale.sources import check_cancel

def demonstration_weights(arrays, winner_weight=1.5, expert_weight=3.0):
    outcomes = arrays["perspective_outcome"]
    tiers = arrays.get("quality_tier", np.zeros_like(outcomes))
    return np.where(outcomes == 1, np.where(tiers >= 2, expert_weight, winner_weight),
                    1.0).astype(np.float32)


def prepare_quality(parent_id, progress=lambda **kw: None, cancel=None, battles=None):
    parent = load_manifest(parent_id)
    if parent.get("focus") or parent.get("demonstration_quality"):
        raise ValueError("Choose the original broad all-deck corpus")
    parent_dir = dataset_dir(parent_id)
    parent_hash = store.sha256(parent_dir / "manifest.json")
    source_manifest = verify_source("il-1115") if battles is None else {"usage": "synthetic-test-only"}
    tiers, scanned, rejected = {}, 0, Counter()
    iterator = iter_source("il-1115") if battles is None else battles
    for battle, error in iterator:
        check_cancel(cancel)
        scanned += 1
        if error:
            rejected[error] += 1
        else:
            fingerprint = bytes.fromhex(battle_fingerprint(battle))
            tier = battle.get("quality_tier", 0)
            # Conflicting labels must not turn a duplicate into a stronger example.
            tiers[fingerprint] = min(tiers.get(fingerprint, tier), tier)
        if scanned % 10000 == 0:
            progress(stage="quality_metadata", scanned=scanned, accepted=len(tiers))

    directory = root() / "datasets" / store.identifier("all-quality")
    directory.mkdir(parents=True)
    result = copy.deepcopy(parent)
    coverage, split_ids = {}, {}
    try:
        for split, info in result["splits"].items():
            totals = Counter()
            deck_sets = {"all": set(), "winners": set(), "high_league_winners": set()}
            split_ids[split] = set()
            tier_counts = Counter()
            weight_sum = weight_squared = 0.0
            for number, descriptor in enumerate(info["shards"]):
                check_cancel(cancel)
                data = load_shard(parent_dir, descriptor)
                # Fixed-width bytes need padding restored when a digest ends in NUL.
                fingerprints = [fp.tobytes().ljust(32, b"\0") for fp in data["fingerprints"]]
                if split_ids[split].intersection(fingerprints):
                    raise ValueError("Duplicate fingerprints within parent split")
                split_ids[split].update(fingerprints)
                quality = np.array([tiers.get(fp, 0) if source == 0 else 0
                                    for fp, source in zip(fingerprints, data["sources"])], dtype=np.uint8)
                expected = data["sources"] == SOURCE_ORDER.index("il-1115")
                if any(fp not in tiers for fp, required in zip(fingerprints, expected) if required):
                    raise ValueError("Quality metadata did not match every November-15 parent battle")
                tier_counts.update(quality.tolist())
                outcomes = np.where(data["outcome_known"][:, None],
                                    data["outcomes"][:, None] * np.array([1, -1]), 2)
                winners = outcomes == 1
                expert = winners & (quality[:, None] >= 2)
                rows = data["rows"]
                row_outcomes = outcomes[rows[:, 0], rows[:, 1]]
                row_tiers = quality[rows[:, 0]]
                weights = demonstration_weights({"perspective_outcome": row_outcomes,
                                                  "quality_tier": row_tiers}).astype(np.float64)
                weight_sum += float(weights.sum())
                weight_squared += float(np.square(weights).sum())
                totals.update(battles=len(quality), perspectives=outcomes.size, rows=len(rows),
                              winner_perspectives=int(winners.sum()), high_league_winner_perspectives=int(expert.sum()),
                              winner_rows=int((row_outcomes == 1).sum()),
                              high_league_winner_rows=int(((row_outcomes == 1) & (row_tiers >= 2)).sum()),
                              high_league_winner_plays=int(((row_outcomes == 1) & (row_tiers >= 2)
                                                           & (rows[:, 4] >= 2)).sum()))
                for b, side in np.ndindex(outcomes.shape):
                    deck = tuple(data["decks"][b, side].tolist())
                    deck_sets["all"].add(deck)
                    if winners[b, side]:
                        deck_sets["winners"].add(deck)
                    if expert[b, side]:
                        deck_sets["high_league_winners"].add(deck)
                target = directory / descriptor["file"]
                try:
                    os.link(parent_dir / descriptor["file"], target)
                except OSError:
                    shutil.copy2(parent_dir / descriptor["file"], target)
                sidecar = target.with_suffix(".quality.npz")
                np.savez(sidecar, battle_quality=quality)
                descriptor.update(quality_file=sidecar.name, quality_sha256=store.sha256(sidecar))
                progress(stage="quality_shard", split=split, shard=number + 1, total=len(info["shards"]))
            coverage[split] = {
                **dict(totals), "tier_battles": {TIERS[k]: v for k, v in sorted(tier_counts.items())},
                "unique_decks": {k: len(v) for k, v in deck_sets.items()},
                "row_weight_effective_sample_size": weight_sum ** 2 / weight_squared,
                "effective_sample_size_note": "Weight concentration diagnostic, not independent experience; rows are correlated.",
            }
        if (split_ids["train"] & split_ids["validation"] or split_ids["train"] & split_ids["test"]
                or split_ids["validation"] & split_ids["test"]):
            raise ValueError("Parent contains overlapping battle splits")
        result.update(
            id=directory.name, created_at=store.utc(),
            parent_dataset={"id": parent_id, "sha256": parent_hash, "splits_verified": True},
            demonstration_quality={
                "version": "league-winner-v1", "tiers": TIERS, "coverage": coverage,
                "metadata_source": source_manifest, "scanned": scanned, "rejected": dict(rejected),
                "weights": {"other_or_unknown": 1.0, "winner": 1.5, "high_league_winner": 3.0},
                "high_league_definition": "Royal/Ultimate Champion or Grand Challenge winner's 10th-12th win",
                "exact_ratings_available": False,
                "retention": "All original battles, perspectives, rows, deck tokens and splits retained.",
                "inputs": "Outcome and league are loss/evaluation metadata only, never policy observations.",
            },
        )
        store.atomic_json(directory / "manifest.json", result)
        store.atomic_json(directory / "lineage-audit.json", {
            "status": "PASS", "parent_manifest_sha256": parent_hash,
            "checks": ["all parent shard hashes", "unchanged shard bytes and split hashes",
                       "every November-15 battle matched by fingerprint", "no battle split overlap"],
        })
        return result
    except BaseException as exc:
        store.atomic_json(directory / "failure.json", {"error": str(exc)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    args = parser.parse_args(argv)
    from royale.multideck import progress
    result = prepare_quality(args.parent, progress)
    progress(stage="complete", dataset_id=result["id"], quality=result["demonstration_quality"]["coverage"])


if __name__ == "__main__":
    main()
