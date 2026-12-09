"""Audited league cohorts and exact per-batch winner sampling."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from royale import store
from royale.multideck_data import dataset_dir, load_manifest, load_shard
from royale.ultimate_winners import LEAGUES, SPLITS, winner_perspectives


def batch_counts(size, royal_fraction):
    """Require exact, even cohort sizes so each also has equal WAIT/action draws."""
    if (type(size) is not int or size < 8 or not math.isfinite(royal_fraction)
            or not 0 <= royal_fraction < 1):
        raise ValueError("Invalid league mixture batch size or fraction")
    royal = round(size * royal_fraction)
    ultimate = size - royal
    if (not math.isclose(royal, size * royal_fraction, abs_tol=1e-9)
            or ultimate < 2 or ultimate % 2 or royal % 2
            or (royal_fraction > 0 and royal < 2)):
        raise ValueError("Batch size must give exact even Ultimate/Royal counts")
    return ultimate, royal


def _fingerprints(values):
    return [value.tobytes().ljust(32, b"\0") for value in values]


def verify_pair(ultimate, royal):
    """Check both cohorts against the same immutable parent battle assignments."""
    lineage = ultimate.get("parent_dataset") or {}
    if (not lineage.get("splits_verified") or not lineage.get("id")
            or royal.get("parent_dataset") != lineage):
        raise ValueError("League cohorts require the same verified parent split lineage")
    parent_dir = dataset_dir(lineage["id"])
    if store.sha256(parent_dir / "manifest.json") != lineage.get("sha256"):
        raise ValueError("League parent manifest changed")
    parent = load_manifest(lineage["id"])
    parent_ids = {}
    for split in SPLITS:
        fingerprints = []
        for shard in parent["splits"][split]["shards"]:
            path = parent_dir / shard["file"]
            if store.sha256(path) != shard["sha256"]:
                raise ValueError("League parent shard integrity failure")
            with np.load(path, allow_pickle=False) as archive:
                fingerprints.extend(_fingerprints(archive["fingerprints"]))
        if (len(set(fingerprints)) != len(fingerprints)
                or hashlib.sha256(b"".join(fingerprints)).hexdigest() != parent["splits"][split]["hash"]):
            raise ValueError("Invalid parent battle split hash or duplicate")
        parent_ids[split] = set(fingerprints)
    if any(parent_ids[a] & parent_ids[b] for a, b in
           (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Overlapping parent battle splits")

    all_ids, coverage, hashes = {s: set() for s in SPLITS}, {}, {}
    for manifest, tier in ((ultimate, 3), (royal, 2)):
        selection = manifest.get("selection", {})
        directory = dataset_dir(manifest["id"])
        audit = store.read_json(directory / "lineage-audit.json", {})
        if (selection.get("processor") != LEAGUES[tier][1]
                or selection.get("quality_tier") != tier
                or selection.get("perspective_outcome") != 1
                or manifest["vocabulary"] != parent["vocabulary"]
                or manifest.get("history_length") != parent.get("history_length")
                or manifest.get("interval_ticks") != parent.get("interval_ticks")
                or audit.get("status") != "PASS"
                or audit.get("parent_manifest_sha256") != lineage["sha256"]):
            raise ValueError("Invalid audited league winner cohort")
        coverage[str(tier)] = {}
        hashes[manifest["id"]] = store.sha256(directory / "manifest.json")
        for split in SPLITS:
            fingerprints, rows = [], 0
            for descriptor in manifest["splits"][split]["shards"]:
                data = load_shard(directory, descriptor)
                selected = winner_perspectives(data, tier)
                row = data["rows"]
                if (not selected.any(-1).all()
                        or not selected[row[:, 0], row[:, 1]].all()):
                    raise ValueError("League cohort contains non-winning or wrong-tier targets")
                fingerprints.extend(_fingerprints(data["fingerprints"]))
                rows += len(row)
            ids = set(fingerprints)
            if (not rows or len(ids) != len(fingerprints) or not ids <= parent_ids[split]
                    or all_ids[split] & ids
                    or rows != manifest["splits"][split]["rows"]
                    or hashlib.sha256(b"".join(fingerprints)).hexdigest() != manifest["splits"][split]["hash"]):
                raise ValueError("League battle split mismatch, duplicate, or wrong cohort assignment")
            all_ids[split].update(ids)
            coverage[str(tier)][split] = {"battles": len(ids), "rows": rows}
    return {"status": "PASS", "parent": lineage, "manifest_sha256": hashes, "coverage": coverage,
            "checks": ["immutable parent and child shards", "original battle split membership",
                       "no duplicate or overlapping games", "exact tier and known winning targets",
                       "matching vocabulary, history and timing schema"]}


class LeagueSampler:
    def __init__(self, ultimate, royal, seed, royal_fraction, *, batch_builder=None):
        from royale.multideck_learning import CorpusSampler
        options = {"batch_builder": batch_builder} if batch_builder is not None else {}
        self.royal_fraction = royal_fraction
        self.ultimate = CorpusSampler(
            dataset_dir(ultimate["id"]), ultimate["splits"]["train"]["shards"], seed, **options)
        self.royal = (CorpusSampler(dataset_dir(royal["id"]), royal["splits"]["train"]["shards"],
                                    seed + 1009, **options) if royal_fraction else None)
        self.shards = self.ultimate.shards + (self.royal.shards if self.royal else [])
        self.rng = self.ultimate.rng

    @property
    def visited(self):
        return ({("ultimate", i) for i in self.ultimate.visited}
                | ({("royal", i) for i in self.royal.visited} if self.royal else set()))

    @property
    def schedule(self):
        return self.ultimate.schedule

    def state(self):
        return {name: {"rng": sampler.rng.bit_generator.state,
                       "schedule": sampler.schedule, "current": sampler.current}
                for name, sampler in (("ultimate", self.ultimate), ("royal", self.royal))
                if sampler is not None}

    def restore(self, state):
        for name, sampler in (("ultimate", self.ultimate), ("royal", self.royal)):
            if sampler is None:
                continue
            saved = state[name]
            if any(type(i) is not int or not 0 <= i < len(sampler.shards)
                   for i in saved["schedule"]):
                raise ValueError("Invalid saved league sampler schedule")
            sampler.rng.bit_generator.state = saved["rng"]
            sampler.schedule = list(saved["schedule"])
            # Reload the next scheduled shard on demand; this does not draw random numbers.
            sampler.current = None
            sampler.data = None

    def batch(self, size, with_next):
        counts = batch_counts(size, self.royal_fraction)
        parts = []
        for sampler, count, tier in ((self.ultimate, counts[0], 3), (self.royal, counts[1], 2)):
            if not count:
                continue
            arrays = sampler.batch(count, with_next)
            if (not (arrays["quality_tier"] == tier).all()
                    or not (arrays["perspective_outcome"] == 1).all()
                    or np.count_nonzero(arrays["action"] == 0) != count // 2):
                raise ValueError("League batch violated winner, tier, or WAIT/action balance")
            parts.append(arrays)
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def combine_validation(ultimate, royal, royal_fraction):
    losses = [ultimate["balanced_cross_entropy"], royal["balanced_cross_entropy"]]
    if not all(math.isfinite(loss) for loss in losses):
        raise ValueError("Nonfinite league validation loss")
    return {**ultimate, "royal_champion": royal,
            "league_balanced_cross_entropy": (1 - royal_fraction) * losses[0] + royal_fraction * losses[1],
            "league_validation_weights": {"ultimate": 1 - royal_fraction, "royal": royal_fraction}}
