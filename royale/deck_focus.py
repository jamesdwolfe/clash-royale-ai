"""Faithfully labeled starter-deck transfer learning, with inherited battle splits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import zipfile

import numpy as np

from royale import store
from royale.multideck_data import (SOURCE_ORDER, dataset_dir, load_manifest, load_shard, root)
from royale.replay_adapters import base_card
from royale.sources import check_cancel

STARTER_DECK = ("archers", "arrows", "fireball", "giant", "knight", "mini-pekka", "minions", "musketeer")
STARTER_LEVELS = {"archers": 1, "arrows": 1, "fireball": 3, "giant": 3, "knight": 2,
                  "mini-pekka": 3, "minions": 1, "musketeer": 3}
COHORTS = {0: "related_giant", 1: "same_base_cards_variant", 2: "reported_exact"}
WEIGHTS = np.array([1, 1, 1, 1, 1, 2, 4, 8, 8], dtype=np.uint8)
PROCESSOR = "starter-giant-transfer-v1"


def perspective_groups(data, vocabulary, target=STARTER_DECK, min_shared=4):
    target = set(target)
    if len(target) != 8 or any(c not in vocabulary for c in target) or "giant" not in target:
        raise ValueError("Choose eight known distinct cards including Giant")
    names = {i: name for name, i in vocabulary.items()}
    members = np.array([base_card(names[i]) in target for i in range(len(vocabulary))])
    plain = np.array([names[i] in target for i in range(len(vocabulary))])
    giant = np.array([base_card(names[i]) == "giant" for i in range(len(vocabulary))])
    overlap = members[data["decks"]].sum(-1)
    exact = plain[data["decks"]].sum(-1) == 8
    selected = (overlap >= min_shared) & giant[data["decks"]].any(-1)
    cohort = np.where(exact, 2, np.where(overlap == 8, 1, 0)).astype(np.uint8)
    abilities = np.zeros(exact.shape, dtype=bool)
    rows = data["rows"]
    has_ability = rows[rows[:, 4] == 1]
    abilities[has_ability[:, 0], has_ability[:, 1]] = True
    contradicted = exact & abilities
    selected &= ~contradicted
    return selected, overlap, cohort, contradicted


def project_shard(data, selected, overlap=None, cohorts=None):
    """Keep complete selected perspectives and both sides' visible events, without relabeling."""
    rows = data["rows"]
    row_ids = np.flatnonzero(selected[rows[:, 0], rows[:, 1]])
    if not len(row_ids):
        raise ValueError("No selected perspectives")
    battles = np.flatnonzero(selected.any(-1))
    battle_map = np.full(len(data["decks"]), -1, dtype=np.int32)
    battle_map[battles] = np.arange(len(battles))
    old_starts = data["event_start"]
    old_ends = np.r_[old_starts[1:], len(data["events"])]
    event_parts, starts, offset = [], [], 0
    shifts = np.zeros(len(data["decks"]), dtype=np.int32)
    for b in battles:
        starts.append(offset)
        part = data["events"][old_starts[b]:old_ends[b]]
        shifts[b] = offset - old_starts[b]
        event_parts.append(part)
        offset += len(part)
    row_map = np.full(len(rows), -1, dtype=np.int32)
    row_map[row_ids] = np.arange(len(row_ids))
    projected = rows[row_ids].copy()
    next_ids = row_map[projected[:, 5]]
    if (next_ids < 0).any():
        raise ValueError("Selection cut a trajectory; next transition is absent")
    projected[:, 3] += shifts[projected[:, 0]]
    projected[:, 0] = battle_map[projected[:, 0]]
    projected[:, 5] = next_ids
    result = {k: data[k][battles].copy() for k in
              ("decks", "levels", "outcomes", "outcome_known", "sources", "fingerprints")}
    result.update(
        events=np.concatenate(event_parts), event_start=np.asarray(starts, dtype=np.int32),
        rows=projected, dt=data["dt"][row_ids].copy(),
        selected_perspectives=selected[battles].copy(),
    )
    if overlap is not None:
        result["sampling_weight"] = WEIGHTS[overlap[rows[row_ids, 0], rows[row_ids, 1]]]
    if cohorts is not None:
        result["cohort"] = cohorts[rows[row_ids, 0], rows[row_ids, 1]]
    if "battle_quality" in data:
        result["battle_quality"] = data["battle_quality"][battles].copy()
    return result


def prepare_focus(parent_id, min_shared=4, progress=lambda **kw: None, cancel=None):
    if type(min_shared) is not int or not 1 <= min_shared <= 8:
        raise ValueError("Shared-card threshold must be 1..8")
    parent = load_manifest(parent_id)
    if parent.get("focus"):
        raise ValueError("Choose the original broad corpus, not another focused subset")
    parent_directory = dataset_dir(parent_id)
    parent_hash = store.sha256(parent_directory / "manifest.json")
    directory = root() / "datasets" / store.identifier("starter-focus")
    directory.mkdir(parents=True)
    counts, exclusions = Counter(), Counter()
    coverage, source_counts = defaultdict(Counter), defaultdict(Counter)
    cohort_totals = {}
    split_ids, parent_ids = {}, {}
    splits = {}
    deck_sets = set()
    card_counts = Counter()
    exact_records = []
    try:
        for split, info in parent["splits"].items():
            split_ids[split], parent_ids[split] = set(), set()
            descriptors = []
            cohort_counts = defaultdict(Counter)
            for number, descriptor in enumerate(info["shards"]):
                check_cancel(cancel)
                data = load_shard(parent_directory, descriptor)
                parent_ids[split].update(data["fingerprints"].tolist())
                selected, overlap, cohorts, bad = perspective_groups(data, parent["vocabulary"],
                                                                    min_shared=min_shared)
                counts["scanned_battles"] += len(data["decks"])
                counts["scanned_perspectives"] += len(data["decks"]) * 2
                exclusions["reported_exact_with_ability"] += int(bad.sum())
                coverage[split]["reported_exact_before_exclusion"] += int((cohorts == 2).sum())
                coverage[split]["same_base_cards_variant"] += int((cohorts == 1).sum())
                coverage[split]["reported_exact_with_ability"] += int(bad.sum())
                for n in range(9):
                    coverage[split][f"{n}_shared_perspectives"] += int((overlap == n).sum())
                if not selected.any():
                    continue
                projected = project_shard(data, selected, overlap, cohorts)
                fingerprints = set(projected["fingerprints"].tolist())
                if split_ids[split] & fingerprints:
                    raise ValueError("Repeated battle fingerprint in parent split")
                split_ids[split].update(fingerprints)
                filename = f"{split}-{len(descriptors):04d}.npz"
                with zipfile.ZipFile(directory / filename, "w", compression=zipfile.ZIP_DEFLATED,
                                     compresslevel=1, allowZip64=True) as archive:
                    for key, value in projected.items():
                        with archive.open(key + ".npy", "w", force_zip64=True) as member:
                            np.save(member, value, allow_pickle=False)
                rows = projected["rows"]
                labels = rows[:, 4]
                entry = {
                    "file": filename, "sha256": store.sha256(directory / filename),
                    "rows": len(rows), "battles": len(projected["decks"]),
                    "perspectives": int(selected.sum()), "waits": int((labels == 0).sum()),
                    "plays": int((labels >= 2).sum()), "abilities": int((labels == 1).sum()),
                    "sampling_mass": int(projected["sampling_weight"].sum()),
                    "parent_file": descriptor["file"], "parent_sha256": descriptor["sha256"],
                }
                descriptors.append(entry)
                for key in ("rows", "waits", "plays", "abilities", "perspectives"):
                    counts[key] += entry[key]
                counts["accepted_battles"] += entry["battles"]
                for source_id, source in enumerate(SOURCE_ORDER):
                    source_counts[source][split] += int((projected["sources"] == source_id).sum())
                for group_id, group in COHORTS.items():
                    chosen = selected & (cohorts == group_id)
                    cohort_counts[group]["perspectives"] += int(chosen.sum())
                    cohort_counts[group]["battles"] += int(chosen.any(-1).sum())
                    mask = projected["cohort"] == group_id
                    cohort_counts[group]["decisions"] += int(mask.sum())
                    cohort_counts[group]["plays"] += int((mask & (labels >= 2)).sum())
                names = {i: c for c, i in parent["vocabulary"].items()}
                for b, side in np.argwhere(selected):
                    deck = tuple(names[int(i)] for i in data["decks"][b, side])
                    deck_sets.add(deck)
                    card_counts.update(deck)
                    if cohorts[b, side] == 2:
                        exact_records.append({
                            "split": split, "source": SOURCE_ORDER[int(data["sources"][b])],
                            "fingerprint": data["fingerprints"][b].tobytes().hex(),
                            "levels": data["levels"][b, side].tolist(),
                            "forms_verified": int(data["sources"][b]) != SOURCE_ORDER.index("cochon"),
                            "outcome": int(data["outcomes"][b]) * (1 - 2 * int(side))
                            if data["outcome_known"][b] else None,
                        })
                progress(stage="focus_prepare", split=split, shard=number + 1,
                         total_shards=len(info["shards"]), accepted_battles=counts["accepted_battles"])
            splits[split] = {
                "shards": descriptors, "battles": len(split_ids[split]),
                "perspectives": sum(f["perspectives"] for f in descriptors),
                "rows": sum(f["rows"] for f in descriptors),
                "hash": hashlib.sha256(b"".join(sorted(split_ids[split]))).hexdigest(),
            }
            cohort_totals[split] = {k: dict(v) for k, v in cohort_counts.items()}
        if not all(s["rows"] for s in splits.values()):
            raise ValueError("Focused corpus needs nonempty inherited train/validation/test splits")
        if any(not split_ids[s] <= parent_ids[s] for s in splits):
            raise ValueError("Focused split includes battles absent from its parent split")
        if (split_ids["train"] & (parent_ids["validation"] | parent_ids["test"])
                or split_ids["validation"] & parent_ids["test"]):
            raise ValueError("Inherited split leakage")
        result = copy.deepcopy(parent)
        result.update(
            id=directory.name, created_at=store.utc(), counts=dict(counts), splits=splits,
            unique_decks=len(deck_sets), card_coverage=dict(card_counts),
            source_counts={s: dict(c) for s, c in source_counts.items()}, rejections={},
            parent_dataset={"id": parent_id, "sha256": parent_hash, "splits_verified": True},
            focus={
                "processor": PROCESSOR, "target_deck": list(STARTER_DECK),
                "pictured_levels": STARTER_LEVELS, "min_shared_cards": min_shared,
                "required_base_card": "giant", "cohorts": COHORTS,
                "coverage_before_selection": {s: dict(c) for s, c in coverage.items()},
                "cohort_counts": cohort_totals, "exact_records": exact_records,
                "exclusions": dict(exclusions),
                "row_weight_by_overlap": {str(i): int(WEIGHTS[i]) for i in range(min_shared, 9)},
                "weight_note": "Original decks, levels, event history, actions and outcomes remain unchanged.",
            },
        )
        result["quality"].update(
            deck_focus="Giant transfer cohort; related decks are not labeled as the starter deck",
            exact_test="no exact-deck gameplay claim without exact-deck held-out battles",
            levels="recorded levels retained; screenshot levels do not replace source levels",
        )
        store.atomic_json(directory / "manifest.json", result)
        store.atomic_json(directory / "lineage-audit.json", {
            "status": "PASS", "parent": parent_id, "parent_manifest_sha256": parent_hash,
            "checks": ["all parent shard hashes", "whole-perspective projection",
                       "each split is a subset of the corresponding parent split", "no train/test leakage"],
            "counts": dict(counts),
        })
        return result
    except BaseException as exc:
        store.atomic_json(directory / "failure.json", {"error": str(exc), "counts": dict(counts)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--parent", required=True)
    prepare.add_argument("--min-shared", type=int, default=4)
    train = commands.add_parser("train")
    train.add_argument("--dataset", required=True)
    train.add_argument("--initialize", required=True)
    train.add_argument("--steps", type=int, default=4000)
    train.add_argument("--rl-steps", type=int, default=2000)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    progress = lambda **d: print(json.dumps(d), flush=True)
    if args.command == "prepare":
        result = prepare_focus(args.parent, args.min_shared, progress)
        progress(dataset_id=result["id"], counts=result["counts"], cohorts=result["focus"]["cohort_counts"])
        return
    from royale.multideck_learning import Config, evaluate, evaluation_data, load_checkpoint, score, train
    manifest = load_manifest(args.dataset)
    if not manifest.get("focus"):
        parser.error("Choose a prepared focused dataset")
    baseline, parent = load_checkpoint(args.initialize, "cuda:0")
    validation, plan = evaluation_data(dataset_dir(args.dataset), manifest["splits"]["validation"]["shards"],
                                       1000000, 8128)
    baseline_metrics = score(baseline, validation, "cuda:0")
    progress(stage="baseline_validation", metrics=baseline_metrics)
    del baseline
    settings = dict(dataset_id=args.dataset, batch_size=args.batch_size, seed=args.seed,
                    hidden=parent["config"]["hidden"], learning_rate=.00005,
                    evaluation_rows=1000000, evaluate_every=500)
    bc = train(Config(**settings, steps=args.steps, initialize=args.initialize,
                      allow_parent_initialize=True), progress)
    rl = train(Config(**settings, algorithm="bc_cql", steps=args.rl_steps,
                      initialize=bc["id"] + "/best.pt"), progress)
    candidates = [(baseline_metrics["balanced_cross_entropy"], args.initialize)]
    for run in (bc, rl):
        candidates.append((min(p["validation"]["balanced_cross_entropy"] for p in run["history"]),
                           run["id"] + "/best.pt"))
    selected = min(candidates)[1]
    report = {
        "created_at": store.utc(), "dataset_id": args.dataset, "target_deck": list(STARTER_DECK),
        "counts": manifest["counts"], "focus": manifest["focus"], "validation_plan": plan,
        "baseline_checkpoint": args.initialize, "baseline_validation": baseline_metrics,
        "validation_selected_checkpoint": selected, "live_promoted": False, "runs": [],
        "note": "Related-Giant transfer evaluation is not exact starter-deck or live-game validation.",
    }
    test, test_plan = evaluation_data(dataset_dir(args.dataset), manifest["splits"]["test"]["shards"],
                                      1000000, 9137)
    baseline, _ = load_checkpoint(args.initialize, "cuda:0")
    report["baseline_test"] = {"sample": test_plan, "metrics": score(baseline, test, "cuda:0")}
    del baseline
    for run in (bc, rl):
        evaluated = evaluate(run["id"] + "/best.pt", limit=1000000)
        report["runs"].append({"id": run["id"], "config": run["config"], "evaluation": evaluated,
                              "sampled_decisions": run["sampled_decisions"],
                              "training_shards_visited": run["training_shards_visited"],
                              "training_shards": run["training_shards"]})
        progress(stage="focus_evaluated", run_id=run["id"], metrics=evaluated["metrics"])
    output = root() / "reports" / (store.identifier("starter-comparison") + ".json")
    store.atomic_json(output, report)
    progress(stage="complete", report=str(output), selected=selected)


if __name__ == "__main__":
    main()
