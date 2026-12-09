import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from royale import league_experiments, multideck_learning as learning, store
from royale.league_mixture import LeagueSampler, batch_counts, combine_validation, verify_pair
from royale.multideck_data import dataset_dir, load_shard
from royale.ultimate_winners import prepare_winners, winner_perspectives
from test_ultimate_winners import winner_parent


@pytest.fixture
def league_pair(winner_parent):
    return (prepare_winners(winner_parent["id"]),
            prepare_winners(winner_parent["id"], quality_tier=2))


def test_royal_preparation_and_verified_sibling_splits(league_pair):
    ultimate, royal = league_pair
    assert royal["selection"]["processor"] == "royal-champion-winners-v1"
    assert royal["selection"]["quality_tier"] == 2
    assert royal["counts"]["accepted_battles"] == 20
    audit = verify_pair(ultimate, royal)
    assert audit["status"] == "PASS"
    for split in ("train", "validation", "test"):
        for descriptor in royal["splits"][split]["shards"]:
            data = load_shard(dataset_dir(royal["id"]), descriptor)
            selected = winner_perspectives(data, 2)
            assert selected[data["rows"][:, 0], data["rows"][:, 1]].all()
            assert set(data["events"][:, 1]) == {0, 1}
    wrong = copy.deepcopy(royal)
    wrong["selection"]["quality_tier"] = 3
    with pytest.raises(ValueError, match="audited"):
        verify_pair(ultimate, wrong)
    wrong = copy.deepcopy(royal)
    wrong["parent_dataset"]["sha256"] = "changed"
    with pytest.raises(ValueError, match="lineage"):
        verify_pair(ultimate, wrong)
    wrong = copy.deepcopy(royal)
    wrong["splits"]["validation"] = wrong["splits"]["train"]
    with pytest.raises(ValueError, match="split mismatch"):
        verify_pair(ultimate, wrong)


def test_exact_mixture_and_deterministic_wait_play_balance(league_pair):
    a = LeagueSampler(*league_pair, 70, .3)
    b = LeagueSampler(*league_pair, 70, .3)
    assert batch_counts(500, .3) == (350, 150)
    for _ in range(5):
        arrays, repeated = a.batch(500, True), b.batch(500, True)
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], repeated[key])
        for tier, count in ((3, 350), (2, 150)):
            selected = arrays["quality_tier"] == tier
            assert selected.sum() == count
            assert (arrays["action"][selected] == 0).sum() == count // 2
        assert (arrays["perspective_outcome"] == 1).all()
    assert a.visited and set(a.state()) == {"ultimate", "royal"}
    baseline = LeagueSampler(*league_pair, 70, 0.)
    assert (baseline.batch(500, False)["quality_tier"] == 3).all()
    assert set(baseline.state()) == {"ultimate"}


@pytest.mark.parametrize("size,fraction", [
    (512, .3), (500, float("nan")), (500, float("inf")), (500, -1),
    (500, 1), (10, .3), (500, .001), (501, 0.),
])
def test_inexact_or_unbalanced_batches_fail(size, fraction):
    with pytest.raises(ValueError):
        batch_counts(size, fraction)


def test_league_configuration_rejects_incompatible_objectives():
    config = learning.Config("uc", device="cpu", batch_size=500,
                             royal_dataset_id="rc", royal_fraction=.3)
    config.validate()
    for changes in ({"algorithm": "bc_cql"}, {"quality_weighting": True},
                    {"royal_dataset_id": None}, {"royal_fraction": float("nan")},
                    {"validation_royal_fraction": 0.}, {"batch_size": 512}):
        with pytest.raises(ValueError):
            replace(config, **changes).validate()


def test_validation_weights_are_separate_from_sampling():
    scores = combine_validation({"balanced_cross_entropy": 3.}, {"balanced_cross_entropy": 4.}, .3)
    assert scores["balanced_cross_entropy"] == 3.
    assert scores["league_balanced_cross_entropy"] == pytest.approx(3.3)
    with pytest.raises(ValueError, match="Nonfinite"):
        combine_validation({"balanced_cross_entropy": 3.}, {"balanced_cross_entropy": float("nan")}, .3)


def test_training_records_mixture_and_uses_shared_holdouts(league_pair):
    ultimate, royal = league_pair
    settings = dict(dataset_id=ultimate["id"], device="cpu", hidden=64, batch_size=20,
                    evaluation_rows=40, steps=2, evaluate_every=1)
    original = learning.train(learning.Config(**settings))
    reference = original["id"] + "/best.pt"
    digest = store.sha256(learning.checkpoint_path(reference))
    runs = [learning.train(learning.Config(
        **settings, initialize=reference, royal_dataset_id=royal["id"], royal_fraction=f))
        for f in (0., .3)]
    assert runs[0]["validation_plan"] == runs[1]["validation_plan"]
    assert runs[0]["league_mixture"]["royal_validation_plan"] == runs[1]["league_mixture"]["royal_validation_plan"]
    assert runs[0]["initial_validation"] == runs[1]["initial_validation"]
    mixed = runs[1]
    assert mixed["selection_metric"] == "league_balanced_cross_entropy"
    assert mixed["league_mixture"]["training_counts_per_batch"] == {"ultimate": 14, "royal": 6}
    model, checkpoint = learning.load_checkpoint(mixed["id"] + "/best.pt")
    assert checkpoint["dataset_selection"]["processor"] == "league-winner-mixture-v1"
    assert checkpoint["step"] == mixed["best_step"]
    assert set(checkpoint["league_sampler_state"]) == {"ultimate", "royal"}
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert store.sha256(learning.checkpoint_path(reference)) == digest


def test_ultimate_regression_guard_retains_parent(league_pair, monkeypatch):
    ultimate, royal = league_pair
    config = learning.Config(ultimate["id"], device="cpu", hidden=64, batch_size=20,
                             evaluation_rows=40, steps=1, evaluate_every=1)
    original = learning.train(config)
    losses = iter([3., 3., 3.03, 2.])
    monkeypatch.setattr(learning, "score", lambda *a, **kw: {"balanced_cross_entropy": next(losses)})
    run = learning.train(replace(
        config, initialize=original["id"] + "/best.pt", royal_dataset_id=royal["id"],
        royal_fraction=.3, max_broad_regression=.005))
    assert run["best_step"] == 0
    assert run["history"][-1]["validation"]["league_balanced_cross_entropy"] < run["best_validation_loss"]
    _, base = learning.load_checkpoint(original["id"] + "/best.pt")
    _, best = learning.load_checkpoint(run["id"] + "/best.pt")
    for key in base["model"]:
        torch.testing.assert_close(base["model"][key], best["model"][key], rtol=0, atol=0)


def test_campaign_freezes_selection_before_test_and_never_promotes(league_pair, monkeypatch, tmp_path):
    ultimate, royal = league_pair
    base = learning.train(learning.Config(
        ultimate["id"], device="cpu", hidden=64, batch_size=20, steps=1,
        evaluation_rows=40, evaluate_every=1))
    settings = {"default_model": base["id"] + "/best.pt"}
    store.atomic_json(store.WORKSPACE / "policy-settings.json", settings)
    output = tmp_path / "comparison.json"
    original = league_experiments.evaluation_data

    def guarded(*args, **kwargs):
        report = store.read_json(output)
        assert report["selection_frozen_at"]
        assert len(report["runs"]) == 4
        return original(*args, **kwargs)

    monkeypatch.setattr(league_experiments, "evaluation_data", guarded)
    options = dict(royal_dataset_id=royal["id"], steps=1, batch_size=20, seeds=(61, 62),
                   device="cpu", evaluation_rows=40, test_rows=40, progress=lambda point: None)
    report = league_experiments.run_experiments(
        ultimate["parent_dataset"]["id"], ultimate["id"], base["id"] + "/best.pt", output, **options)
    assert report["status"] == "completed"
    assert not report["live_promoted"] and report["live_settings_unchanged"]
    assert report["parent_checkpoint_unchanged"]
    assert len(report["evaluations"]) == 5
    assert {r["sampled_decisions"] for r in report["runs"]} == {20}
    assert store.read_json(store.WORKSPACE / "policy-settings.json") == settings
    with pytest.raises(ValueError, match="Report already exists"):
        league_experiments.run_experiments(
            ultimate["parent_dataset"]["id"], ultimate["id"], base["id"] + "/best.pt", output, **options)


def test_recipe_recommendation_requires_repeatable_gain():
    runs = []
    for seed, mixed_loss in zip((1, 2, 3), (2.99, 2.98, 3.01)):
        for name, loss in (("mixed_70_30", mixed_loss), ("ultimate_only", 3.)):
            runs.append({"id": f"{name}-{seed}", "name": name, "best_validation_loss": loss,
                         "config": {"seed": seed, "initialize": "parent/best.pt"},
                         "initial_validation": {"league_balanced_cross_entropy": 3.1}})
    result = league_experiments.recommend(runs)
    assert result["recipe"] == "mixed_70_30"
    assert result["seeds_favoring_mixture"] == 2
    for run in runs:
        run["initial_validation"]["league_balanced_cross_entropy"] = run["best_validation_loss"]
    assert league_experiments.recommend(runs)["recipe"] == "unchanged_champion"
