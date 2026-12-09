from dataclasses import replace
import json
import threading

import numpy as np
import pytest
import torch

from royale import placement_long_data as data, placement_long_training as training, store
from royale.learning import save_checkpoint
from royale.placement_model import load_placement_predictor
from royale.placement_specialist import SCHEMA as PREVIOUS_SCHEMA
from royale.ultimate_winners import prepare_winners
from test_placement_specialist import parent_checkpoint
from test_ultimate_winners import winner_parent


@pytest.fixture
def long_features(winner_parent):
    winner = prepare_winners(winner_parent["id"])
    reference, path, model = parent_checkpoint(winner["vocabulary"])
    cards = sorted(c for c in winner["vocabulary"] if not c.startswith("<"))
    previous = store.WORKSPACE / "placement-runs/previous/best.pt"
    previous.parent.mkdir(parents=True)
    save_checkpoint(previous, {
        "schema": PREVIOUS_SCHEMA, "hidden": 32, "cards": cards, "model": model.tile.state_dict(),
        "replay_reference": reference, "replay_sha256": store.sha256(path),
        "blend_weights": {c: .5 for c in cards}, "supported_cards": cards, "dataset_sha256": "fixture"})
    store.atomic_json(previous.parent / "run.json", {
        "schema": PREVIOUS_SCHEMA, "status": "completed", "checkpoint_sha256": store.sha256(previous)})
    prepared = data.prepare(winner["id"], reference, cards, train_rows=256, heldout_rows=128, device="cpu")
    return prepared, previous


def small_config(dataset, **options):
    return training.Config(**({"dataset": dataset, "initialize": "previous/best.pt", "steps": 4,
                               "batch_size": 8, "width": 64, "warmup_steps": 1, "evaluate_every": 1,
                               "save_every": 1, "heartbeat_every": 1, "device": "cpu"} | options))


def test_forms_are_training_only_and_do_not_merge_unrelated_cards():
    vocabulary = {"knight": 3, "knight-ev1": 4, "knight-hero": 5, "cannon": 6, "cannon-cart": 7}
    assert data.token_groups(vocabulary, ["knight", "cannon"], True) == {3: 0, 4: 0, 5: 0, 6: 1}
    assert data.token_groups(vocabulary, ["knight", "cannon"], False) == {3: 0, 6: 1}


def test_memory_mapped_features_mirror_only_training_and_keep_battle_splits(long_features):
    metadata, _ = long_features
    loaded, arrays = data.load(metadata["id"])
    assert isinstance(arrays["train"]["joint"], np.memmap)
    assert loaded["splits"]["train"]["rows"] == loaded["splits"]["train"]["original_plays"] * 2
    assert arrays["train"]["mirrored"].any()
    assert not arrays["validation"]["mirrored"].any() and not arrays["test"]["mirrored"].any()
    original = arrays["train"]["target"][~arrays["train"]["mirrored"]]
    mirrored = arrays["train"]["target"][arrays["train"]["mirrored"]]
    np.testing.assert_array_equal(original // 18, mirrored // 18)
    np.testing.assert_array_equal(original % 18 + mirrored % 18, 17)
    assert not set(arrays["train"]["battle"]) & set(arrays["test"]["battle"])
    assert not np.array_equal(arrays["train"]["joint"][~arrays["train"]["mirrored"]],
                              arrays["train"]["joint"][arrays["train"]["mirrored"]])
    assert not loaded["neural_board_features"]


def test_zero_correction_matches_incumbent_and_never_trains_teacher():
    model = training.ResidualPlacement(32, width=64, dropout=.2)
    x, card = torch.randn(4, 64), torch.tensor([0, 1, 2, 3])
    teacher = model.teacher(x, card)
    logp = model(x, card)
    torch.testing.assert_close(logp, teacher, atol=1e-6, rtol=1e-6)
    targets = torch.tensor([0, 17, 558, 575])
    loss = training.loss_for(logp, targets, teacher, .05, .2)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.spatial.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parent_head.parameters())
    assert all(p.grad is None for p in model.previous_head.parameters())


def test_fixed_budget_does_not_stop_for_bad_validation_and_preserves_models(long_features, monkeypatch):
    metadata, previous = long_features
    before = store.sha256(previous)
    calls = []
    def always_worse(model, arrays, cards, device):
        calls.append(1)
        return {"macro_card_cross_entropy": 1000.}
    monkeypatch.setattr(training, "evaluate", always_worse)
    result = training.train(small_config(metadata["id"]))
    assert result["step"] == 4 and len(calls) == 4 and result["best_step"] == 0
    assert result["stop_reason"] == "fixed_update_budget"
    assert store.sha256(previous) == before and result["incumbent_unchanged"]
    assert not result["live_promoted"] and result["live_win_rate"] is None
    assert not (store.WORKSPACE / "policy-settings.json").exists()
    predictor = load_placement_predictor(result["checkpoint"])
    assert predictor.uses_replay_context and not predictor.neural_board_features


def test_optimizer_resume_matches_uninterrupted_run_and_test_is_delayed(long_features, monkeypatch):
    metadata, _ = long_features
    config = small_config(metadata["id"])
    cancel = threading.Event()
    loads = []
    original_load = training.load_data
    def track_load(reference, splits):
        loads.append(splits)
        return original_load(reference, splits)
    monkeypatch.setattr(training, "load_data", track_load)
    def progress(**point):
        if point.get("stage") == "training" and point["step"] == 2:
            cancel.set()
    interrupted = training.train(config, progress, cancel)
    assert interrupted["status"] == "interrupted" and interrupted["step"] == 2
    assert ("test",) not in loads
    reference = interrupted["id"] + "/latest.pt"
    resumed = training.train(replace(config, resume=reference))
    assert resumed["status"] == "completed" and resumed["step"] == 4 and resumed["optimizer_resumed"]
    uninterrupted = training.train(config)
    a = torch.load(store.WORKSPACE / "placement-runs" / resumed["id"] / "latest.pt",
                   map_location="cpu", weights_only=True)
    b = torch.load(store.WORKSPACE / "placement-runs" / uninterrupted["id"] / "latest.pt",
                   map_location="cpu", weights_only=True)
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(a["ema"][name], b["ema"][name], atol=1e-7, rtol=1e-6)


def test_long_budget_and_cosine_schedule_are_explicit():
    config = training.Config("data", "previous/best.pt", device="cpu")
    config.validate()
    assert config.steps == 200000
    assert training.rate(config, 1) < training.rate(config, config.warmup_steps)
    assert training.rate(config, config.steps) == pytest.approx(config.learning_rate * .05)
    for values in ({"steps": 1000001}, {"dropout": float("nan")}, {"smoothing": .8}, {"batch_size": True}):
        with pytest.raises(ValueError):
            replace(config, **values).validate()


def test_command_line_refuses_short_campaign(tmp_path):
    with pytest.raises(SystemExit):
        training.main(["--steps", "199999", "--output", str(tmp_path / "report.json")])


def test_resume_rejects_changed_training_recipe():
    config = small_config("fixture")
    from dataclasses import asdict
    checkpoint = {"schema": training.SCHEMA, "dataset_sha256": "dataset", "teacher_sha256": "teacher",
                  "step": 1, "config": asdict(config)}
    training.validate_resume(config, checkpoint, "dataset", "teacher")
    with pytest.raises(ValueError, match="dropout"):
        training.validate_resume(replace(config, dropout=.3), checkpoint, "dataset", "teacher")
    with pytest.raises(ValueError, match="lineage"):
        training.validate_resume(config, checkpoint, "changed", "teacher")
