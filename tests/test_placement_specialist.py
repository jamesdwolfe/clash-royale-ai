import copy
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from royale import placement_specialist as specialist, store
from royale.learning import save_checkpoint
from royale.live_policy import AllDeckPreview
from royale.multideck_data import ACTION_SCHEMA
from royale.placement_model import load_placement_predictor
from royale.transformer_policy import AGE_SECONDS, DELAY_BOUNDS, HISTORY, SCHEMA, EventTransformer
from royale.ultimate_winners import prepare_winners
from test_ultimate_winners import winner_parent
from test_live_general import general_profile
from test_transformer_training import inputs


def parent_checkpoint(vocabulary):
    config = dict(hidden=32, layers=1, heads=4, dropout=0., timing_head=False,
                  history_length=HISTORY, age_seconds=AGE_SECONDS)
    torch.manual_seed(3)
    model = EventTransformer(len(vocabulary), **{k: v for k, v in config.items() if k != "age_seconds"})
    target = store.WORKSPACE / "multideck" / "runs" / "fixture" / "best.pt"
    target.parent.mkdir(parents=True)
    save_checkpoint(target, {"schema": SCHEMA, "config": config, "vocabulary": vocabulary,
                             "step": 1, "action_schema": ACTION_SCHEMA,
                             "delay_bounds": list(DELAY_BOUNDS), "model": model.state_dict()})
    return "all/fixture/best.pt", target, model


def test_context_sharing_does_not_change_card_or_tile_logits():
    model = EventTransformer(20, hidden=32, layers=1, heads=4, dropout=0.).eval()
    x = inputs()
    with torch.no_grad():
        baseline, _ = model(x)
        shared, auxiliary = model(x, return_placement_context=True)
        assert torch.equal(baseline, shared)
        joint = torch.cat((auxiliary["placement_state"], auxiliary["placement_deck"][:, 3]), -1)
        torch.testing.assert_close(model.tile(joint).log_softmax(-1), auxiliary["placement_tile_logp"][:, 3])
        assert not auxiliary["placement_state"].requires_grad


def test_real_contract_prepare_train_integrity_and_no_parent_change(winner_parent):
    winner = prepare_winners(winner_parent["id"])
    reference, path, _ = parent_checkpoint(winner["vocabulary"])
    digest = store.sha256(path)
    cards = sorted(c for c in winner["vocabulary"] if not c.startswith("<"))
    dataset = specialist.prepare(winner["id"], reference, cards, train_rows=64, heldout_rows=64,
                                 device="cpu")
    meta, arrays = specialist.load_features(dataset["id"])
    assert meta["neural_board_features"] is False
    assert not set(arrays["train"]["battle"]) & set(arrays["test"]["battle"])
    run = specialist.train(specialist.Config(dataset["id"], steps=2, evaluate_every=1,
                                            batch_size=8, device="cpu"))
    assert run["status"] == "completed" and run["parent_unchanged"]
    assert store.sha256(path) == digest
    assert run["live_win_rate"] is None
    predictor = load_placement_predictor(run["checkpoint"])
    assert predictor.uses_replay_context and not predictor.neural_board_features
    assert predictor.parent_hash == digest
    (store.WORKSPACE / "placement-event-datasets" / dataset["id"] / "train.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        specialist.load_features(dataset["id"])


def test_calibration_requires_validation_gain_and_card_coverage():
    rng = np.random.default_rng(4)
    targets = rng.integers(0, 576, 120)
    data = {"target": targets, "card": np.repeat([0, 1], 60)}
    parent = np.full((120, 576), -np.log(576))
    other = parent.copy()
    other[:60, targets[:60]] = -100
    other[60 + np.arange(60), targets[60:]] = 0
    weights = specialist.calibrate(parent, other, data, ["cannon", "knight"])
    assert weights["cannon"] == 0 and weights["knight"] > 0
    assert specialist.calibrate(parent, other, data, ["cannon", "knight"], min_rows=100) == {
        "cannon": 0., "knight": 0.}
    np.testing.assert_allclose(specialist.blend_scores(parent, other, np.zeros(120)), parent, atol=1e-6)


def test_specialist_rejects_mismatched_parent_and_stale_observation():
    vocabulary = {"<pad>": 0, "<ability>": 1, "<unknown>": 2,
                  **{c: i + 3 for i, c in enumerate(general_profile().deck)}}
    reference, parent_path, model = parent_checkpoint(vocabulary)
    profile = general_profile()
    path = store.WORKSPACE / "placement-runs" / "specialist" / "best.pt"
    path.parent.mkdir(parents=True)
    checkpoint = {"schema": specialist.SCHEMA, "hidden": 32, "cards": profile.deck,
                  "model": copy.deepcopy(model.tile.state_dict()), "dataset_sha256": "test",
                  "replay_reference": reference, "replay_sha256": store.sha256(parent_path),
                  "blend_weights": {c: .5 for c in profile.deck}, "supported_cards": profile.deck}
    save_checkpoint(path, checkpoint)
    run = {"schema": specialist.SCHEMA, "status": "completed", "dataset_sha256": "test",
           "replay_sha256": store.sha256(parent_path), "checkpoint_sha256": store.sha256(path)}
    store.atomic_json(path.parent / "run.json", run)
    predictor = load_placement_predictor("specialist/best.pt")
    obs = {"valid": True, "battle": True, "confidence": 1., "board_ready": True,
           "hand": profile.cards, "elixir": 10, "entities": [],
           "observation_age_seconds": .1, "input_delay_seconds": .12,
           "clock": {"valid": True, "elapsed": 20, "remaining": 160}}
    profile.policy_strategy, profile.positioning_strategy = "board_assisted", "threat_aware"
    profile.placement_mode, profile.placement_checkpoint = "shadow", "specialist/best.pt"
    preview = AllDeckPreview(reference.removeprefix("all/"))
    decision = preview.predict(obs, profile)
    assert decision["placement_trace"]["ranker"]["supervision"] == "ultimate_replay_placements"
    assert not decision["board_input"]["neural_board_features"]
    assert not decision["placement_trace"]["ranker"]["applied"]
    context = preview._placement_context
    predictor.scores(obs, profile, "giant", None, replay_context=context)
    with pytest.raises(ValueError, match="different observation"):
        predictor.scores(dict(obs), profile, "giant", None, replay_context=context)
    with pytest.raises(ValueError, match="frozen parent"):
        predictor.scores(obs, profile, "giant", None,
                         replay_context={**context, "parent_sha256": "wrong"})
    json.dumps(decision, allow_nan=False)


def test_sampler_rejects_non_ultimate_source(winner_parent):
    with pytest.raises(ValueError, match="Ultimate"):
        specialist.prepare(winner_parent["id"], "missing", ["x"] * 8, device="cpu")


def test_placement_configuration_disarms_and_does_not_overwrite_profile():
    from test_autoplay import PERMISSION, ready
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.profile.policy_strategy, c.profile.positioning_strategy = "board_assisted", "threat_aware"
    c.model.placement_predictor = object()
    configured = c.configure_placement("shadow", "fixture/best.pt")
    assert configured.placement_mode == "shadow" and not c.armed and not c.running
    assert not (c.profile_dir / "profile.json").exists()
    c.model.placement_load_error = "missing fixture"
    with pytest.raises(ValueError, match="missing fixture"):
        c.configure_placement("hybrid")
    assert c.profile.placement_mode == "shadow" and not c.armed


def test_positioning_switch_during_capture_does_not_reuse_perception_frame_id(monkeypatch):
    from types import SimpleNamespace
    from test_autoplay import ready
    c = ready()
    c.running = False
    c.profile.policy_strategy, c.profile.positioning_strategy = "board_assisted", "threat_aware"
    c.model.placement_predictor = object()
    original = dict(c.observation)
    frame_ids = []

    def process(image, frame_id, captured):
        frame_ids.append(frame_id)
        if frame_id <= perception.frame_id:
            raise ValueError("Out-of-order perception frame")
        perception.frame_id = frame_id
        if len(frame_ids) == 1:
            # Match startup: replace the profile while this same perception worker is in flight.
            c.configure_placement("hybrid", "fixture/best.pt")
        else:
            c.shutdown.set()
        return {**original, "frame_id": frame_id}

    perception = SimpleNamespace(process=process, frame_id=c.frame.id, profile=c.profile)
    c.perception = perception
    c.adapter.capture = lambda: c.frame.image.copy()
    monkeypatch.setattr(c.shutdown, "wait", lambda timeout: c.shutdown.is_set())
    c.capture_loop()
    assert frame_ids == [2, 3]
    assert c.frame.id == c.observation["frame_id"] == 3
    assert c.last_error is None
    assert not c.armed and not c.adapter.commands


def test_bootstrap_configures_tandem_before_start_and_aborts_on_failure():
    from royale.terminal import OracleTerminal
    async def run(fail):
        app = OracleTerminal(poll=False, serial="0", model="all/parent/best.pt", profile="fixture",
                             auto_start=True, placement_mode="hybrid", placement_checkpoint="position/best.pt")
        commands = []
        async def execute(command, epoch):
            commands.append(command)
            return not (fail and command.startswith("positioning"))
        app.execute = execute
        await app.bootstrap()
        assert commands[:4] == ["connect 0", "model all/parent/best.pt", "profile fixture",
                                'positioning hybrid "position/best.pt"']
        assert ("start" in commands) is not fail
        app.service.close()
    asyncio.run(run(False))
    asyncio.run(run(True))


def test_monitor_passes_placement_flags_without_enabling_inputs(monkeypatch):
    from royale import cli
    launch = Mock()
    monkeypatch.setattr("royale.terminal.run_terminal", launch)
    cli.main(["monitor", "--dry-run", "--placement-mode", "shadow",
              "--placement-checkpoint", "fixture/best.pt"])
    assert launch.call_args.kwargs["placement_mode"] == "shadow"
    assert launch.call_args.kwargs["automatic"] is False
    assert "auto_play" not in launch.call_args.kwargs


@pytest.mark.skipif(os.name != "nt", reason="PowerShell launcher test")
def test_champion_exposes_explicit_tandem_mode_without_replacing_replay(tmp_path):
    root = Path(__file__).resolve().parents[1]
    shutil.copy(root / "start-champion.ps1", tmp_path / "start-champion.ps1")
    (tmp_path / "launch.ps1").write_text('ConvertTo-Json -InputObject @($args) -Compress\n', encoding="utf-8")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-File",
                             str(tmp_path / "start-champion.ps1"), "-DryRun", "-Positioning", "hybrid",
                             "-PlacementCheckpoint", "specialist/best.pt"],
                            capture_output=True, text=True, check=True)
    args = json.loads(result.stdout.strip().splitlines()[-1])
    assert args[args.index("--model") + 1].startswith("all/all-transformer-")
    assert args[args.index("--placement-mode") + 1] == "hybrid"
    assert args[args.index("--placement-checkpoint") + 1] == "specialist/best.pt"
    assert "--dry-run" in args and "--autoplay" not in args


@pytest.mark.skipif(os.name != "nt", reason="PowerShell launcher test")
@pytest.mark.parametrize("options,expected", [
    ([], "--autoplay"),
    (["-DryRun"], "--dry-run"),
    (["-Practice"], "--practice"),
    (["-Profile", "custom-profile", "-PlacementCheckpoint", "custom/best.pt"], "--autoplay"),
])
def test_positioning_shortcut_forwards_hybrid_and_optional_settings(tmp_path, options, expected):
    root = Path(__file__).resolve().parents[1]
    for filename in ("start-positioning.ps1", "start-champion.ps1"):
        shutil.copy(root / filename, tmp_path / filename)
    (tmp_path / "launch.ps1").write_text('ConvertTo-Json -InputObject @($args) -Compress\n', encoding="utf-8")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-File",
                             str(tmp_path / "start-positioning.ps1"), *options],
                            capture_output=True, text=True, check=True)
    args = json.loads(result.stdout.strip().splitlines()[-1])
    assert args[args.index("--placement-mode") + 1] == "hybrid"
    assert expected in args
    if "-DryRun" in options:
        assert "--autoplay" not in args
    if "-Profile" in options:
        assert args[args.index("--profile") + 1] == "custom-profile"
        assert args[args.index("--placement-checkpoint") + 1] == "custom/best.pt"
