import copy
import threading
import time

import numpy as np
import pytest
import torch

from royale import cli, store
from royale.competitive_learning import Config, train, update
from royale.competitive_policy import BoardLivePolicy, features, make_model
from royale.console_service import ConsoleService
from royale.demonstrations import import_demonstrations
from royale.latency import Latency
from royale.simulator import Sandbox
from test_autoplay import PERMISSION, ready
from test_competitive_data import demo_manifest


def test_actor_critic_updates_from_terminal_outcome():
    torch.manual_seed(4)
    model, env = make_model(64), Sandbox()
    before = copy.deepcopy(model.state_dict())
    episode = {"rows": [features(env.observe(), env.profile)], "actions": [0],
               "times": [0], "end": 10, "outcome": 1}
    config = Config(hidden=64, duration=10, overtime=0)
    loss = update(model, torch.optim.AdamW(model.parameters(), lr=.001), episode, config)
    assert np.isfinite(loss)
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_expert_bc_league_training_integrity_and_live_dry_run(tmp_path):
    path, _ = demo_manifest(tmp_path)
    dataset = import_demonstrations(path)
    run = train(Config(iterations=2, games_per_iteration=1, evaluation_games=2, hidden=64,
                       bc_steps=1, demonstrations=dataset["id"], duration=10, overtime=0))
    assert run["status"] == "completed" and run["live_compatible"] is False
    assert run["expert_test"]["episodes"] == 1 and len(run["history"]) == 2
    validation = {m["seed"] for m in run["validation"]["matches"]}
    test = {m["seed"] for m in run["test"]["matches"]}
    assert validation.isdisjoint(test)
    assert {m["side"] for m in run["test"]["matches"]} == {0, 1}
    assert run["test"]["live_win_rate"] is None
    reference = run["id"] + "/best.pt"
    policy, env = BoardLivePolicy(reference), Sandbox()
    decision = policy.predict(env.observe(), env.profile)
    hidden = policy.hidden.clone()
    assert env.legal_mask()[decision["action_id"]] and decision["execution_permitted"] is False
    assert policy.predict(env.observe(), env.profile) == decision
    assert torch.equal(hidden, policy.hidden)
    env.advance(1)
    policy.predict(env.observe(), env.profile)
    assert not torch.equal(hidden, policy.hidden)
    policy.predict({**env.observe(), "board_ready": False}, env.profile)
    assert policy.hidden is None
    controller = ready()
    controller.load_model("competitive/" + reference)
    assert controller.model_family == "competitive" and not controller.armed
    controller.start()
    controller.observation = env.observe()
    controller.observation["frame_id"] = controller.frame.id
    controller.frame.captured = time.monotonic()
    controller.step()
    assert not controller.adapter.commands
    with pytest.raises(ValueError, match="validation"):
        controller.arm(PERMISSION)
    service = ConsoleService(controller=controller)
    assert any(m["reference"] == "competitive/" + reference for m in service.models())
    with pytest.raises(ValueError, match="explicitly"):
        service._reference("latest")
    checkpoint = store.WORKSPACE / "competitive-runs" / run["id"] / "best.pt"
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        BoardLivePolicy(reference)


@pytest.mark.parametrize("options", [{"bc_steps": 1}, {"gamma": float("nan")},
                                   {"decision_interval": .3}, {"evaluation_games": 0},
                                   {"league_size": 0}, {"perception_dropout": 1}])
def test_training_rejects_invalid_configuration(options):
    with pytest.raises(ValueError):
        Config(**options).validate()


def test_capture_worker_does_not_wait_for_gesture_or_dispatch_twice():
    controller = ready()
    controller.arm(PERMISSION, experimental=True)
    controller.record_frames = False
    entered, release = threading.Event(), threading.Event()

    class Process:
        returncode = 0

        def communicate(self, timeout=None):
            entered.set()
            assert release.wait(2)
            return b"", b""

    def dispatch(start, end):
        controller.adapter.commands.append((start, end))
        return Process()

    controller.adapter.dispatch = dispatch
    controller.thread = threading.current_thread()
    try:
        decision = controller.step()
        assert entered.wait(1) and decision["state"] == "dispatched_unconfirmed"
        assert controller.gesture_process is not None
        controller.step()
        assert len(controller.adapter.commands) == 1
        controller.stop()
        assert not controller.armed
    finally:
        release.set()
        controller.gesture_thread.join(2)
    assert controller.gesture_process is None
    assert controller.status()["latency"]["capture_to_dispatch_ms"]["samples"] == 1


def test_late_gesture_failure_cannot_stop_new_generation():
    controller = ready()
    generation = controller.generation
    controller.stop()

    class Process:
        returncode = 1

        def communicate(self, timeout=None):
            return b"", b"failed"

    controller._finish_gesture(Process(), generation)
    assert controller.state != "fault"


def test_audit_failure_disarms_and_still_reaps_dispatched_gesture():
    controller = ready()
    controller.arm(PERMISSION, experimental=True)

    def failed_audit(*args, **kwargs):
        raise OSError("fixture audit failure")

    controller.record_observation = failed_audit
    with pytest.raises(OSError, match="audit"):
        controller.step()
    controller.gesture_thread.join(2)
    assert not controller.armed and controller.gesture_process is None
    assert len(controller.adapter.commands) == 1


def test_latency_buffer_is_bounded_and_retains_total_count():
    latency = Latency(capacity=3)
    for v in range(10):
        latency.add("capture", v)
    latency.add("capture", float("nan"))
    report = latency.report()["capture"]
    assert report["samples"] == 3 and report["total_samples"] == 10 and report["p50"] == 8


def test_training_cli_routes_without_connecting_or_arming(monkeypatch, capsys):
    import royale.competitive_learning as learning
    configs = []
    monkeypatch.setattr(learning, "train", lambda config, **kw: configs.append(config) or {"status": "fixture"})
    cli.main(["--json", "train-competitive", "--iterations", "1", "--device", "cpu", "--duration", "10", "--overtime", "0"])
    assert configs[0].iterations == 1 and configs[0].overtime == 0
    assert "fixture" in capsys.readouterr().out
