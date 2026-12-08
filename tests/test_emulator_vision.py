import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from royale.contracts import DECK, N_ACTIONS, encode_action
from royale.emulator import ADB, CONFIRMATION_TIMEOUT, Controller, Frame, local_serial
from royale.store import atomic_json
from royale.vision import Profile, perceive, save_templates


def profile():
    return Profile(name="Synthetic test only", serial="127.0.0.1:16384", width=300, height=600,
                   arena=[(20, 20), (280, 20), (280, 450), (20, 450)],
                   slots=[(5+i*73, 490, 65, 65) for i in range(4)],
                   anchor=(80, 70, 40, 40), elixir=(30, 570, 240, 10),
                   cards=list(DECK[:4]), geometry_reviewed=True)


class FakeProcess:
    returncode = 0

    def __init__(self, wait=None):
        self.wait = wait

    def communicate(self, timeout=None):
        if self.wait:
            self.wait.wait(timeout=timeout)
        return b"", b""


class FakeADB:
    serial = "127.0.0.1:16384"

    def __init__(self):
        self.commands = []
        self.wait = None

    def dispatch(self, start, end):
        self.commands.append((start, end))
        return FakeProcess(self.wait)


class FixedPolicy:
    decision_rule = "play-mass-v1"

    def __init__(self, before=None):
        self.before = before

    def __call__(self, observation):
        if self.before:
            self.before()
        logits = torch.full((1, N_ACTIONS), -100.)
        logits[0, encode_action(0, 6, 20)] = 100
        return logits, logits


def ready():
    c = Controller(FakeADB())
    c.profile = profile()
    c.model = FixedPolicy()
    c.frame = Frame(1, time.monotonic(), np.zeros((600, 300, 3), np.uint8))
    c.observation = {"valid": True, "battle": True, "hand": list(DECK[:4]),
                     "elixir": 10, "confidence": 1.}
    c.running, c.state = True, "dry_run"
    return c


@pytest.mark.parametrize("serial", ["192.168.1.4:5555", "remote:5555", "127.0.0.1:1",
                                    "127.0.0.1:65536", "USBDEVICE", "127.0.0.1:5555;echo x"])
def test_reject_nonlocal_or_invalid_serial(serial):
    assert not local_serial(serial)
    with pytest.raises(ValueError, match="local"):
        ADB().connect(serial)


def test_local_serials():
    assert local_serial("127.0.0.1:16384")
    assert local_serial("emulator-5554")


def test_dry_run_never_inputs_or_advances_history():
    c = ready()
    result = c.step()
    assert result["state"] == "dry_run"
    assert c.adapter.commands == []
    assert c.history.own == []


def test_stale_uncertain_and_unaffordable_state_fail_closed():
    c = ready()
    c.armed = True
    c.frame.captured -= 1
    c.step()
    assert not c.armed and not c.adapter.commands
    c = ready()
    c.observation["elixir"] = 0
    assert c.step()["action_id"] == 0
    assert not c.adapter.commands


def test_stop_during_inference_prevents_new_dispatch():
    c = ready()
    c.armed = True
    entered, release = threading.Event(), threading.Event()
    def wait():
        entered.set()
        release.wait(2)
    c.model = FixedPolicy(wait)
    thread = threading.Thread(target=c.step)
    thread.start()
    assert entered.wait(2)
    c.stop()
    release.set()
    thread.join(2)
    assert not thread.is_alive()
    assert not c.adapter.commands and not c.armed


def test_stop_does_not_block_on_inflight_adb():
    c = ready()
    c.armed = True
    c.adapter.wait = threading.Event()
    thread = threading.Thread(target=c.step)
    thread.start()
    # Wait on an observable dispatch event without depending on a particular scheduler.
    deadline = time.monotonic() + 2
    while not c.adapter.commands and time.monotonic() < deadline:
        threading.Event().wait(.002)
    assert len(c.adapter.commands) == 1
    started = time.monotonic()
    c.stop()
    assert time.monotonic() - started < .25
    c.adapter.wait.set()
    thread.join(2)
    c.step()
    assert len(c.adapter.commands) == 1


def test_confirmation_requires_visible_changes_not_adb_exit():
    c = ready()
    c.armed = True
    c.step()
    assert c.pending and not c.history.own
    c.frame = Frame(2, time.monotonic(), c.frame.image)
    c.confirm()
    assert not c.history.own
    c.observation.update(hand=[DECK[4], *DECK[1:4]], elixir=6)
    c.frame = Frame(3, time.monotonic(), c.frame.image)
    c.confirm()
    assert c.confirmed == 1 and len(c.history.own) == 1 and c.pending is None


def test_confirmation_timeout_never_retries():
    c = ready()
    c.armed = True
    c.step()
    c.pending["time"] -= CONFIRMATION_TIMEOUT + 1
    c.confirm()
    assert c.state == "fault" and not c.armed
    assert len(c.adapter.commands) == 1


def test_changed_frame_before_dispatch_rejected():
    c = ready()
    c.armed = True
    c.model = FixedPolicy(lambda: setattr(c, "frame", Frame(2, time.monotonic(), c.frame.image)))
    c.step()
    assert not c.adapter.commands and c.state == "fault"


def test_arm_requires_real_vision_validation(tmp_path):
    c = ready()
    c.profile_dir = tmp_path
    with pytest.raises(ValueError, match="vision validation"):
        c.arm("Authorized isolated test environment with express permission")


def test_calibration_projection_and_bounds():
    p = profile()
    x, y = p.target(0, 0)
    assert 20 < x < 40 and 20 < y < 40
    assert p.target(17, 31)[0] < 280
    raw = p.model_dump()
    raw["arena"][0] = (-5, 20)
    with pytest.raises(ValueError):
        Profile(**raw)


def test_template_perception_and_menu_rejection(tmp_path):
    frame = np.random.default_rng(1).integers(0, 255, (600, 300, 3), dtype=np.uint8)
    frame[570:580, 30:270] = [140, 20, 180]
    p = profile()
    save_templates(frame, p, tmp_path)
    state = perceive(frame, p, tmp_path)
    assert state["valid"] and state["hand"] == list(DECK[:4])
    assert state["elixir"] == 9
    assert not perceive(np.zeros_like(frame), p, tmp_path)["valid"]
    assert not perceive(frame[:400], p, tmp_path)["valid"]


def test_ambiguous_card_templates_rejected(tmp_path):
    frame = np.random.default_rng(1).integers(0, 255, (600, 300, 3), dtype=np.uint8)
    p = profile()
    for rect in p.slots:
        x, y, w, h = rect
        frame[y:y+h, x:x+w] = frame[490:555, 5:70].copy()
    save_templates(frame, p, tmp_path)
    assert not perceive(frame, p, tmp_path)["valid"]


def test_synthetic_frame_benchmark_cannot_arm(tmp_path):
    from royale.benchmark import validate_vision
    atomic_json(tmp_path / "profile.json", profile().model_dump())
    labels = tmp_path / "labels.json"
    atomic_json(labels, {"provenance": "synthetic", "frames": []})
    with pytest.raises(ValueError, match="real recordings"):
        validate_vision(tmp_path, labels)
