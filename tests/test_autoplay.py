import asyncio
import copy
import struct
import subprocess
import threading
import time
from unittest.mock import Mock
from types import SimpleNamespace

import numpy as np
import pytest

from royale import cli, store
from royale.console_service import ConsoleService
from royale.board_state import ActionMemory
from royale.emulator import CONFIRMATION_TIMEOUT, FRESH_FRAME_GRACE, Controller, Frame, decode_raw_frame
from royale.native_preview import NativePreview
from royale.terminal import OracleTerminal
from royale.vision import Profile

PERMISSION = "Operator permits automation in this isolated MuMu test match."


class Process:
    returncode = 0

    def communicate(self, timeout=None):
        return b"", b""


class Adapter:
    serial = "127.0.0.1:16384"
    instance = {"index": 0, "serial": serial, "kind": "mumu"}

    def __init__(self):
        self.commands = []

    def dispatch(self, start, target):
        self.commands.append(("swipe", start, target))
        return Process()

    def dispatch_tap(self, target):
        self.commands.append(("tap", target))
        return Process()


class Model:
    def __init__(self):
        self.before = None
        self.calls = 0
        self.decision = {"action_id": 2 + 3 * 576 + 20 * 18 + 7,
                         "action": "giant [7, 20]", "card": "giant", "tile": [7, 20]}

    def validate_profile(self, profile):
        pass

    def predict(self, observation, profile):
        self.calls += 1
        if self.before:
            self.before()
        return copy.deepcopy(self.decision)


def ready():
    c = Controller(Adapter())
    deck = ["archers", "arrows", "fireball", "giant", "knight", "mini-pekka", "minions", "musketeer"]
    c.profile = Profile(
        name="Synthetic test", serial=c.adapter.serial, width=300, height=600,
        arena=[(20, 20), (280, 20), (280, 450), (20, 450)],
        slots=[(5 + i * 73, 490, 65, 65) for i in range(4)],
        anchor=(80, 70, 40, 40), elixir=(30, 570, 240, 10),
        cards=["knight", "fireball", "giant", "archers"], deck=deck,
        costs=dict(zip(deck, [3, 3, 4, 5, 3, 4, 3, 4])),
        spells=["arrows", "fireball"], geometry_reviewed=True)
    c.profile_dir = store.WORKSPACE / "profiles" / "starter"
    c.model, c.model_family = Model(), "all"
    c.frame = Frame(1, time.monotonic(), np.zeros((600, 300, 3), np.uint8))
    c.captures = 1
    c.observation = {"valid": True, "battle": True, "hand": list(c.profile.cards),
                     "elixir": 8., "confidence": 1., "frame_id": 1}
    c.start()
    return c


def next_frame(c, frame_id):
    c.frame = Frame(frame_id, time.monotonic(), c.frame.image)
    c.observation["frame_id"] = frame_id


def test_explicit_autoplay_routes_general_card_to_correct_slot_and_tile():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    decision = c.step()
    assert c.adapter.commands == [("swipe", c.profile.slot_center(2), c.profile.target(7, 20))]
    assert decision["state"] == "dispatched_unconfirmed"
    assert c.pending["card_key"] == "giant" and c.pending["cost"] == 5
    assert c.status()["input_mode"] == "experimental_autoplay"
    session = store.read_json(store.WORKSPACE / "sessions" / c.session_id / "session.json")
    assert session["authorization"] == PERMISSION
    assert not session["model_validated"] and not session["perception_validated"]
    assert not (c.profile_dir / "validation.json").exists()


def test_dry_run_still_never_dispatches():
    c = ready()
    assert c.step()["state"] == "dry_run"
    assert not c.adapter.commands and c.pending is None


def test_model_receives_measured_card_input_delay_without_mutating_observation():
    c = ready()
    for milliseconds in (310., 350., 330.):
        c.latency.add("card_input_ms", milliseconds)
    predict = Mock(wraps=c.model.predict)
    c.model.predict = predict
    c.step()
    observation = predict.call_args.args[0]
    assert observation["input_delay_seconds"] == pytest.approx(.33)
    assert observation["captured"] == c.frame.captured
    assert "input_delay_seconds" not in c.observation
    assert not c.adapter.commands


def test_successful_card_dispatch_records_total_input_latency():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.step()
    assert c.latency.report()["card_input_ms"]["samples"] == 1


@pytest.mark.parametrize("returncode,is_ability", [(1, False), (0, True)])
def test_failed_or_ability_gestures_do_not_train_card_input_latency(returncode, is_ability):
    c = ready()
    process = Process()
    process.returncode = returncode
    c._finish_gesture(process, c.generation, time.monotonic() - .3, is_ability)
    assert "card_input_ms" not in c.latency.report()


def test_requested_autoplay_arms_on_capture_worker_only_when_fresh():
    c = ready()
    c.frame.captured -= 1
    c.request_autoplay(PERMISSION)
    c._arm_when_ready()
    assert c.arm_request and not c.armed and not c.adapter.commands
    next_frame(c, 2)
    c._arm_when_ready()
    assert c.armed and c.arm_request is None and not c.adapter.commands


def test_stop_or_expiry_cancels_pending_autoplay():
    c = ready()
    c.request_autoplay(PERMISSION)
    c.stop()
    c._arm_when_ready()
    assert not c.armed and c.arm_request is None
    c.start()
    c.request_autoplay(PERMISSION)
    c.arm_request["deadline"] = time.monotonic() - 1
    c._arm_when_ready()
    assert not c.armed and c.arm_request is None and not c.adapter.commands


def test_wait_does_not_dispatch_or_advance_history():
    c = ready()
    c.model.decision = {"action_id": 0, "action": "WAIT", "card": None, "tile": None}
    c.arm(PERMISSION, experimental=True)
    assert c.step()["state"] == "wait"
    assert c.armed and not c.adapter.commands and not c.history.own


def test_learned_elixir_animation_pauses_inputs_without_losing_permission():
    c = ready()
    c.observation.update(hand_source="learned_embedding", hand_accepted=True,
                         battle_score=.999, elixir_verified=True, confidence=.85)
    c.arm(PERMISSION, experimental=True)
    c.observation.update(valid=False, elixir=None, elixir_verified=False)
    assert c.step()["action_id"] == 0
    assert c.armed and not c.adapter.commands
    c.last_trusted_capture -= 2
    c.step()
    assert not c.armed and not c.adapter.commands


def test_menu_never_uses_perception_grace():
    c = ready()
    c.observation.update(hand_source="learned_embedding", hand_accepted=True,
                         battle_score=.999, elixir_verified=True, confidence=.85)
    c.arm(PERMISSION, experimental=True)
    c.observation.update(battle=False)
    c.step()
    assert not c.armed and not c.adapter.commands


def test_observed_clock_transition_pauses_and_expires_without_dispatch():
    c = ready()
    c.profile.vision_backend = "learned"
    c.arm(PERMISSION, experimental=True)
    c.observation.update(battle=False, valid=False, battle_transition=True)
    assert c.step()["state"] == "blocked"
    assert c.armed and not c.adapter.commands
    c.last_trusted_capture -= 4
    c.step()
    assert not c.armed and not c.adapter.commands


def test_capture_transition_keeps_pending_evidence_without_counting_unknown_frames():
    c = ready()
    c.profile.vision_backend = "learned"
    c.arm(PERMISSION, experimental=True)
    c.step()
    def process(image, frame_id, captured):
        c.shutdown.set()
        return {**c.observation, "frame_id": frame_id, "valid": False,
                "battle": False, "battle_transition": True}
    c.perception = SimpleNamespace(process=process)
    c.adapter.capture = lambda: c.frame.image.copy()
    c.capture_loop()
    assert c.armed and c.pending and c.confirmed == 0 and len(c.adapter.commands) == 1
    c.stop()


def test_short_capture_jitter_never_dispatches_stale_actions():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.frame.captured = time.monotonic() - .6
    c.last_trusted_capture = time.monotonic() - .9
    assert c.step()["action_id"] == 0
    assert c.armed and not c.adapter.commands
    c.last_trusted_capture -= FRESH_FRAME_GRACE + 1
    c.step()
    assert not c.armed and not c.adapter.commands


def test_pending_animation_can_wait_for_fresh_confirmation_without_another_gesture():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.step()
    c.frame.captured = time.monotonic() - .6
    c.observation.update(valid=False, hand=[None, *c.observation["hand"][1:]])
    assert c._freshness_grace()
    c.confirm()
    c.step()
    assert c.pending and c.confirmed == 0 and len(c.adapter.commands) == 1
    c.observation.update(valid=True, hand=["knight", "fireball", "musketeer", "archers"], elixir=4.)
    next_frame(c, 2)
    c.confirm()
    next_frame(c, 3)
    c.confirm()
    assert c.armed and c.confirmed == 1 and len(c.adapter.commands) == 1


@pytest.mark.parametrize("change", [
    lambda c: c.observation.update(valid=False),
    lambda c: c.observation.update(battle=False),
    lambda c: c.observation.update(confidence=.9),
    lambda c: c.observation.update(elixir=float("nan")),
    lambda c: c.observation.update(hand=["knight"] * 4),
    lambda c: c.observation.update(frame_id=0),
    lambda c: setattr(c.frame, "captured", time.monotonic() - 1),
    lambda c: setattr(c.profile, "geometry_reviewed", False),
    lambda c: setattr(c.adapter, "serial", "127.0.0.1:16416"),
])
def test_autoplay_cannot_arm_on_invalid_runtime_state(change):
    c = ready()
    change(c)
    with pytest.raises(ValueError):
        c.arm(PERMISSION, experimental=True)
    assert not c.armed and not c.adapter.commands


def test_validated_arm_does_not_fabricate_release_approval():
    c = ready()
    with pytest.raises(ValueError, match="cannot dispatch"):
        c.arm(PERMISSION)
    assert not c.armed


def test_fresh_mask_rejects_unaffordable_or_absent_card():
    for update in ({"elixir": 3.}, {"hand": ["knight", "fireball", "musketeer", "archers"]}):
        c = ready()
        c.arm(PERMISSION, experimental=True)
        c.model.before = lambda c=c, update=update: c.observation.update(update)
        c.step()
        assert not c.adapter.commands and not c.armed


def test_stale_or_changed_frame_during_inference_cannot_dispatch():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.model.before = lambda: next_frame(c, 2)
    c.step()
    assert c.state == "fault" and not c.adapter.commands


def test_frame_aging_during_inference_pauses_without_dispatch_or_rearming():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    def age():
        c.frame.captured = time.monotonic() - .6
        c.last_trusted_capture = time.monotonic() - .8
    c.model.before = age
    decision = c.step()
    assert c.armed and not c.adapter.commands
    assert decision["state"] == "blocked" and "stale" in decision["reason"]


def test_freshness_is_rechecked_after_target_projection(monkeypatch):
    c = ready()
    c.arm(PERMISSION, experimental=True)
    original = Profile.target
    def delayed(profile, x, y):
        c.frame.captured = time.monotonic() - .6
        c.last_trusted_capture = time.monotonic() - .8
        return original(profile, x, y)
    monkeypatch.setattr(Profile, "target", delayed)
    decision = c.step()
    assert c.armed and not c.adapter.commands
    assert decision["state"] == "blocked" and "before input" in decision["reason"]


def test_stop_acknowledgement_blocks_inflight_inference():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    entered, release = threading.Event(), threading.Event()
    def block():
        entered.set()
        release.wait(2)
    c.model.before = block
    worker = threading.Thread(target=c.step)
    worker.start()
    assert entered.wait(2)
    c.stop()
    release.set()
    worker.join(2)
    assert not worker.is_alive() and not c.armed and not c.adapter.commands


def test_only_one_gesture_until_two_distinct_confirmation_frames():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.step()
    c.step()
    assert len(c.adapter.commands) == 1 and c.model.calls == 1
    next_frame(c, 2)
    c.observation.update(hand=["knight", "fireball", "musketeer", "archers"], elixir=4.)
    c.confirm()
    c.confirm()  # The same frame must not count twice.
    assert c.confirmed == 0 and c.pending is not None
    next_frame(c, 3)
    c.confirm()
    assert c.confirmed == 1 and c.pending is None
    assert not c.history.own  # General-deck actions are not inserted into Hog-only indexes.


def test_confirmed_resource_loss_survives_regeneration_during_hand_animation():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.step()
    next_frame(c, 2)
    c.observation.update(valid=False, hand=[None] * 4, elixir=3., elixir_verified=True)
    c.confirm()
    assert c.pending["resource_seen"] and c.confirmed == 0
    c.observation.update(valid=True, hand=["knight", "fireball", "musketeer", "archers"], elixir=8.)
    next_frame(c, 3)
    c.confirm()
    assert c.confirmed == 0
    next_frame(c, 4)
    c.confirm()
    assert c.confirmed == 1 and c.pending is None and len(c.adapter.commands) == 1


def test_small_observed_drop_with_exact_cycle_confirms_but_no_drop_does_not():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.step()
    c.observation.update(hand=["knight", "fireball", "musketeer", "archers"], elixir=8.)
    next_frame(c, 2)
    c.confirm()
    assert c.confirmed == 0 and not c.pending["resource_seen"]
    c.observation["elixir"] = 7.
    next_frame(c, 3)
    c.confirm()
    # The first changed hand remains evidence even though spending arrived later.
    assert c.confirmed == 1 and c.pending is None
    c.observation["elixir"] = 8.
    next_frame(c, 4)
    c.confirm()
    assert c.confirmed == 1


def test_multiple_unrelated_card_changes_do_not_confirm_one_gesture():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.step()
    c.observation.update(hand=["arrows", "minions", "musketeer", "archers"], elixir=3.)
    next_frame(c, 2)
    c.confirm()
    next_frame(c, 3)
    c.confirm()
    assert c.confirmed == 0 and c.pending is not None


def test_confirmed_action_enters_general_history_even_after_hand_animation():
    c = ready()
    c.perception = SimpleNamespace(memory=ActionMemory())
    c.arm(PERMISSION, experimental=True)
    c.step()
    assert c.perception.memory.events == []
    c.observation.update(hand=["knight", "fireball", "musketeer", "archers"], elixir=4.,
                         clock={"valid": True, "elapsed": 20.})
    next_frame(c, 2)
    c.confirm()
    next_frame(c, 3)
    c.confirm()
    event = c.observation["events"][-1]
    assert event["card"] == "giant" and event["tile"] == [7, 20]
    assert event["source"] == "confirmed_gesture_target"


def test_capture_publishes_frame_and_perception_together():
    c = ready()
    c.running = False
    entered, release = threading.Event(), threading.Event()
    def process(image, frame_id, captured):
        entered.set()
        release.wait(2)
        return {**c.observation, "frame_id": frame_id}
    c.perception = SimpleNamespace(process=process)
    c.adapter.capture = lambda: c.frame.image.copy()
    thread = threading.Thread(target=c.capture_loop)
    thread.start()
    assert entered.wait(2)
    assert c.frame.id == c.observation["frame_id"] == 1
    c.shutdown.set()
    release.set()
    thread.join(2)
    assert c.frame.id == c.observation["frame_id"] == 2


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("screencap", 2),
                                    TimeoutError("socket capture timed out"),
                                    ConnectionError("ADB transport disconnected")])
def test_capture_timeout_recovers_preview_without_rearming(monkeypatch, failure):
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.step()
    c.adapter.capture = Mock(side_effect=[
        failure, c.frame.image.copy()])
    def process(image, frame_id, captured):
        c.shutdown.set()
        return {**c.observation, "frame_id": frame_id}
    c.perception = SimpleNamespace(process=process)
    monkeypatch.setattr(c.shutdown, "wait", lambda timeout: c.shutdown.is_set())
    c.capture_loop()
    assert c.adapter.capture.call_count == 2
    assert c.frame.id == c.observation["frame_id"] == 2
    assert c.state == "ready" and c.last_error is None
    assert not c.running and not c.armed and not c.experimental_inputs
    assert c.pending is None and len(c.adapter.commands) == 1
    assert len(c.input_faults) == 1 and "Capture failed" in c.input_faults[0]["reason"]
    session = store.read_json(store.WORKSPACE / "sessions" / c.session_id / "session.json")
    assert session["input_faults"] == c.input_faults
    c.perception = None
    c.start()
    assert c.input_faults == []


@pytest.mark.parametrize("failure_count", [1, 2])
@pytest.mark.parametrize("playing", [False, True])
def test_capture_recovery_resumes_previously_enabled_automatic_play(monkeypatch, failure_count, playing):
    c = ready()
    c.stop()
    c.enable_autoplay(PERMISSION)
    if playing:
        c._autoplay_when_ready()
        c.step()
    old_session = c.session_id
    c.adapter.capture = Mock(side_effect=[
        *[TimeoutError("socket capture timed out") for _ in range(failure_count)],
        c.frame.image.copy()])
    c.perception = SimpleNamespace(
        process=lambda image, frame_id, captured: {**c.observation, "frame_id": frame_id})
    def wait(timeout):
        if c.adapter.capture.call_count <= failure_count:
            assert not c.armed
            assert c.status()["autoplay_active"] and c.autoplay_pause_reason is None
            if playing:
                assert not c.autoplay_paused and c.running and c.pending
            else:
                assert not c.autoplay_paused and not c.running and c.pending is None
            assert len(c.adapter.commands) == int(playing)
            return False
        c.shutdown.set()
        return True
    monkeypatch.setattr(c.shutdown, "wait", wait)
    c.capture_loop()
    assert c.adapter.capture.call_count == failure_count + 1
    assert c.running and not c.autoplay_paused
    assert c.autoplay_pause_reason is None and c.last_error is None
    if playing:
        assert not c.armed and c.pending["recovering"]
        assert c.session_id == old_session and c.pending["frame_id"] == 1
        assert len(c.adapter.commands) == 1
    else:
        assert c.armed and c.experimental_inputs and c.session_id != old_session
        assert c.pending["frame_id"] == c.frame.id == 2
        assert len(c.adapter.commands) == 1
    c.stop()


@pytest.mark.parametrize("mode", ["disabled", "paused", "faulted"])
def test_capture_recovery_does_not_enable_inactive_automatic_play(monkeypatch, mode):
    c = ready()
    if mode != "disabled":
        c.enable_autoplay(PERMISSION)
        if mode == "paused":
            c.stop()
        else:
            c.fault("Action confirmation timed out; no retry")
    c.adapter.capture = Mock(side_effect=[TimeoutError("capture timed out"), c.frame.image.copy()])
    c.perception = SimpleNamespace(
        process=lambda image, frame_id, captured: {**c.observation, "frame_id": frame_id})
    def wait(timeout):
        if c.adapter.capture.call_count == 1:
            return False
        c.shutdown.set()
        return True
    monkeypatch.setattr(c.shutdown, "wait", wait)
    c.capture_loop()
    assert c.adapter.capture.call_count == 2
    assert c.autoplay_paused and not c.armed and not c.running and not c.adapter.commands


@pytest.mark.parametrize("failure_count", [1, 2])
@pytest.mark.parametrize("operation", ["pause", "stop", "fault"])
def test_capture_recovery_never_overrides_an_intervening_stop(monkeypatch, failure_count, operation):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    service = ConsoleService(controller=c)
    c.adapter.capture = Mock(side_effect=[
        *[TimeoutError("capture timed out") for _ in range(failure_count)],
        c.frame.image.copy()])
    c.perception = SimpleNamespace(
        process=lambda image, frame_id, captured: {**c.observation, "frame_id": frame_id})
    def wait(timeout):
        if c.adapter.capture.call_count == 1:
            if operation == "fault":
                c.fault("ADB gesture failed; no retry")
            else:
                service.execute(operation)
        if c.adapter.capture.call_count <= failure_count:
            return False
        c.shutdown.set()
        return True
    monkeypatch.setattr(c.shutdown, "wait", wait)
    c.capture_loop()
    assert c.adapter.capture.call_count == failure_count + 1
    assert c.autoplay_paused and not c.armed and not c.running and not c.adapter.commands


@pytest.mark.parametrize("blocker", ["perception", "menu", "worker", "target"])
def test_capture_recovery_waits_for_normal_automatic_play_gates(monkeypatch, blocker):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    observation = dict(c.observation)
    c.adapter.capture = Mock(side_effect=[TimeoutError("capture timed out"), c.frame.image.copy()])
    def process(image, frame_id, captured):
        recovered = {**observation, "frame_id": frame_id}
        if blocker == "perception":
            recovered["valid"] = False
        elif blocker == "menu":
            recovered.update(valid=False, battle=False, screen="lobby")
        elif blocker == "worker":
            c.autoplay_available = lambda: False
        else:
            c.adapter.instance = {**c.adapter.instance, "index": 1}
        return recovered
    c.perception = SimpleNamespace(process=process)
    def wait(timeout):
        if c.adapter.capture.call_count == 1:
            return False
        c.shutdown.set()
        return True
    monkeypatch.setattr(c.shutdown, "wait", wait)
    c.capture_loop()
    assert c.adapter.capture.call_count == 2
    assert not c.autoplay_paused and not c.armed and not c.running and not c.adapter.commands
    c.shutdown.clear()
    c.observation = observation
    c.autoplay_available = lambda: True
    c.adapter.instance = {**c.adapter.instance, "index": 0}
    next_frame(c, 3)
    c._autoplay_when_ready()
    assert c.running and c.armed
    c.step()
    assert len(c.adapter.commands) == 1
    c.stop()


@pytest.mark.parametrize("failure", [
    subprocess.TimeoutExpired("screencap", 2),
    subprocess.CalledProcessError(1, "screencap"),
])
@pytest.mark.parametrize("automatic", [False, True])
def test_capture_retries_are_bounded_unless_continuous_play_is_requested(monkeypatch, failure, automatic):
    c = ready()
    if automatic:
        c.enable_autoplay(PERMISSION)
    c.arm(PERMISSION, experimental=True)
    c.adapter.capture = Mock(side_effect=failure)
    delays = []
    def wait(delay):
        delays.append(delay)
        if automatic and c.adapter.capture.call_count == 5:
            c.stop()
            c.shutdown.set()
            return True
        return False
    monkeypatch.setattr(c.shutdown, "wait", wait)
    c.capture_loop()
    assert c.adapter.capture.call_count == (5 if automatic else 3)
    assert all(0 < delay <= 2 for delay in delays)
    if not automatic:
        assert c.state == "fault" and "3/3" in c.last_error
    assert c.autoplay_paused and not c.running and not c.armed and not c.adapter.commands


def test_capture_recovery_wait_can_be_cancelled(monkeypatch):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    c.adapter.capture = Mock(side_effect=subprocess.TimeoutExpired("screencap", 2))
    def cancel(timeout):
        c.shutdown.set()
        return True
    monkeypatch.setattr(c.shutdown, "wait", cancel)
    c.capture_loop()
    assert c.adapter.capture.call_count == 1 and not c.running
    assert c.autoplay_paused and not c.armed and not c.adapter.commands


@pytest.mark.parametrize("automatic", [False, True])
def test_unexpected_capture_error_is_not_retried(automatic):
    c = ready()
    if automatic:
        c.enable_autoplay(PERMISSION)
        c._autoplay_when_ready()
    c.adapter.capture = Mock(side_effect=RuntimeError("Unexpected capture error"))
    c.capture_loop()
    assert c.adapter.capture.call_count == 1
    assert c.state == "fault" and not c.running and not c.armed
    assert c.autoplay_paused and not c.adapter.commands


@pytest.mark.parametrize("battle", [True, False])
def test_card_animation_waits_but_menu_disarms_during_confirmation(battle):
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.step()
    def process(image, frame_id, captured):
        c.shutdown.set()
        return {**c.observation, "frame_id": frame_id, "valid": False, "battle": battle}
    c.perception = SimpleNamespace(process=process)
    c.adapter.capture = lambda: c.frame.image.copy()
    c.capture_loop()
    assert bool(c.armed) is battle
    assert len(c.adapter.commands) == 1
    c.stop()


def test_unconfirmed_gesture_times_out_without_retry():
    c = ready()
    c.arm(PERMISSION, experimental=True)
    c.step()
    c.pending["time"] -= CONFIRMATION_TIMEOUT + 1
    c.confirm()
    c.step()
    assert len(c.adapter.commands) == 1 and not c.armed


def test_identity_mismatch_and_invalid_action_rejected():
    for mutation in ({"card": "fireball"}, {"action_id": 99999}, {"tile": [8, 20]}):
        c = ready()
        c.model.decision.update(mutation)
        c.arm(PERMISSION, experimental=True)
        c.step()
        assert not c.adapter.commands and not c.armed


def test_ability_requires_visible_active_card_and_cooldown_confirmation():
    c = ready()
    c.profile.ability_card = "knight"
    c.profile.ability_region = (100, 420, 40, 40)
    c.model.decision = {"action_id": 1, "action": "ABILITY knight", "card": "knight", "tile": None}
    c.observation["ability"] = {"known": True, "ready": True, "card": "knight",
                                "cost": 1, "active_unit_observed": True}
    c.arm(PERMISSION, experimental=True)
    c.step()
    assert c.adapter.commands == [("tap", (120, 440))]
    c.observation["ability"]["ready"] = False
    c.observation["elixir"] = 7.
    next_frame(c, 2)
    c.confirm()
    next_frame(c, 3)
    c.confirm()
    assert c.confirmed == 1


def test_free_ability_requires_cooldown_of_a_still_visible_unit():
    c = ready()
    c.profile.ability_card, c.profile.ability_region = "knight", (100, 420, 40, 40)
    c.profile.ability_cost = 0
    c.model.decision = {"action_id": 1, "action": "ABILITY knight", "card": "knight", "tile": None}
    c.observation["ability"] = {"known": True, "ready": True, "card": "knight",
                                "cost": 0, "active_unit_observed": True}
    c.arm(PERMISSION, experimental=True)
    c.step()
    c.observation["ability"].update(ready=False, active_unit_observed=False)
    next_frame(c, 2)
    c.confirm()
    next_frame(c, 3)
    c.confirm()
    assert c.confirmed == 0
    c.observation["ability"]["active_unit_observed"] = True
    next_frame(c, 4)
    c.confirm()
    next_frame(c, 5)
    c.confirm()
    assert c.confirmed == 1 and len(c.adapter.commands) == 1


def test_saved_permission_is_scoped_to_selected_emulator():
    c = ready()
    service = ConsoleService(controller=c)
    store.atomic_json(store.WORKSPACE / "operator_authorization.json",
                      {"operator_confirmed": True, "instance": 0, "serial": c.adapter.serial,
                       "declaration": PERMISSION})
    assert service.saved_authorization() == PERMISSION
    service.execute("autoplay")
    assert c.status()["autoplay_active"] and not c.armed
    c._autoplay_when_ready()
    assert c.armed
    service.stop()
    c.adapter.serial = "127.0.0.1:16416"
    assert service.saved_authorization() == ""


def test_ui_autoplay_waits_for_next_fresh_frame_instead_of_rejecting_click():
    c = ready()
    c.frame.captured -= .7
    service = ConsoleService(controller=c)
    lines = service.execute("autoplay " + PERMISSION)
    assert "waiting" in lines[0] and c.status()["autoplay_active"] and not c.armed
    c._autoplay_when_ready()
    assert not c.armed and not c.adapter.commands
    next_frame(c, 2)
    c._autoplay_when_ready()
    assert c.armed and c.arm_request is None
    c.stop()


def test_training_cannot_start_while_ui_autoplay_is_pending():
    c = ready()
    service = ConsoleService(controller=c)
    service.execute("autoplay " + PERMISSION)
    config = Mock()
    with pytest.raises(ValueError, match="pending autoplay"):
        service.launch_training(config)
    config.validate.assert_not_called()
    service.stop()
    assert c.arm_request is None


def test_recognized_hand_with_unknown_resource_reports_elixir_not_hand():
    c = ready()
    c.observation.update(hand_source="learned_embedding", hand_accepted=True,
                         battle_score=1., elixir_verified=False, elixir=None, valid=False)
    assert c._runtime_problem() == "Elixir is unknown"
    assert c.step()["reason"] == "Elixir is unknown"
    assert not c.adapter.commands


def test_finished_training_match_is_explained_without_becoming_playable():
    c = ready()
    c.observation.update(battle=False, valid=False, screen="result")
    assert c._runtime_problem().startswith("Match finished")
    assert c.step()["reason"].startswith("Match finished")
    assert not c.adapter.commands and not c.armed


@pytest.mark.parametrize("header_size,channels,pixel_format", [(12, 4, 1), (16, 4, 2), (12, 3, 3)])
def test_raw_capture_header_variants_and_channel_order(header_size, channels, pixel_format):
    pixel = [255, 20, 10, 255][:channels]
    header = struct.pack("<III", 2, 1, pixel_format) + bytes(header_size - 12)
    image = decode_raw_frame(header + bytes(pixel * 2))
    assert image.shape == (1, 2, 3) and image[0, 0].tolist() == [10, 20, 255]
    with pytest.raises(ValueError):
        decode_raw_frame((header + bytes(pixel * 2))[:-1])


def test_inline_preview_never_opens_native_window_by_default(monkeypatch):
    launch = Mock()
    monkeypatch.setattr(NativePreview, "start", launch)
    async def scenario():
        app = OracleTerminal(poll=False, preview=True)
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            assert app.preview_mode == "terminal"
            assert app.query_one("#preview").display
            await pilot.press("v")
            assert not app.query_one("#preview").display
        launch.assert_not_called()
    asyncio.run(scenario())


def test_cli_autoplay_is_explicit_and_exclusive(monkeypatch):
    import royale.terminal
    launch = Mock()
    monkeypatch.setattr(royale.terminal, "run_terminal", launch)
    cli.main(["monitor", "--instance", "0", "--preview", "--autoplay"])
    assert launch.call_args.kwargs["auto_play"] is True
    assert launch.call_args.kwargs["auto_start"] is True
    with pytest.raises(SystemExit):
        cli.main(["monitor", "--dry-run", "--autoplay"])


def test_automatic_play_starts_and_arms_only_after_a_fresh_valid_battle():
    c = ready()
    c.stop()
    c.observation.update(battle=False, valid=False, screen="lobby")
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    assert not c.running and not c.armed and not c.adapter.commands
    c.observation.update(battle=True, valid=True, screen="battle")
    c.frame.captured -= 1
    c._autoplay_when_ready()
    assert not c.running and not c.armed
    next_frame(c, 2)
    old_session = c.session_id
    c._autoplay_when_ready()
    assert c.running and c.armed and c.session_id != old_session
    assert not c.adapter.commands
    c.step()
    assert len(c.adapter.commands) == 1


@pytest.mark.parametrize("operation", ["pause", "stop"])
def test_pause_and_stop_override_automatic_play_until_explicit_resume(operation):
    c = ready()
    service = ConsoleService(controller=c)
    service.execute("auto " + PERMISSION)
    c._autoplay_when_ready()
    service.execute(operation)
    next_frame(c, 2)
    c._autoplay_when_ready()
    assert c.autoplay_paused and not c.armed and not c.running
    service.execute("start")
    assert not c.autoplay_paused and not c.armed
    c._autoplay_when_ready()
    assert c.armed


def test_automatic_play_waits_for_workers_and_never_crosses_emulator_scope():
    c = ready()
    c.stop()
    c.enable_autoplay(PERMISSION)
    c.autoplay_available = lambda: False
    c._autoplay_when_ready()
    assert not c.armed and not c.running
    c.autoplay_available = lambda: True
    c.adapter.instance = {**c.adapter.instance, "index": 1}
    c._autoplay_when_ready()
    assert not c.armed and not c.running and not c.adapter.commands


@pytest.mark.parametrize("reason", ["Capture failed; inputs off",
                                    "Action confirmation timed out; no retry"])
def test_real_faults_do_not_restart_automatic_play_on_recovered_frames(reason):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    c.fault(reason)
    c.state, c.last_error = "ready", None
    next_frame(c, 2)
    c._autoplay_when_ready()
    assert c.autoplay_paused and not c.armed and not c.running and not c.adapter.commands


def test_capture_worker_starts_automatic_play_with_no_ui_command(monkeypatch):
    c = ready()
    c.stop()
    c.enable_autoplay(PERMISSION)
    c.adapter.capture = lambda: c.frame.image.copy()
    c.perception = SimpleNamespace(
        process=lambda image, frame_id, captured: {**c.observation, "frame_id": frame_id},
        reset=lambda: None)
    monkeypatch.setattr(c.shutdown, "wait", lambda timeout: c.shutdown.set() or True)
    c.capture_loop()
    assert c.armed and c.running and len(c.adapter.commands) == 1
    c.stop()


@pytest.mark.parametrize("screen", ["result", "lobby", "practice_menu", "training_confirm", "unknown", None])
def test_nonbattle_screen_waits_then_next_battle_gets_a_new_session(monkeypatch, screen):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    old_session = c.session_id
    c.adapter.capture = lambda: c.frame.image.copy()
    c.perception = SimpleNamespace(
        process=lambda image, frame_id, captured: {**c.observation, "frame_id": frame_id,
                                                  "battle": False, "valid": False, "screen": screen},
        reset=lambda: None)
    monkeypatch.setattr(c.shutdown, "wait", lambda timeout: c.shutdown.set() or True)
    c.capture_loop()
    assert not c.armed and not c.running and not c.autoplay_paused
    assert c.state == "watching" and c.status()["autoplay_active"]
    assert not c.adapter.commands and not c.input_faults
    c.shutdown.clear()
    if screen == "result":
        c.match_result = {"outcome": "win"}
    c.observation.update(battle=True, valid=True, screen="battle")
    next_frame(c, c.frame.id + 1)
    c._autoplay_when_ready()
    assert c.armed and c.session_id != old_session and c.match_result is None


@pytest.mark.parametrize("fault", [True, False])
def test_confirmed_match_end_only_releases_battle_end_pause_not_operator_pause(fault):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    store.atomic_json(c.profile_dir / "practice-navigation.json", {"synthetic_test": True})
    c.result_reader = SimpleNamespace(read=Mock(return_value={"outcome": "win", "score": .99}))
    if fault:
        c.fault("Battle screen not recognized; disarmed")
    else:
        c.stop("STOP")
    first = Frame(10, 1., c.frame.image)
    c.observe_result(first, {"battle": False})
    c.last_result_check = 0
    c.observe_result(Frame(11, 2., c.frame.image), {"battle": False})
    assert c.match_result["outcome"] == "win"
    assert c.autoplay_paused is not fault
    assert not c.armed and not c.adapter.commands


def test_explicit_dry_run_keeps_automatic_play_paused():
    c = ready()
    service = ConsoleService(controller=c)
    service.execute("auto " + PERMISSION)
    service.execute("dry-run")
    next_frame(c, 2)
    c._autoplay_when_ready()
    c.step()
    assert c.running and c.autoplay_paused and not c.armed and not c.adapter.commands


def test_training_is_blocked_while_automatic_play_is_waiting():
    c = ready()
    c.stop()
    service = ConsoleService(controller=c)
    service.execute("auto " + PERMISSION)
    config = Mock()
    with pytest.raises(ValueError, match="pause automatic"):
        service.launch_training(config)
    config.validate.assert_not_called()
    with pytest.raises(ValueError, match="pause automatic"):
        service.execute("sim-train 4 2 42 cpu")


def test_saved_automatic_permission_requires_opt_in_and_correct_target():
    c = ready()
    service = ConsoleService(controller=c)
    path = store.WORKSPACE / "operator_authorization.json"
    record = {"operator_confirmed": True, "instance": 0, "serial": c.adapter.serial,
              "declaration": PERMISSION, "auto_arm": False}
    store.atomic_json(path, record)
    assert not service.saved_autoplay_authorization()
    store.atomic_json(path, {**record, "auto_arm": True})
    assert service.saved_autoplay_authorization() == PERMISSION
    c.adapter.serial = "127.0.0.1:16416"
    assert not service.saved_autoplay_authorization()


def test_default_bootstrap_starts_with_saved_permission_but_explicit_dry_run_does_not():
    async def scenario():
        c = ready()
        service = ConsoleService(controller=c)
        service.saved_authorization = lambda: PERMISSION
        for automatic, expected in ((True, ["start"]), (False, [])):
            app = OracleTerminal(service=service, poll=False, automatic=automatic)
            app.execute = Mock(side_effect=lambda command, epoch: asyncio.sleep(0))
            await app.bootstrap()
            assert [call.args[0] for call in app.execute.call_args_list] == expected
        service.close()
    asyncio.run(scenario())


def test_space_pauses_waiting_autoplay_and_resumes_when_paused():
    async def scenario():
        c = ready()
        c.stop()
        service = ConsoleService(controller=c)
        service.execute("auto " + PERMISSION)
        app = OracleTerminal(service=service, poll=False)
        async with app.run_test(size=(120, 40)) as pilot:
            app.dispatch = Mock()
            await pilot.press("space")
            app.dispatch.assert_called_once_with("pause")
            assert "AUTO WAIT" in app.query_one("#identity").content.plain
            service.execute("pause")
            app.render_telemetry(c.status())
            assert "PAUSED" in app.query_one("#identity").content.plain
            app.dispatch.reset_mock()
            await pilot.press("space")
            app.dispatch.assert_called_once_with("start")
    asyncio.run(scenario())


@pytest.mark.parametrize("paused,cancelled", [(False, False), (True, False), (False, True)])
def test_practice_restores_only_previously_active_auto_and_stop_always_wins(monkeypatch, paused, cancelled):
    c = ready()
    service = ConsoleService(controller=c)
    service.saved_authorization = lambda: PERMISSION
    service.execute("auto " + PERMISSION)
    if paused:
        service.execute("pause")
    def navigate(controller, authorization):
        controller.stop("Explicit Training Camp launch; disarmed")
        if cancelled:
            controller.stop("STOP during navigation completion")
    monkeypatch.setattr("royale.practice.launch_practice", navigate)
    service.execute("practice")
    assert c.autoplay_paused is (paused or cancelled)
    assert not c.armed and not c.adapter.commands


def test_cli_dry_run_explicitly_disables_saved_auto_opt_in(monkeypatch):
    launch = Mock()
    monkeypatch.setattr("royale.terminal.run_terminal", launch)
    cli.main(["monitor", "--dry-run"])
    assert launch.call_args.kwargs["automatic"] is False
    assert not launch.call_args.kwargs.get("auto_play")


def test_automatic_start_preserves_recognized_overtime_through_card_dealing(monkeypatch):
    from royale.board_vision import BoardPerception
    from royale.live_policy import visible_mask

    class OvertimeVision:
        def __init__(self, cards):
            self.cards, self.elixir = cards[:], 8

        def hand(self, image, profile):
            return self.cards[:], [{"card": card, "accepted": card is not None,
                                    "similarity": .85, "margin": .4} for card in self.cards]

        def number(self, image, region, kind):
            return ({"value": 110, "phase": "overtime", "score": .999}
                    if kind == "timer" else {"value": self.elixir, "score": .999})

        def units(self, image, profile, bars):
            return []

    c = ready()
    c.stop()
    c.profile.vision_backend = "learned"
    c.profile.timer_region = (180, 20, 60, 30)
    c.profile.elixir_number_region = (10, 550, 20, 25)
    vision = OvertimeVision(c.profile.cards)
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(c.profile, c.profile_dir)
    reset = Mock(wraps=reader.reset)
    reader.reset = reset
    c.perception = reader
    captured = time.monotonic() - .5
    reader.process(c.frame.image, 2, captured)
    c.observation = reader.process(c.frame.image, 3, captured + .4)
    c.frame = Frame(3, captured + .4, c.frame.image)
    c.captures = 3
    assert c.observation["valid"] and reader.clock_phase == "overtime"
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    reset.assert_not_called()
    assert c.armed and reader.last_battle_captured == c.frame.captured
    c.step()
    assert len(c.adapter.commands) == 1

    # The deployed Giant slot is temporarily blank. Battle continuity remains
    # recognized, but the unknown hand must never authorize another gesture.
    vision.cards[2] = None
    next_frame(c, 4)
    c.observation = reader.process(c.frame.image, 4, c.frame.captured)
    assert c.observation["battle"] and not c.observation["valid"]
    assert c.observation["battle_corroboration"]["recent_battle"]
    assert not visible_mask(c.observation, c.profile)[1:].any()
    c.confirm()
    c.step()
    assert c.armed and c.pending and len(c.adapter.commands) == 1

    vision.cards = ["knight", "fireball", "musketeer", "archers"]
    vision.elixir = 3
    for frame_id in (5, 6, 7):
        next_frame(c, frame_id)
        c.observation = reader.process(c.frame.image, frame_id, c.frame.captured)
        c.confirm()
    assert c.confirmed == 1 and c.pending is None and c.armed
    assert len(c.adapter.commands) == 1


def test_explicit_new_dry_run_still_resets_perception():
    c = ready()
    c.perception = SimpleNamespace(reset=Mock())
    c.start()
    c.perception.reset.assert_called_once()


@pytest.mark.parametrize("screen", ["result", "lobby", "unknown", None])
def test_step_waits_between_games_without_needing_result_ocr(screen):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    session = c.session_id
    c.observation.update(battle=False, valid=False, screen=screen)
    assert c.step()["state"] == "blocked"
    assert c.state == "watching" and c.status()["autoplay_active"]
    assert not c.autoplay_paused and not c.armed and not c.running
    c.result_watch_started = time.monotonic() - 120
    c._autoplay_when_ready()
    assert not c.armed and not c.adapter.commands and c.match_result is None
    c.observation.update(battle=True, valid=True, screen="battle")
    next_frame(c, 2)
    c._autoplay_when_ready()
    assert c.armed and c.running and c.session_id != session
    assert c.match_result is None and not c.input_faults
    c.stop()


def test_missing_observation_keeps_automatic_play_waiting(monkeypatch):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    original = copy.deepcopy(c.observation)
    c.adapter.capture = lambda: c.frame.image.copy()
    c.perception = SimpleNamespace(process=lambda *args: None)
    monkeypatch.setattr(c.shutdown, "wait", lambda timeout: c.shutdown.set() or True)
    c.capture_loop()
    assert c.state == "watching" and c.status()["autoplay_active"]
    assert not c.armed and not c.running and not c.adapter.commands
    c.shutdown.clear()
    c.observation = original
    next_frame(c, 3)
    c._autoplay_when_ready()
    assert c.armed and not c.autoplay_paused
    c.stop()


@pytest.mark.parametrize("gap", ["hand", "elixir", "perception", "stale", "deck", "deck_no_reason"])
def test_observation_gap_waits_and_resumes_in_the_same_session(gap):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    session = c.session_id
    original = copy.deepcopy(c.observation)
    if gap == "hand":
        c.observation["hand"][0] = None
    elif gap == "elixir":
        c.observation["elixir"] = None
    elif gap == "perception":
        c.observation.update(hand_source="learned_embedding", hand_accepted=True,
                             battle_score=.999, elixir_verified=True, valid=False)
    elif gap.startswith("deck"):
        c.observation.update(deck_mismatch=["skeletons"], valid=False)
        c.observation["hand"][0] = None
        if gap == "deck":
            c.observation["reason"] = "Deck reading uncertain: skeletons"
    else:
        c.frame.captured -= FRESH_FRAME_GRACE + 1
        c.last_trusted_capture = c.frame.captured
    assert c.step()["state"] == "blocked"
    assert c.running and not c.armed and not c.autoplay_paused
    assert c.status()["autoplay_active"] and c.session_id == session
    assert not c.adapter.commands and not c.input_faults
    c._autoplay_when_ready()
    assert not c.armed
    c.observation = original
    next_frame(c, 2)
    c._autoplay_when_ready()
    assert c.armed and c.session_id == session
    c.step()
    assert len(c.adapter.commands) == 1
    c.stop()


@pytest.mark.parametrize("change", ["new_frame", "stale", "menu", "deck"])
def test_changed_observation_during_inference_waits_in_continuous_mode(change):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    def before():
        if change == "new_frame":
            next_frame(c, 2)
        elif change == "stale":
            c.frame.captured -= FRESH_FRAME_GRACE + 1
            c.last_trusted_capture = c.frame.captured
        elif change == "deck":
            c.observation.update(deck_mismatch=["skeletons"], reason="Deck reading uncertain: skeletons")
        else:
            c.observation.update(battle=False, valid=False, screen="unknown")
    c.model.before = before
    assert c.step()["state"] == "blocked"
    assert not c.armed and not c.adapter.commands and not c.autoplay_paused
    assert c.last_error is None and c.status()["autoplay_active"]
    c.stop()


@pytest.mark.parametrize("mismatch", ["device", "resolution"])
@pytest.mark.parametrize("deck_warning", [False, True])
def test_continuous_wait_does_not_hide_configuration_faults(mismatch, deck_warning):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    if deck_warning:
        c.observation.update(deck_mismatch=["skeletons"], reason="Deck reading uncertain: skeletons")
    if mismatch == "device":
        c.adapter.serial = "127.0.0.1:16416"
    else:
        c.frame.image = np.zeros((400, 300, 3), np.uint8)
    assert c.step()["state"] == "blocked"
    assert not c.armed and c.autoplay_paused and not c.status()["autoplay_active"]
    assert c.state == "fault" and not c.adapter.commands


@pytest.mark.parametrize("armed", [False, True])
def test_capture_keeps_autoplay_enabled_through_repeated_deck_warnings(monkeypatch, armed):
    c = ready()
    c.enable_autoplay(PERMISSION)
    if armed:
        c._autoplay_when_ready()
    session, profile = c.session_id, c.profile
    original = copy.deepcopy(c.observation)
    frames = [0]

    def process(image, frame_id, captured):
        frames[0] += 1
        obs = {**copy.deepcopy(original), "frame_id": frame_id}
        if frames[0] <= 3:
            obs.update(valid=False, deck_mismatch=["skeletons"], reason="Deck reading uncertain: skeletons")
            obs["hand"][0] = None
        return obs

    def wait(timeout):
        assert c.status()["autoplay_active"] and not c.autoplay_paused
        assert c.last_error is None and not c.input_faults
        if frames[0] <= 3:
            assert not c.armed and not c.adapter.commands
        else:
            c.shutdown.set()
        return c.shutdown.is_set()

    c.adapter.capture = lambda: c.frame.image.copy()
    c.perception = SimpleNamespace(process=process)
    monkeypatch.setattr(c.shutdown, "wait", wait)
    c.capture_loop()
    assert frames[0] == 4 and c.armed and c.pending
    assert len(c.adapter.commands) == 1
    assert c.session_id == session and c.profile is profile
    c.stop()


def test_stop_during_deck_warning_cancels_automatic_recovery():
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    original = copy.deepcopy(c.observation)
    c.observation.update(deck_mismatch=["skeletons"], reason="Deck reading uncertain: skeletons")
    c.step()
    assert c.status()["autoplay_active"] and not c.armed
    c.stop("STOP")
    c.observation = original
    next_frame(c, 2)
    c._autoplay_when_ready()
    assert c.autoplay_paused and not c.armed and not c.running
    assert not c.adapter.commands


@pytest.mark.parametrize("waiting_in_match", [True, False])
def test_stop_while_waiting_cannot_be_undone_by_next_valid_frame(waiting_in_match):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    original = copy.deepcopy(c.observation)
    c.observation.update(valid=False, battle=waiting_in_match)
    c.step()
    assert c.status()["autoplay_active"] and not c.armed
    c.stop("STOP")
    c.observation = original
    next_frame(c, 2)
    c._autoplay_when_ready()
    assert not c.armed and not c.running and c.autoplay_paused
    assert not c.status()["autoplay_active"] and not c.adapter.commands


def test_unconfirmed_actions_are_not_retried_by_observation_recovery():
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    c.step()
    assert c.pending and len(c.adapter.commands) == 1
    c.pending["time"] -= CONFIRMATION_TIMEOUT + 1
    c.confirm()
    next_frame(c, 2)
    c._autoplay_when_ready()
    c.step()
    assert not c.armed and not c.autoplay_paused and c.pending["recovering"]
    assert len(c.adapter.commands) == 1


def test_unknown_screen_does_not_discard_an_unconfirmed_action_and_retry(monkeypatch):
    c = ready()
    c.enable_autoplay(PERMISSION)
    c._autoplay_when_ready()
    c.step()
    original = copy.deepcopy(c.observation)
    c.adapter.capture = lambda: c.frame.image.copy()
    c.perception = SimpleNamespace(
        process=lambda image, frame_id, captured: {**original, "frame_id": frame_id,
                                                  "battle": False, "valid": False, "screen": "unknown"})
    monkeypatch.setattr(c.shutdown, "wait", lambda timeout: c.shutdown.set() or True)
    c.capture_loop()
    assert not c.autoplay_paused and not c.armed and c.pending["recovering"]
    c.shutdown.clear()
    c.observation = original
    next_frame(c, 3)
    c._autoplay_when_ready()
    assert not c.armed and len(c.adapter.commands) == 1


@pytest.mark.parametrize("problem", ["hand", "menu", "deck", "deck_no_reason"])
def test_terminal_shows_auto_wait_and_escape_still_stops(problem):
    async def scenario():
        c = ready()
        c.enable_autoplay(PERMISSION)
        c._autoplay_when_ready()
        c.observation.update(valid=False, battle=problem != "menu")
        if problem.startswith("deck"):
            c.observation["deck_mismatch"] = ["skeletons"]
            if problem == "deck":
                c.observation["reason"] = "Deck reading uncertain: skeletons"
        c.step()
        app = OracleTerminal(service=ConsoleService(controller=c), poll=False)
        async with app.run_test(size=(120, 40)) as pilot:
            identity = app.query_one("#identity").content.plain
            assert "AUTO WAIT" in identity and "inputs=WAIT" in identity
            if problem.startswith("deck"):
                assert "Autoplay will resume" in app.query_one("#decision").content.plain
            await pilot.press("escape")
            identity = app.query_one("#identity").content.plain
            assert "PAUSED" in identity and "inputs=OFF" in identity
            assert not c.status()["autoplay_active"] and not c.armed
            assert "Autoplay will resume" not in app.query_one("#decision").content.plain
    asyncio.run(scenario())


def test_capture_worker_survives_frame_expiring_during_session_start(monkeypatch):
    now = [1000.]
    monkeypatch.setattr("royale.emulator.time.monotonic", lambda: now[0])
    c = ready()
    c.stop()
    c.enable_autoplay(PERMISSION)
    original_start = c.start
    def slow_start(**kwargs):
        result = original_start(**kwargs)
        now[0] += .75
        return result
    monkeypatch.setattr(c, "start", slow_start)
    c.adapter.capture = Mock(side_effect=lambda: c.frame.image.copy())
    c.perception = SimpleNamespace(
        process=lambda image, frame_id, captured: {**c.observation, "frame_id": frame_id})
    def wait(delay):
        if c.adapter.capture.call_count == 1:
            assert c.status()["autoplay_active"] and not c.armed
            assert c.last_error is None and not c.adapter.commands
            return False
        c.shutdown.set()
        return True
    monkeypatch.setattr(c.shutdown, "wait", wait)
    c.capture_loop()
    assert c.adapter.capture.call_count == 2
    assert c.armed and c.status()["autoplay_active"] and c.last_error is None
    assert len(c.adapter.commands) == 1


@pytest.mark.parametrize("continuous", [False, True])
def test_frame_aging_between_readiness_and_arm_is_retried_on_a_fresh_frame(monkeypatch, continuous):
    now = [1000.]
    monkeypatch.setattr("royale.emulator.time.monotonic", lambda: now[0])
    c = ready()
    if continuous:
        c.enable_autoplay(PERMISSION)
        arm_when_ready = c._autoplay_when_ready
    else:
        c.request_autoplay(PERMISSION)
        arm_when_ready = c._arm_when_ready
    original_arm = c.arm
    def slow_arm(*args, **kwargs):
        now[0] += .75
        return original_arm(*args, **kwargs)
    monkeypatch.setattr(c, "arm", slow_arm)
    arm_when_ready()
    assert not c.armed and not c.adapter.commands and c.last_error is None
    assert c.status()["autoplay_active"] if continuous else c.arm_request is not None
    monkeypatch.setattr(c, "arm", original_arm)
    next_frame(c, 2)
    arm_when_ready()
    assert c.armed


def test_automatic_arm_does_not_hide_configuration_errors(monkeypatch):
    c = ready()
    c.enable_autoplay(PERMISSION)
    monkeypatch.setattr(c, "arm", Mock(side_effect=ValueError("Checkpoint deck does not match calibration")))
    with pytest.raises(ValueError, match="Checkpoint deck"):
        c._autoplay_when_ready()
    assert not c.armed and not c.adapter.commands
