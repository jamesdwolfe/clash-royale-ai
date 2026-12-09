from types import SimpleNamespace
from unittest.mock import Mock
import subprocess
import threading

import numpy as np
import pytest

from royale.emulator import Frame
from royale.outcomes import PlayAgainReader, classify_play_again
from test_autoplay import PERMISSION, ready


def line(text, x=120, y=500, width=80, height=25, score=.99):
    return [[[x, y], [x + width, y], [x + width, y + height], [x, y + height]], text, score]


def result_lines():
    return [line("Winner!", y=100), line("Play Again")]


@pytest.mark.parametrize("label", ["Winner!", "Victory", "Defeat", "Draw", "Match Over", "Battle Over"])
def test_play_again_requires_an_explicit_end_label_and_lower_button(label):
    reading = classify_play_again([line(label, y=100), line("Play Again")], (600, 300, 3))
    assert reading["target"] == [160, 512]
    assert reading["source"] == "visible_play_again_ocr"


def test_stylized_result_text_uses_corroboration_not_unrealistic_ocr_confidence():
    lines = [line("WinNeR!", y=100, score="0.697"), line("Play Again", score="0.854")]
    assert classify_play_again(lines, (600, 300, 3))["target"] == [160, 512]


@pytest.mark.parametrize("button", [
    [line("Play", x=110, width=35), line("Again", x=150, width=45)],
    [line("Play", y=470), line("Again", y=500)],
])
def test_play_again_accepts_spatially_adjacent_split_text(button):
    assert classify_play_again([line("Winner!", y=100), *button], (600, 300, 3))


def observed_result_lines():
    """Actual OCR geometry and scores from the visible 900x1600 rematch screen."""
    return [
        [[[336, 154], [564, 156], [563, 201], [335, 199]], "WinNeR!", "0.71583042293787"],
        [[[260, 1410], [364, 1416], [362, 1458], [258, 1452]], "Play", "0.6754488825798035"],
        [[[248, 1452], [375, 1454], [374, 1496], [247, 1494]], "AgaiN", "0.7765640715758005"],
    ]


def test_real_two_line_button_with_overlapping_outlines_is_recognized():
    reading = classify_play_again(observed_result_lines(), (1600, 900, 3))
    assert reading["target"] == [311, 1453]
    assert reading["button_box"] == [247., 1410., 375., 1496.]
    assert reading["label_box"] == [335., 154., 564., 201.]


@pytest.mark.parametrize("change", ["weak_play", "weak_again", "overlap", "reversed", "offset", "no_result"])
def test_two_line_real_button_still_needs_confident_coherent_geometry(change):
    lines = observed_result_lines()
    if change == "weak_play":
        lines[1][2] = .64
    elif change == "weak_again":
        lines[2][2] = .64
    elif change == "overlap":
        lines[2][0] = [[247, 1420], [375, 1420], [375, 1464], [247, 1464]]
    elif change == "reversed":
        lines[1][1], lines[2][1] = lines[2][1], lines[1][1]
    elif change == "offset":
        lines[2][0] = [[x + 100, y] for x, y in lines[2][0]]
    else:
        lines = lines[1:]
    assert classify_play_again(lines, (1600, 900, 3)) is None


@pytest.mark.parametrize("lines", [
    [], [line("Play Again")], [line("Winner!", y=100), line("OK")],
    [line("Winner!", y=100), line("Battle")],
    [line("Winner!", y=100), line("Play Again", y=200)],
    [line("Winner!", y=100), line("Play Again", score=.75)],
    [line("Winner!", y=100, score=.6), line("Play Again")],
    [line("Winner!", y=100), line("Play Again 500")],
    [*result_lines(), line("Play Again", x=10)],
    [line("Winner!", y=100), line("Play", x=10), line("Again", x=200)],
    [line("Winner!", y=100), line("Play", y=450), line("Again", y=550)],
    [line("Winner!", y=100), line("Play Again", x=260)],
    [line("Winner!", y=100), line("Play Again", score=float("nan"))],
    [line("Winner!", y=100), [[[0, 0]], "Play Again", .99]],
])
def test_ambiguous_or_unrelated_text_never_supplies_a_tap(lines):
    assert classify_play_again(lines, (600, 300, 3)) is None


def test_reader_uses_ocr_and_skips_blank_frames():
    reader = PlayAgainReader()
    reader.engine = Mock(return_value=(result_lines(), None))
    assert reader.read(np.zeros((600, 300, 3), np.uint8)) is None
    reader.engine.assert_not_called()
    image = np.random.default_rng(7).integers(0, 255, (600, 300, 3), dtype=np.uint8)
    assert reader.read(image)["target"] == [160, 512]


def test_reader_revalidates_both_cached_text_patches_without_rerunning_ocr():
    reader = PlayAgainReader()
    reader.engine = Mock(return_value=(result_lines(), None))
    image = np.random.default_rng(8).integers(0, 255, (600, 300, 3), dtype=np.uint8)
    first = reader.read(image)
    assert reader.read(image.copy()) == first
    reader.engine.assert_called_once()
    reader.engine.return_value = ([], None)
    changed = image.copy()
    changed[100:125, 120:200] = 0
    assert reader.read(changed) is None
    assert reader.engine.call_count == 2
    reader.engine.return_value = (result_lines(), None)
    reader.read(image)
    reader.engine.return_value = ([], None)
    changed = image.copy()
    changed[500:525, 120:200] = 0
    assert reader.read(changed) is None
    assert reader.engine.call_count == 4


@pytest.fixture
def rematch(monkeypatch):
    now = [100.]
    monkeypatch.setattr("royale.emulator.time.monotonic", lambda: now[0])
    c = ready()
    c.stop()
    c.enable_autoplay(PERMISSION)
    c.observation.update(battle=False, valid=False, screen="unknown")
    c.play_again_reader = SimpleNamespace(
        read=Mock(return_value=classify_play_again(result_lines(), c.frame.image.shape)))
    return c, now


def scan(c, now, *, advance=.8):
    now[0] += advance
    c.frame = Frame(c.frame.id + 1, now[0], c.frame.image)
    c.observation["frame_id"] = c.frame.id
    c._play_again_when_ready()
    if c.gesture_thread:
        c.gesture_thread.join(timeout=1)


def test_autoplay_taps_once_then_resumes_with_a_new_battle_session(rematch):
    c, now = rematch
    old_session = c.session_id
    scan(c, now)
    assert not c.adapter.commands
    scan(c, now)
    assert c.adapter.commands == [("tap", (160, 512))]
    assert c.play_again_clicked and c.status()["autoplay_active"]
    assert not c.armed and not c.running and c.confirmed == 0
    for _ in range(3):
        scan(c, now)
    assert len(c.adapter.commands) == 1
    c.observation.update(battle=True, valid=True, screen="battle")
    scan(c, now)
    assert not c.play_again_clicked
    c._autoplay_when_ready()
    assert c.armed and c.running and c.session_id != old_session
    c._wait_for_observation("Match finished")
    c.observation.update(battle=False, valid=False, screen="result")
    scan(c, now)
    scan(c, now)
    assert len(c.adapter.commands) == 2


@pytest.mark.parametrize("blocker", [
    "dry_run", "stop", "shutdown", "training", "instance", "serial", "resolution",
    "calibration", "model", "gesture", "arm_request", "armed", "transition", "lobby",
])
def test_rematch_requires_active_scoped_autoplay_and_no_other_input(rematch, blocker):
    c, now = rematch
    if blocker == "dry_run":
        c.autoplay_authorization = None
    elif blocker == "stop":
        c.stop()
    elif blocker == "shutdown":
        c.shutdown.set()
    elif blocker == "training":
        c.autoplay_available = lambda: False
    elif blocker == "instance":
        c.adapter.instance = {**c.adapter.instance, "index": 1}
    elif blocker == "serial":
        c.adapter.serial = "127.0.0.1:16385"
    elif blocker == "resolution":
        c.frame.image = np.zeros((700, 300, 3), np.uint8)
    elif blocker == "calibration":
        c.profile.geometry_reviewed = False
    elif blocker == "model":
        c.model = None
    elif blocker == "gesture":
        c.gesture_process = Mock()
    elif blocker == "arm_request":
        c.arm_request = {"authorization": PERMISSION}
    elif blocker == "armed":
        c.armed = True
    elif blocker == "transition":
        c.observation["battle_transition"] = True
    elif blocker == "lobby":
        c.observation["screen"] = "lobby"
    scan(c, now)
    scan(c, now)
    assert not c.adapter.commands
    c.play_again_reader.read.assert_not_called()


@pytest.mark.parametrize("change", ["stale", "future", "frame_id"])
def test_rematch_rejects_invalid_frame_evidence(rematch, change):
    c, now = rematch
    scan(c, now)
    now[0] += .8
    c.frame = Frame(c.frame.id + 1, now[0], c.frame.image)
    c.observation["frame_id"] = c.frame.id
    if change == "stale":
        c.frame.captured -= .6
    elif change == "future":
        c.frame.captured += 1
    else:
        c.observation["frame_id"] -= 1
    c._play_again_when_ready()
    assert not c.adapter.commands and c.play_again_candidate is None


@pytest.mark.parametrize("change", ["stop", "frame", "slow_ocr", "instance", "training"])
def test_rematch_rechecks_state_after_ocr(rematch, change):
    c, now = rematch
    scan(c, now)
    reading = c.play_again_reader.read.return_value
    def read(image):
        if change == "stop":
            c.stop()
        elif change == "frame":
            c.frame = Frame(c.frame.id + 1, now[0], image)
        elif change == "slow_ocr":
            now[0] += .6
        elif change == "instance":
            c.adapter.instance = {**c.adapter.instance, "index": 1}
        else:
            c.autoplay_available = lambda: False
        return reading
    c.play_again_reader.read.side_effect = read
    scan(c, now)
    assert not c.adapter.commands and c.play_again_candidate is None


def test_stop_start_does_not_repeat_an_already_dispatched_rematch(rematch):
    c, now = rematch
    scan(c, now)
    scan(c, now)
    c.stop()
    c.enable_autoplay(PERMISSION)
    scan(c, now)
    scan(c, now)
    assert len(c.adapter.commands) == 1


def test_slow_initial_ocr_uses_two_later_fresh_template_matches(rematch):
    c, now = rematch
    c.frame.image = np.random.default_rng(9).integers(0, 255, (600, 300, 3), dtype=np.uint8)
    c.play_again_reader = PlayAgainReader()
    def slow_ocr(image):
        now[0] += 1.2
        return result_lines(), None
    c.play_again_reader.engine = Mock(side_effect=slow_ocr)
    scan(c, now)
    assert not c.adapter.commands and c.play_again_candidate is None
    scan(c, now)
    assert not c.adapter.commands and c.play_again_candidate
    scan(c, now)
    assert c.adapter.commands == [("tap", (160, 512))]
    c.play_again_reader.engine.assert_called_once()


def test_missing_or_moved_button_resets_confirmation(rematch):
    c, now = rematch
    scan(c, now)
    reading = c.play_again_reader.read.return_value
    c.play_again_reader.read.return_value = None
    scan(c, now)
    c.play_again_reader.read.return_value = reading
    scan(c, now)
    assert not c.adapter.commands
    c.play_again_reader.read.return_value = {**reading, "target": [200, 512]}
    scan(c, now)
    assert not c.adapter.commands
    scan(c, now)
    assert c.adapter.commands == [("tap", (200, 512))]


def test_two_result_frames_can_clear_unresolved_last_card_without_confirming_it(rematch):
    c, now = rematch
    c.pending = {"kind": "play", "card_key": "giant"}
    scan(c, now)
    assert c.pending and not c.adapter.commands
    scan(c, now)
    assert c.pending is None and c.confirmed == 0 and len(c.adapter.commands) == 1


def test_synchronous_dispatch_failure_pauses_without_retry(rematch):
    c, now = rematch
    c.adapter.dispatch_tap = Mock(side_effect=OSError("Disconnected"))
    scan(c, now)
    scan(c, now)
    assert c.autoplay_paused and c.play_again_clicked
    scan(c, now)
    c.adapter.dispatch_tap.assert_called_once()


@pytest.mark.parametrize("failure", ["exit", "timeout", "transport"])
def test_failed_rematch_input_pauses_without_retry(rematch, failure):
    c, now = rematch
    process = Mock(returncode=1 if failure == "exit" else 0)
    if failure == "timeout":
        process.communicate.side_effect = [subprocess.TimeoutExpired("tap", 2), (b"", b"")]
    elif failure == "transport":
        process.communicate.side_effect = OSError("Disconnected")
    c.adapter.dispatch_tap = Mock(return_value=process)
    scan(c, now)
    scan(c, now)
    assert c.autoplay_paused and c.gesture_process is None
    scan(c, now)
    c.adapter.dispatch_tap.assert_called_once()
    if failure == "timeout":
        process.kill.assert_called_once()


def test_rematch_cannot_arm_gameplay_while_its_tap_is_running(rematch):
    c, now = rematch
    release = threading.Event()
    process = Mock(returncode=0)
    process.communicate.side_effect = lambda timeout: release.wait(timeout)
    c.adapter.dispatch_tap = Mock(return_value=process)
    scan(c, now)
    now[0] += .8
    c.frame = Frame(c.frame.id + 1, now[0], c.frame.image)
    c.observation["frame_id"] = c.frame.id
    c._play_again_when_ready()
    try:
        c.observation.update(battle=True, valid=True, screen="battle")
        c._autoplay_when_ready()
        assert not c.armed and c.gesture_process is process
    finally:
        release.set()
        c.gesture_thread.join(timeout=1)
    c._autoplay_when_ready()
    assert c.armed


def test_capture_worker_automatically_selects_play_again(rematch, monkeypatch):
    c, now = rematch
    c.adapter.capture = lambda: c.frame.image.copy()
    c.perception = SimpleNamespace(
        process=lambda image, frame_id, captured: {**c.observation, "frame_id": frame_id})
    def wait(timeout):
        now[0] += .8
        if c.play_again_clicked:
            c.shutdown.set()
        return c.shutdown.is_set()
    monkeypatch.setattr(c.shutdown, "wait", wait)
    c.capture_loop()
    c.gesture_thread.join(timeout=1)
    assert c.adapter.commands == [("tap", (160, 512))]
    assert c.status()["autoplay_active"] and not c.armed
