from types import SimpleNamespace
from unittest.mock import Mock
import time

import cv2
import numpy as np
import pytest

from royale import store
from royale.contracts import DECK
from royale.emulator import Controller, Frame
from royale.outcomes import ResultReader, classify_result


def line(text, y, score=.99):
    return [[[300, y], [550, y], [550, y + 40], [300, y + 40]], text, score]


@pytest.mark.parametrize("word,y,expected", [("Winner!", 160, "loss"),
                                          ("Winner!", 750, "win"), ("Winner!", 625, "win"),
                                          ("Draw!", 700, "draw")])
def test_result_requires_explicit_label_versus_and_bottom_ok(word, y, expected):
    lines = [line(word, y), line("VS", 580), line("OK", 1430)]
    assert classify_result(lines, (1600, 900, 3))["outcome"] == expected
    assert classify_result(lines[:-1], (1600, 900, 3)) is None
    assert classify_result([line(word, y, .6), *lines[1:]], (1600, 900, 3)) is None
    assert classify_result([lines[0], line("VS", 580), line("OK", 900)], (1600, 900, 3)) is None


def test_ambiguous_result_is_unknown_not_a_loss():
    lines = [line("Winner!", 160), line("Winner!", 750), line("VS", 580), line("OK", 1430)]
    assert classify_result(lines, (1600, 900, 3)) is None
    assert classify_result([], (1600, 900, 3)) is None
    assert classify_result([line("Winner!", 600), line("VS", 580), line("OK", 1430)],
                           (1600, 900, 3)) is None


def test_ocr_string_confidences_are_parsed_without_accepting_low_scores():
    result = classify_result([line("Winner!", 750, "0.99"), line("VS", 580, "0.99"),
                              line("OK", 1430, "0.99")], (1600, 900, 3))
    assert result["outcome"] == "win"


def test_result_templates_follow_winner_position_not_calibration_outcome(tmp_path):
    rng = np.random.default_rng(29)
    patches = {"winner": rng.integers(0, 255, (30, 80, 3), np.uint8),
               "versus": rng.integers(0, 255, (20, 40, 3), np.uint8),
               "ok": rng.integers(0, 255, (40, 60, 3), np.uint8)}
    manifest = {"label_kind": "visually_reviewed_result_layout", "reference_size": [300, 600],
                "provenance": "synthetic unit test, not gameplay evidence"}
    for name, patch in patches.items():
        path = tmp_path / (name + ".png")
        cv2.imwrite(str(path), patch)
        manifest[name] = {"image": path.name, "sha256": store.sha256(path)}
    manifest["winner"]["search"] = [50, 40, 200, 400]
    manifest["versus"]["search"] = [80, 220, 140, 80]
    manifest["ok"]["region"] = [100, 530, 60, 40]
    store.atomic_json(tmp_path / "result-templates.json", manifest)
    reader = ResultReader(tmp_path)
    for y, outcome in ((60, "loss"), (350, "win"), (271, "win")):
        image = np.zeros((600, 300, 3), np.uint8)
        image[y:y + 30, 100:180] = patches["winner"]
        image[250:270, 110:150] = patches["versus"]
        image[530:570, 100:160] = patches["ok"]
        assert reader.read(image)["outcome"] == outcome
    assert reader.read(np.zeros_like(image)) is None


def ready(tmp_path):
    c = Controller(SimpleNamespace(serial="127.0.0.1:16384"))
    c.model = SimpleNamespace()
    c.profile = SimpleNamespace(deck=list(DECK))
    c.profile_dir = tmp_path
    c.frame = Frame(1, 1., np.zeros((600, 300, 3), np.uint8))
    store.atomic_json(tmp_path / "practice-navigation.json", {"synthetic_test": True})
    c.start()
    c.running = False
    c.last_error = "Battle screen not recognized; disarmed"
    c.state = "fault"
    c.result_reader = SimpleNamespace(read=Mock(return_value={"outcome": "win", "score": .99}))
    return c


def test_result_needs_two_distinct_frames_and_retains_stop_reason(tmp_path):
    c = ready(tmp_path)
    c.confirmed = 3
    c.observe_result(c.frame, {"battle": False})
    assert c.match_result is None
    c.last_result_check = 0
    c.observe_result(c.frame, {"battle": False})
    assert c.match_result is None
    c.last_result_check = 0
    c.observe_result(Frame(2, 2., c.frame.image), {"battle": False})
    assert c.state == "finished" and not c.armed and not c.running
    assert c.match_result["outcome"] == "win" and c.match_result["confirmed_actions"] == 3
    assert c.match_result["input_stop_reason"] == "Battle screen not recognized; disarmed"
    assert c.match_result["win_rate"] is None
    session = store.read_json(store.WORKSPACE / "sessions" / c.session_id / "session.json")
    assert session["outcome"] == "win"


def test_stop_during_result_read_discards_inflight_result(tmp_path):
    c = ready(tmp_path)
    c.result_reader.read.side_effect = lambda image: (c.stop(), {"outcome": "win"})[1]
    c.observe_result(c.frame, {"battle": False})
    assert c.match_result is None and c.result_candidate is None


def test_result_watch_survives_long_animation_but_is_time_bounded(tmp_path):
    c = ready(tmp_path)
    c.result_attempts = 12
    c.observe_result(c.frame, {"battle": False})
    assert c.result_reader.read.call_count == 1
    c.result_watch_started = time.monotonic() - 61
    c.last_result_check = 0
    c.observe_result(Frame(2, 2., c.frame.image), {"battle": False})
    assert c.result_reader.read.call_count == 1 and c.match_result is None
    c.observe_result(Frame(3, 3., c.frame.image), {"battle": True})
    assert c.result_watch_started is None
    c.observe_result(Frame(4, 4., c.frame.image), {"battle": False})
    assert c.result_reader.read.call_count == 2 and c.match_result is None


def test_preview_recovery_cannot_erase_trial_interruption(tmp_path):
    c = ready(tmp_path)
    c.running = True
    c.fault("Capture failed; inputs off")
    c.state, c.last_error = "ready", None
    c.observe_result(c.frame, {"battle": False})
    c.last_result_check = 0
    c.observe_result(Frame(2, 2., c.frame.image), {"battle": False})
    assert c.match_result["input_stop_reason"] == "Capture failed; inputs off"
    assert c.match_result["input_faults"][0]["reason"] == "Capture failed; inputs off"
