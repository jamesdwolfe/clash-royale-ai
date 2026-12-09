import asyncio
import copy
import json
import time
from unittest.mock import Mock

import numpy as np
import pytest

from royale.board_preview import board_text, reconstruct, render_board
from royale.board_state import Tracker, encode_board
from royale.board_tracking import attach_teams, board_coverage
from royale.detector import ONNXDetector
from royale.emulator import Frame
from royale.learned_vision import UNITS, decode_units
from royale.simulator import Sandbox, VOCABULARY
from royale.spell_targeting import spell_forecast, spell_targets
from royale.terminal import OracleTerminal
from royale.vision import Profile


def profile():
    deck = list(Sandbox().profile.deck)
    return Profile(name="Board inspector fixture", serial="127.0.0.1:16384",
                   width=300, height=600, arena=[(20, 20), (280, 20), (280, 450), (20, 450)],
                   slots=[(5 + i * 73, 490, 65, 65) for i in range(4)],
                   anchor=(80, 70, 40, 40), elixir=(30, 570, 240, 10), cards=deck[:4], deck=deck)


def entity(x=8., y=10., **fields):
    return {"track_id": 1, "tile": [x, y], "card": "knight", "team": "enemy",
            "confidence": .9, "visible": True, "velocity": [0., 2.],
            "bbox": [120, 160, 18, 32],
            "motion_samples": 3, "health_fraction": .6, "position_uncertainty_tiles": .6, **fields}


def observation():
    return {"frame_id": 7, "captured": 100., "battle": True, "entities": [entity()],
            "towers": {"enemy_left": {"hp": 700, "valid": True, "max_hp": None}},
            "input_delay_seconds": .2}


def bar(p, unit, hp=.5, team="enemy"):
    x, y = p.target(*unit["tile"])
    return {"bbox": [x - 12, y - 30, 24, 4], "tile": list(unit["tile"]),
            "team": team, "health_fraction": hp, "confidence": .65}


def test_markers_assign_teams_without_reading_or_retaining_unit_health():
    p = profile()
    units = [entity(x=4, team="unknown"), entity(x=14, team="unknown")]
    bars = [bar(p, units[0], .25), bar(p, units[1], .8, "own")]
    result = attach_teams(units, bars, p)
    assert [e["team"] for e in result] == ["enemy", "own"]
    assert all(e["health_fraction"] is None for e in result)
    assert all("health_source" not in e and "health_association" not in e for e in result)
    assert units[0]["health_fraction"] == .6
    enemy = entity()
    assert attach_teams([enemy], [bar(p, enemy, team="own")], p)[0]["team"] == "enemy"


def test_ambiguous_team_markers_remain_unknown_and_bar_hp_is_ignored():
    p = profile()
    units = [entity(x=8, team="unknown"), entity(x=8.1, team="unknown")]
    result = attach_teams(units, [bar(p, entity(x=8.05))], p)
    assert all(e["health_fraction"] is None for e in result)
    assert all(e["team"] == "unknown" for e in result)
    for hp in (None, float("nan"), -1., 1.1):
        result = attach_teams([units[0]], [bar(p, units[0], hp)], p)
        assert result[0]["health_fraction"] is None
        assert result[0]["team"] == "enemy"


def test_tracker_retains_identity_and_motion_without_health_tracking():
    tracker = Tracker()
    first = tracker.update([entity(health_fraction=None)], 1.)[0]
    assert "health_observed_at" not in first
    current = tracker.update([entity(y=10.2, health_fraction=None)], 1.2)[0]
    assert current["track_id"] == first["track_id"]
    assert current["health_fraction"] is None
    assert "health_observed_at" not in current
    assert current["track_age_seconds"] == pytest.approx(.2)
    assert tracker.update([], 1.4) == []
    lost = tracker.recent_enemy_positions(1.4)
    assert not lost[0]["visible"]


def test_both_detectors_keep_more_than_32_units():
    probabilities = np.zeros((len(UNITS) * 2, 64, 36), np.float32)
    for row in range(8, 24, 2):
        for col in range(4, 28, 2):
            probabilities[2 * UNITS.index("bat"), row, col] = .9
    units = decode_units(probabilities, np.zeros((2, 64, 36)), profile())
    assert len(units) == 96
    detector = object.__new__(ONNXDetector)
    detector.size, detector.threshold, detector.labels = 600, .5, ["knight"]
    detector.net = Mock()
    detector.net.forward.return_value = np.array(
        [[180 + i % 8 * 30, 80 + i // 8 * 50, 8, 10, .9] for i in range(40)], dtype=np.float32)
    units = detector.detect(np.zeros((600, 300, 3), np.uint8), profile(), [])
    assert len(units) == 40
    assert all(e["team"] == "unknown" and e["health_fraction"] is None for e in units)


def test_coverage_reports_capacity_and_unknowns_without_certifying_recall():
    obs = observation()
    obs["entities"] = [entity(health_fraction=None) for _ in range(40)]
    obs["unmatched_healthbars"] = [bar(profile(), entity())]
    coverage = board_coverage(obs)
    assert coverage["visible_units"] == 40
    assert coverage["unit_health_tracking"] == "disabled"
    assert "health_known_units" not in coverage
    assert coverage["board_encoder_omitted"] == 8
    assert coverage["tower_hp_known"] == 1
    assert "unmatched_healthbars" not in coverage
    assert not any("readable health" in warning or "bars unassociated" in warning
                   for warning in coverage["warnings"])
    assert not coverage["all_units_verified"]
    assert coverage["projectile_tracking"] == "unavailable"
    json.dumps(coverage, allow_nan=False)


def test_health_position_and_velocity_reach_existing_board_encoder():
    env = Sandbox()
    obs = env.observe()
    obs["entities"] = [entity(x=4., y=20.)]
    before = encode_board(obs, env.profile, VOCABULARY)
    obs["entities"][0].update(health_fraction=None, tile=[8., 22.], velocity=[1., 0.])
    after = encode_board(obs, env.profile, VOCABULARY)
    assert before["entities"].shape == after["entities"].shape == (32, 10)
    assert before["entities"][0, 3:5] == pytest.approx([.6, 1.])
    assert after["entities"][0, 3:5] == pytest.approx([0., 0.])
    assert after["entities"][0, :2] == pytest.approx([8 / 17, 22 / 31])
    assert after["entities"][0, 5:7] == pytest.approx([.1, 0.])


def test_reconstruction_separates_observed_and_predicted_and_never_fills_health():
    obs = observation()
    obs["entities"][0]["health_fraction"] = None
    original = copy.deepcopy(obs)
    scene = reconstruct(obs, profile(), horizon=1., now=100.2)
    assert scene["entities"][0]["tile"] == [8., 10.]
    assert scene["entities"][0]["projected_tile"] == pytest.approx([8., 12.4])
    assert scene["entities"][0]["health_fraction"] is None
    assert len(scene["towers"]) == 6
    assert next(t for t in scene["towers"] if t["name"] == "own_king")["hp"] is None
    assert obs == original
    json.dumps(scene, allow_nan=False)
    image = render_board(scene)
    assert image.shape == (1020, 1440, 3) and image.dtype == np.uint8


@pytest.mark.parametrize("now", [99.9, 100.6, 105.])
def test_stale_or_future_frames_hide_forecasts_and_decision(now):
    decision = {"frame_id": 7, "card": "fireball", "tile": [8, 14]}
    scene = reconstruct(observation(), profile(), decision, now=now)
    assert not scene["fresh"] and not scene["decision"]
    assert scene["entities"][0]["projected_tile"] is None
    assert scene["spell_forecast"] is None


def test_misaligned_decision_and_unmeasured_motion_are_not_projected():
    obs = observation()
    obs["entities"][0]["motion_samples"] = 1
    scene = reconstruct(obs, profile(), {"frame_id": 6, "card": "knight", "tile": [8, 20]}, now=100.)
    assert not scene["decision"] and scene["entities"][0]["projected_tile"] is None
    obs["battle"] = False
    assert not reconstruct(obs, profile(), now=100.)["fresh"]
    with pytest.raises(ValueError):
        reconstruct(obs, profile(), horizon=4., now=100.)


def test_spell_preview_uses_actual_targeting_horizon_and_coverage():
    p, obs = profile(), observation()
    timed = {**obs, "live_spell_timing": True, "observation_age_seconds": .2}
    forecast = spell_forecast(timed, p, "fireball", [8, 15])
    matches = spell_targets(obs["entities"], [15 * 18 + 8], radius=2.5,
                            delay=forecast["frame_to_impact_seconds"], minimum_targets=1, observation=timed)
    assert forecast["hit_track_ids"] == [e["track_id"] for _, group in matches for e in group] == [1]
    decision = {"frame_id": 7, "card": "fireball", "tile": [8, 15], "spell_forecast": forecast}
    scene = reconstruct(obs, p, decision, now=100.3)
    assert scene["spell_forecast"] == forecast
    assert scene["entities"][0]["impact_tile"][1] == pytest.approx(
        10 + 2 * forecast["frame_to_impact_seconds"])
    assert not forecast["damage_simulated"]


@pytest.mark.parametrize("size", [(36, 32), (48, 42), (10, 8), (1, 1), (0, 0)])
def test_inline_board_fits_cells_without_mutating_evidence(size):
    scene = reconstruct(observation(), profile(), now=100.)
    original = copy.deepcopy(scene)
    text = board_text(scene, *size).plain
    lines = text.splitlines()
    assert len(lines) <= size[1]
    assert all(len(line) <= size[0] for line in lines)
    assert scene == original
    if size == (36, 32):
        assert "KN" in text and "700" in text and "?" in text
        assert "INPUT COVERAGE" not in text


@pytest.mark.parametrize("hp", [None, 0., .5, 1.])
def test_board_shows_only_tower_health_even_for_old_recordings(hp):
    obs = observation()
    obs["entities"][0]["health_fraction"] = hp
    obs["unmatched_healthbars"] = [bar(profile(), entity())]
    scene = reconstruct(obs, profile(), now=100.)
    text = board_text(scene, 36, 32).plain
    assert "KN" in text and "700" in text
    assert text.count("?") == 5  # Five unread towers; no question mark under the unit.
    assert "=" not in text
    assert "unmatched_healthbars" not in scene


def test_board_inspector_key_and_cli_never_request_game_inputs(monkeypatch):
    from royale import cli
    launch = Mock()
    monkeypatch.setattr("royale.terminal.run_terminal", launch)
    cli.main(["monitor", "--board-preview", "--dry-run"])
    assert launch.call_args.kwargs["board_preview"] is True
    assert launch.call_args.kwargs["automatic"] is False

    async def scenario():
        app = OracleTerminal(poll=False, preview=True)
        app.native_preview = Mock(active=False)
        app.dispatch = Mock()
        async with app.run_test(size=(100, 35)) as pilot:
            assert not app.query_one("#board").display
            await pilot.press("g")
            assert app.query_one("#board").display
            app.native_preview.start.assert_not_called()
            app.dispatch.assert_not_called()
            assert not app.service.controller.armed
            await pilot.press("g")
            assert not app.query_one("#board").display
            await pilot.press("escape")
            assert not app.service.controller.armed
    asyncio.run(scenario())


@pytest.mark.parametrize("size", [(48, 30), (88, 25), (120, 40), (160, 46)])
def test_board_is_between_log_and_mumu_and_resizes_without_overlap(size):
    async def scenario():
        app = OracleTerminal(poll=False, preview=True, board_preview=True)
        app.native_preview = Mock(active=False)
        async with app.run_test(size=size) as pilot:
            controller = app.service.controller
            controller.profile = profile()
            controller.frame = Frame(7, time.monotonic(), np.zeros((600, 300, 3), np.uint8))
            controller.observation = {**observation(), "captured": controller.frame.captured}
            original = copy.deepcopy(controller.observation)
            for dimensions in (size, (100, 32), size):
                await pilot.resize_terminal(*dimensions)
                app._last_preview_at = 0
                app.render_preview()
                await pilot.pause()
                monitor, board, preview = (app.query_one(selector) for selector in
                                           ("#monitor", "#board", "#preview"))
                assert board.display and preview.display
                assert monitor.region.right == board.region.x
                assert board.region.right == preview.region.x
                assert preview.region.right <= dimensions[0]
                assert monitor.size.width >= 28
                assert app.query_one("#keys").region.bottom <= dimensions[1]
            app.native_preview.start.assert_not_called()
            assert controller.observation == original
            assert "KN" in list(board.content.renderables)[1].plain
            assert "Unit HP" not in board.tooltip
            assert "tower HP" in board.tooltip
            await pilot.press("colon")
            await pilot.pause()
            assert board.region.bottom <= app.query_one("#command").region.y
            await pilot.press("escape")
            assert not controller.armed
    asyncio.run(scenario())


def test_inline_board_clears_old_units_on_unaligned_frames_and_marks_stale():
    async def scenario():
        app = OracleTerminal(poll=False, board_preview=True)
        async with app.run_test(size=(120, 40)) as pilot:
            c = app.service.controller
            c.profile = profile()
            c.frame = Frame(7, time.monotonic() - 2., np.zeros((600, 300, 3), np.uint8))
            c.observation = {**observation(), "captured": c.frame.captured}
            await pilot.pause()
            app._last_preview_at = 0
            app.render_preview()
            board = app.query_one("#board")
            assert list(board.content.renderables)[0].plain == "BOARD STALE"
            c.frame = Frame(8, time.monotonic(), c.frame.image)
            app._last_preview_at = 0
            app.render_preview()
            assert list(board.content.renderables)[0].plain == "BOARD WAIT"
            assert "KN" not in list(board.content.renderables)[1].plain
    asyncio.run(scenario())
