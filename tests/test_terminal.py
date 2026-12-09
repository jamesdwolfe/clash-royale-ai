import asyncio
import sys
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest
from rich.console import Console
from textual.widgets import Input, RichLog, Static

from royale import cli, store
from royale.calibration import profile_from_points
from royale.console_service import ConsoleService, compact_event, parse_command
from royale.contracts import DECK
from royale.emulator import Controller
from royale.terminal import (Form, OracleTerminal, Picker, elixir_line, frame_text, latency_view,
                             preview_cells, training_progress)


def test_terminal_is_default_cli(monkeypatch):
    import royale.terminal
    launch = Mock()
    monkeypatch.setattr(royale.terminal, "run_terminal", launch)
    cli.main([])
    launch.assert_called_once_with(serial=None, model="latest", profile=None, preview=False)
    launch.reset_mock()
    cli.main(["monitor", "--serial", "127.0.0.1:16384", "--preview"])
    assert launch.call_args.kwargs["preview"] is True
    assert launch.call_args.kwargs["serial"] == "127.0.0.1:16384"


def test_web_server_is_not_a_cli_mode():
    with pytest.raises(SystemExit):
        cli.main(["serve"])


def test_windows_paths_and_quoted_commands():
    assert parse_command('profile "C:\\Data\\My Profile.json"') == ["profile", "C:\\Data\\My Profile.json"]
    assert parse_command('arm "isolated test environment permits automation"') == [
        "arm", "isolated test environment permits automation"]


def test_unknown_elixir_is_not_faked():
    assert "UNKNOWN" in elixir_line("ENEMY", None).plain
    assert "9.5 / 10" in elixir_line("BOT", 9.5).plain
    assert "UNKNOWN" in elixir_line("BOT", float("nan")).plain


def test_result_screen_label_without_removed_practice_shortcut():
    async def scenario():
        app = OracleTerminal(poll=False)
        async with app.run_test(size=(120, 40)) as pilot:
            app.service.controller.observation = {
                "battle": False, "screen": "result",
                "reason": "Match finished."}
            app.render_telemetry(app.service.controller.status())
            assert "MATCH FINISHED" in app.query_one("#identity", Static).content.plain
            assert "Match finished." in app.query_one("#decision", Static).content.plain
            app.dispatch = Mock()
            await pilot.press("p")
            app.dispatch.assert_not_called()
            assert not app.service.controller.armed
    asyncio.run(scenario())


def test_latency_line_only_shows_measured_timings():
    assert latency_view({}).plain == "CAP ?ms  VISION ?ms"
    assert latency_view({"observation": {"capture_ms": 175.2, "perception_ms": 42.1}}).plain == (
        "CAP 175ms  VISION 42ms")


def test_clean_monitor_keeps_action_and_error_without_decorative_panels():
    async def scenario():
        app = OracleTerminal(poll=False, preview=True)
        async with app.run_test(size=(88, 25)) as pilot:
            status = app.service.controller.status()
            status.update(decision={"action": "giant [7, 20]", "reason": "Build a push"},
                          observation={"battle": True, "elixir": 5})
            app.render_telemetry(status)
            await pilot.pause()
            assert not list(app.query("#policy"))
            assert not list(app.query("#simulator"))
            assert app.query_one("#meters").region.height == 1
            assert "FOE" not in app.query_one("#meters", Static).content.plain
            assert "giant [7, 20]" in app.query_one("#decision", Static).content.plain
            assert "Build a push" in app.query_one("#decision", Static).content.plain
            assert app.query_one("#events").region.height >= 10
            assert not app.query_one("#training").display
            status["error"] = "Capture timed out; inputs off"
            app.render_telemetry(status)
            assert status["error"] in app.query_one("#decision", Static).content.plain
    asyncio.run(scenario())


def test_training_status_only_uses_space_when_work_is_active():
    async def scenario():
        app = OracleTerminal(poll=False)
        async with app.run_test(size=(88, 25)) as pilot:
            snapshot = {"controller": app.service.controller.status(), "jobs": [], "events": []}
            app.render_snapshot(snapshot)
            await pilot.pause()
            idle_log_height = app.query_one("#events").region.height
            assert not app.query_one("#training").display
            snapshot["jobs"] = [{"kind": "train-all", "status": "running",
                                 "progress": {"fraction": .5}}]
            app.render_snapshot(snapshot)
            await pilot.pause()
            assert app.query_one("#training").display
            assert "train-all 50%" in app.query_one("#training", Static).content.plain
            assert app.query_one("#events").region.height == idle_log_height - 2
            assert app.query_one("#training").region.bottom <= app.query_one("#keys").region.y
            snapshot["jobs"][0]["status"] = "completed"
            app.render_snapshot(snapshot)
            await pilot.pause()
            assert not app.query_one("#training").display
            assert app.query_one("#events").region.height == idle_log_height
            snapshot["runs"] = [{"status": "running", "scope": "all",
                                 "config": {"algorithm": "bc"}, "step": 12}]
            app.render_snapshot(snapshot)
            assert app.query_one("#training").display
            assert "all/bc step=12" in app.query_one("#training", Static).content.plain
    asyncio.run(scenario())


@pytest.mark.parametrize("metadata,label", [
    ({"config": {"algorithm": "bc"}}, "bc"),
    ({"schema": "all-deck-causal-transformer-v1", "config": {"layers": 4}}, "transformer"),
    ({"config": {"architecture": "board-gru"}}, "board-gru"),
    ({"schema": "future-policy", "config": {}}, "future-policy"),
    ({"config": None}, "training"),
    ({}, "training"),
])
def test_training_labels_support_different_run_schemas(metadata, label):
    assert training_progress({"scope": "all", "step": 90000, **metadata}) == f"all/{label} step=90000"


def test_transformer_training_refresh_keeps_events_and_previews_working():
    async def scenario():
        app = OracleTerminal(poll=False, board_preview=True, preview=True)
        async with app.run_test(size=(120, 40)):
            snapshot = {"controller": app.service.controller.status(), "jobs": [],
                        "runs": [{"scope": "all", "status": "running", "step": 90000,
                                  "schema": "all-deck-causal-transformer-v1",
                                  "config": {"hidden": 256, "layers": 4}}],
                        "events": [{"time": app._event_start, "kind": "state", "message": "Still updating"}]}
            app.service.snapshot = Mock(return_value=snapshot)
            app.write = Mock()
            for _ in range(3):
                await app.refresh_state()
            assert "all/transformer step=90000" in app.query_one("#training", Static).content.plain
            app.write.assert_called_once()
            assert "Still updating" in app.write.call_args.args[0]
            assert app.query_one("#board").display and app.query_one("#preview").display
    asyncio.run(scenario())


def test_refresh_errors_are_reported_once_until_recovery():
    async def scenario():
        app = OracleTerminal(poll=False)
        async with app.run_test(size=(88, 25)):
            app.write = Mock()
            app.service.snapshot = Mock(side_effect=ValueError("test refresh failure"))
            await app.refresh_state()
            await app.refresh_state()
            app.write.assert_called_once_with("[error] Refresh failed (ValueError): test refresh failure")
            app.service.snapshot = Mock(return_value={"controller": app.service.controller.status()})
            await app.refresh_state()
            assert app._refresh_error is None
            app.service.snapshot = Mock(side_effect=ValueError("test refresh failure"))
            await app.refresh_state()
            assert app.write.call_count == 2
    asyncio.run(scenario())


def test_preview_is_bounded_real_pixel_render():
    image = np.zeros((640, 360, 3), np.uint8)
    rendered = frame_text(image, 30, 25)
    console = Console(record=True, width=30)
    console.print(rendered)
    lines = console.export_text().splitlines()
    assert len(lines) <= 25
    assert max(len(line) for line in lines) <= 30


@pytest.mark.parametrize("mask", [1, 3, 5, 7, 9, 11, 13])
def test_quadrant_render_preserves_two_color_subcell_edges(mask):
    image = np.zeros((2, 2, 3), np.uint8)
    for bit in range(4):
        image[bit // 2, bit % 2] = [0, 0, 255] if mask & (1 << bit) else [255, 0, 0]
    line = list(frame_text(image, 1, 1).renderables)[0]
    glyphs = {1: "\u2598", 3: "\u2580", 5: "\u258c", 7: "\u259b",
              9: "\u259a", 11: "\u259c", 13: "\u2599"}
    assert line.plain == glyphs[mask]
    style = line.spans[0].style
    assert style.color.triplet == (255, 0, 0)
    assert style.bgcolor.triplet == (0, 0, 255)


def test_preview_fitting_preserves_cell_aspect_and_handles_empty_space():
    assert preview_cells(900, 1600, 100, 40) == (45, 40)
    assert preview_cells(900, 1600, 18, 40) == (18, 16)
    assert preview_cells(900, 1600, 0, 40) == (0, 0)
    assert preview_cells(900, 1600, 40, 0) == (0, 0)
    assert frame_text(np.zeros((2, 2, 3), np.uint8), 0, 1).plain == ""


def test_removed_preview_and_practice_keys_are_inert_and_not_advertised():
    async def scenario():
        app = OracleTerminal(poll=False, preview=True)
        app.native_preview = Mock()
        app.native_preview.active = False
        async with app.run_test(size=(120, 40)) as pilot:
            app.dispatch = Mock()
            await pilot.press("n", "p")
            app.native_preview.start.assert_not_called()
            app.dispatch.assert_not_called()
            assert app.query_one("#preview").display
            assert not app.service.controller.armed
            assert not app.service.controller.arm_request
            assert "n full" not in app.query_one("#keys", Static).content.plain
            assert "p practice" not in app.query_one("#keys", Static).content.plain
            from royale.console_service import HELP
            assert not any("n full" in line or "p Training" in line for line in HELP)
    asyncio.run(scenario())


def test_console_stop_invalidates_queued_commands():
    service = ConsoleService()
    previous = service.control_epoch
    service.stop()
    with pytest.raises(ValueError, match="cancelled"):
        service.execute("start", previous)
    assert not service.controller.armed


def test_console_unknown_command_never_executes_shell():
    service = ConsoleService()
    with pytest.raises(ValueError, match="Unknown command"):
        service.execute("powershell Remove-Item anything")
    with pytest.raises(ValueError, match="local"):
        service.execute("connect 10.0.0.1:5555")


def test_console_training_uses_cuda_and_existing_data(prepared):
    jobs = Mock()
    jobs.processes = {}
    service = ConsoleService(jobs=jobs)
    service.execute("train-legacy bc_cql 120 77 cuda:0")
    kind, config = jobs.launch.call_args.args
    assert kind == "train"
    assert config["device"] == "cuda:0" and config["seed"] == 77
    assert config["dataset_id"] == prepared["id"]
    service.controller.armed = True
    with pytest.raises(ValueError, match="Disarm"):
        service.execute("train-legacy")


def test_close_disarms_and_requests_worker_cancellation():
    jobs = Mock()
    jobs.processes = {"train-1": Mock()}
    jobs.processes["train-1"].poll.return_value = None
    service = ConsoleService(jobs=jobs)
    service.controller.armed = True
    service.close()
    assert service.controller.shutdown.is_set()
    assert not service.controller.armed
    jobs.cancel.assert_called_once_with("train-1")
    with pytest.raises(ValueError, match="closing"):
        service.execute("start")


def test_compact_logs_keep_proposed_and_confirmed_separate():
    base = {"kind": "decision", "time": "2026-12-08T10:20:30Z",
            "decision": {"state": "dry_run", "action": "cannon [10, 20]", "frame_id": 5}}
    assert compact_event(base).startswith("[dry]")
    base["decision"]["state"] = "confirmed"
    assert compact_event(base).startswith("[land]")


def test_native_calibration_contract():
    points = [(20, 20), (280, 20), (280, 450), (20, 450)]
    for x in (5, 78, 151, 224):
        points += [(x, 490), (x + 65, 555)]
    points += [(80, 70), (120, 110), (30, 570), (270, 580)]
    profile = profile_from_points(points, 300, 600, "127.0.0.1:16384", list(DECK[:4]))
    assert profile.geometry_reviewed
    assert profile.slots[0] == (5, 490, 65, 65)
    with pytest.raises(ValueError):
        profile_from_points([], 300, 600, "127.0.0.1:16384", list(DECK[:4]))


@pytest.mark.parametrize("size", [(80, 32), (56, 30), (120, 40)])
def test_terminal_render_and_keyboard_safety(size):
    async def scenario():
        app = OracleTerminal(poll=False, preview_mode="terminal")
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            assert app.query_one("#identity").region.height == 3
            assert app.query_one("#events").region.height >= 3
            assert app.query_one("#keys").region.bottom <= size[1]
            await pilot.press("c")
            await pilot.pause()
            assert isinstance(app.screen, Form)
            app.service.controller.armed = True
            await pilot.press("escape")
            await pilot.pause()
            assert not app.service.controller.armed
            assert not isinstance(app.screen, Form)
            await pilot.press("colon")
            await pilot.pause()
            command = app.query_one("#command", Input)
            assert command.display
            await pilot.press("q")
            assert command.value == "q" and not app.service.closed
            command.value = "devices"
            await pilot.press("escape")
            assert not command.display and not command.value
            await pilot.press("v")
            assert app.query_one("#preview").display
            await pilot.press("v")
            assert not app.query_one("#preview").display
            await pilot.press("q")
        assert app.service.closed
    asyncio.run(scenario())


def test_terminal_command_input_and_train_form(prepared):
    async def scenario():
        jobs = Mock()
        jobs.processes = {}
        service = ConsoleService(jobs=jobs)
        service.datasets = lambda: [{"id": prepared["id"], "scope": "all"}]
        app = OracleTerminal(service=service, poll=False)
        async with app.run_test(size=(90, 36)) as pilot:
            await pilot.press("t")
            await pilot.pause()
            assert isinstance(app.screen, Form)
            await pilot.click("#form-submit")
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert jobs.launch.call_args.args[0] == "train-all"
            assert jobs.launch.call_args.args[1]["device"] == "cuda:0"
            await pilot.press("colon")
            app.query_one("#command", Input).value = "stop"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            assert not service.controller.armed
            assert not app.query_one("#command", Input).display
    asyncio.run(scenario())


@pytest.mark.parametrize("size", [(48, 30), (56, 30), (88, 25), (120, 40)])
def test_model_and_training_options_are_visible_and_open_working_dialogs(size):
    async def scenario():
        service = ConsoleService()
        service.models = lambda: [{"reference": "all/selected/best.pt"}]
        app = OracleTerminal(service=service, poll=False)
        async with app.run_test(size=size) as pilot:
            keys = app.query_one("#keys", Static).content.plain
            assert "m model" in keys and "t train" in keys
            assert "esc STOP" in keys and len(keys) <= size[0]
            await pilot.press("m")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert isinstance(app.screen, Picker)
            app.dispatch = Mock()
            await pilot.press("enter")
            app.dispatch.assert_called_once_with("model all/selected/best.pt")
            await pilot.press("t")
            await pilot.pause()
            assert isinstance(app.screen, Form)
            assert app.screen.submit_label == "Train"
            assert "Pause automatic play" in app.screen.notice
            assert app.screen.query_one("#field-device", Input).value == "cuda:0"
            await pilot.press("escape")
            assert not isinstance(app.screen, Form)
            assert not service.controller.armed
    asyncio.run(scenario())


def test_refresh_while_modal_is_open():
    async def scenario():
        app = OracleTerminal(poll=False)
        async with app.run_test(size=(80, 32)) as pilot:
            await pilot.press("t")
            snapshot = {"controller": app.service.controller.status(), "diagnostics": {},
                        "jobs": [], "events": [], "datasets": []}
            app.render_snapshot(snapshot)
            assert isinstance(app.screen, Form)
            await pilot.press("escape")
    asyncio.run(scenario())


def test_terminal_command_runs_real_training_worker(prepared):
    service = ConsoleService()
    service.execute("train-legacy bc 3 42 cpu")
    job_id, process = next(iter(service.jobs.processes.items()))
    assert process.wait(timeout=45) == 0
    status = store.read_json(store.WORKSPACE / "jobs" / job_id / "status.json")
    assert status["status"] == "completed", status.get("error")
    run = store.read_json(store.WORKSPACE / "runs" / status["result"] / "run.json")
    assert run["step"] == 3 and run["config"]["device"] == "cpu"
    assert (store.WORKSPACE / "runs" / run["id"] / "best.pt").exists()
    service.close()
