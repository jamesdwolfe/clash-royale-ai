import asyncio
import os
from pathlib import Path
import time
from unittest.mock import Mock

import numpy as np
import pytest
from textual import events
from textual.geometry import Size

from royale.emulator import Frame
from royale.terminal import OracleTerminal, preview_cells, windows_viewport


@pytest.mark.skipif(os.name != "nt", reason="Windows console API")
def test_viewport_ignores_inherited_environment_dimensions(monkeypatch):
    monkeypatch.setenv("COLUMNS", "160")
    monkeypatch.setenv("LINES", "9000")
    monkeypatch.setattr(os, "get_terminal_size", Mock(return_value=os.terminal_size((120, 32))))
    assert windows_viewport() == Size(120, 32)
    monkeypatch.setattr(os, "get_terminal_size", Mock(side_effect=OSError("redirected")))
    assert windows_viewport() is None
    monkeypatch.setattr(os, "get_terminal_size", Mock(return_value=os.terminal_size((0, 0))))
    assert windows_viewport() is None


def test_buffer_resize_cannot_expand_canvas_beyond_native_viewport(monkeypatch):
    async def scenario():
        app = OracleTerminal(poll=False, preview=True)
        async with app.run_test(size=(120, 32)) as pilot:
            await pilot.pause()
            monkeypatch.setattr(app, "_native_viewport", lambda: Size(120, 32))
            await app._on_resize(events.Resize(Size(160, 9000), Size(160, 9000)))
            await pilot.pause()
            assert app.size == Size(120, 32)
            assert app.query_one("#preview").region.right <= 120
            assert app.query_one("#keys").region.bottom <= 32
            monkeypatch.setattr(app, "_native_viewport", lambda: Size(100, 30))
            app.fast_refresh()
            await pilot.pause()
            assert app.size == Size(100, 30)
            assert app.query_one("#preview").region.right <= 100
    asyncio.run(scenario())


def test_repeated_resize_and_preview_toggle_keep_frame_in_right_column():
    async def scenario():
        app = OracleTerminal(poll=False, preview=True)
        async with app.run_test(size=(160, 46)) as pilot:
            for index, size in enumerate(((120, 30), (88, 25), (90, 28), (160, 46), (100, 32))):
                await pilot.resize_terminal(*size)
                app.service.controller.frame = Frame(
                    index + 1, time.monotonic(), np.full((1600, 900, 3), [40, 80, 160], np.uint8))
                app._last_preview_at = 0
                app.render_preview()
                app.write("[sim] A deliberately long log entry stays in the analysis pane " * 3)
                await pilot.pause()
                preview = app.query_one("#preview")
                assert preview.region.right <= size[0]
                assert not list(app.query("#simulator"))
                assert preview.region.x >= app.query_one("#monitor").region.right
                assert preview.content_size.width < size[0] // 2
                assert not app.query_one("#training").display
                assert app.query_one("#events").region.bottom <= app.query_one("#keys").region.y
                await pilot.press("v")
                await pilot.press("v")
                await pilot.press("escape")
                assert not app.service.controller.armed
    asyncio.run(scenario())


def test_research_launcher_does_not_force_console_dimensions():
    script = (Path(__file__).parents[1] / "start-research.ps1").read_text()
    assert ".BufferSize =" not in script and ".WindowSize =" not in script


def test_preview_sizing_does_not_persist_zero_size_startup_layout(monkeypatch):
    async def scenario():
        app = OracleTerminal(poll=False, preview=True)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            container, preview = app.query_one("#columns"), app.query_one("#preview")
            preview.styles.width = 2
            with monkeypatch.context() as patch:
                patch.setattr(type(container), "content_size", property(lambda self: Size(0, 0)))
                app.fit_terminal()
            await pilot.pause()
            width, _ = preview_cells(900, 1600, 120 - 32, 40 - 2)
            assert preview.region.width == width + 2
    asyncio.run(scenario())


def test_preview_column_hugs_frame_and_releases_unused_width():
    async def scenario():
        app = OracleTerminal(poll=False, preview=True)
        async with app.run_test(size=(160, 46)) as pilot:
            app.service.controller.frame = Frame(
                1, time.monotonic(), np.zeros((1600, 900, 3), np.uint8))
            for size in ((160, 46), (120, 30), (88, 25), (80, 60)):
                await pilot.resize_terminal(*size)
                app._last_preview_at = 0
                app.render_preview()
                await pilot.pause()
                preview = app.query_one("#preview")
                width, height = preview_cells(
                    900, 1600, preview.content_size.width, preview.content_size.height - 1)
                assert preview.content_size.width == width
                assert preview.region.right == app.query_one("#columns").content_region.right
                assert app.query_one("#monitor").size.width >= 28
                rendered = list(preview.content.renderables)
                lines = list(rendered[1].renderables)
                assert len(lines) == height
                assert all(len(line.plain) == width for line in lines)
            await pilot.press("colon")
            await pilot.pause()
            assert preview.region.bottom <= app.query_one("#command").region.y
            await pilot.press("escape")
            await pilot.pause()
            assert preview.region.bottom == app.query_one("#keys").region.y
            await pilot.press("v")
            await pilot.pause()
            assert app.query_one("#monitor").region.right == app.query_one("#columns").content_region.right
            await pilot.press("v")
            await pilot.pause()
            assert preview.display
            assert preview.region.right == app.query_one("#columns").content_region.right
    asyncio.run(scenario())
