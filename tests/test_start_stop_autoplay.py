import asyncio
from unittest.mock import Mock

import pytest
from textual.screen import ModalScreen

from royale import store
from royale.console_service import ConsoleService
from royale.terminal import OracleTerminal
from test_autoplay import ready, next_frame, PERMISSION


def permitted_service():
    c = ready()
    c.stop()
    store.atomic_json(store.WORKSPACE / "operator_authorization.json",
                      {"operator_confirmed": True, "instance": 0, "serial": c.adapter.serial,
                       "declaration": PERMISSION, "auto_arm": False})
    return ConsoleService(controller=c)


def test_start_enables_auto_without_separate_opt_in_or_popup():
    service = permitted_service()
    c = service.controller
    service.execute("start")
    assert c.status()["autoplay_active"] and not c.armed
    next_frame(c, 2)
    c._autoplay_when_ready()
    assert c.armed
    service.stop()
    next_frame(c, 3)
    c._autoplay_when_ready()
    assert not c.armed and not c.status()["autoplay_active"]
    service.execute("start")
    c._autoplay_when_ready()
    assert c.armed


def test_start_stays_enabled_in_lobby_but_does_not_send_inputs():
    service = permitted_service()
    c = service.controller
    c.observation.update(battle=False, valid=False, screen="lobby")
    service.execute("start")
    c._autoplay_when_ready()
    assert c.status()["autoplay_active"] and not c.armed and not c.adapter.commands


def test_start_does_not_transfer_permission_to_another_instance():
    service = permitted_service()
    c = service.controller
    service.execute("start")
    c.stop()
    c.adapter.instance = {**c.adapter.instance, "index": 1}
    with pytest.raises(ValueError, match="permission"):
        service.execute("start")
    assert not c.armed and not c.status()["autoplay_active"]


def test_start_without_permission_fails_closed_without_dry_run_fallback():
    c = ready()
    c.stop()
    with pytest.raises(ValueError, match="permission"):
        ConsoleService(controller=c).execute("start")
    assert not c.running and not c.armed


@pytest.mark.parametrize("width", [56, 90, 140])
def test_a_key_and_autoplay_popup_are_removed(width):
    async def scenario():
        service = permitted_service()
        app = OracleTerminal(service=service, poll=False)
        async with app.run_test(size=(width, 40)) as pilot:
            app.dispatch = Mock()
            await pilot.press("a")
            await pilot.pause()
            assert not isinstance(app.screen, ModalScreen)
            app.dispatch.assert_not_called()
            assert "a play" not in app.query_one("#keys").content.plain
            assert "a autoplay" not in app.query_one("#keys").content.plain
            await pilot.press("space")
            app.dispatch.assert_called_once_with("start")
        assert service.closed
    asyncio.run(scenario())


def test_stop_during_bootstrap_cannot_be_overridden_by_automatic_start():
    async def scenario():
        service = permitted_service()
        app = OracleTerminal(service=service, poll=False, serial="0", model="latest",
                             profile="test", auto_start=True)
        commands = []
        async def execute(command, epoch):
            commands.append(command)
            if command.startswith("model "):
                service.stop()
            return True
        app.execute = execute
        await app.bootstrap()
        assert commands == ["connect 0", "model latest"]
        assert not service.controller.status()["autoplay_active"]
        service.close()
    asyncio.run(scenario())


def test_explicit_bootstrap_dry_run_remains_a_separate_diagnostic_override():
    async def scenario():
        service = permitted_service()
        app = OracleTerminal(service=service, poll=False, auto_start=True, automatic=False)
        commands = []
        async def execute(command, epoch):
            commands.append(command)
            return True
        app.execute = execute
        await app.bootstrap()
        assert commands == ["dry-run"]
        service.close()
    asyncio.run(scenario())
