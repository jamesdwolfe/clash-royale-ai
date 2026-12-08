import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from royale import cli, store
from royale.practice import PracticeNavigator
from royale.terminal import OracleTerminal


def controller():
    process = Mock(returncode=0)
    process.communicate.return_value = (b"", b"")
    adapter = SimpleNamespace(capture=Mock(return_value=np.zeros((600, 300, 3), np.uint8)),
                              dispatch_tap=Mock(return_value=process))
    return SimpleNamespace(adapter=adapter, lock=threading.RLock(), generation=0, log=Mock())


def test_practice_navigation_sends_only_one_gesture_per_observed_transition():
    nav = object.__new__(PracticeNavigator)
    nav.screen = Mock(side_effect=[("lobby", (30, 30)), ("lobby", (30, 30)),
                                   ("practice_menu", (40, 40)),
                                   ("training_confirm", (50, 50)), ("battle", None)])
    c = controller()
    nav.run(c, 0)
    assert [call.args[0] for call in c.adapter.dispatch_tap.call_args_list] == [
        (30, 30), (40, 40), (50, 50)]


def test_practice_unknown_screen_never_dispatches():
    nav = object.__new__(PracticeNavigator)
    nav.screen = Mock(return_value=("unknown", None))
    c = controller()
    with pytest.raises(ValueError, match="unknown screens"):
        nav.run(c, 0, timeout=.001)
    c.adapter.dispatch_tap.assert_not_called()


def test_stop_between_capture_and_practice_dispatch_wins():
    nav = object.__new__(PracticeNavigator)
    c = controller()
    def changed(image):
        c.generation += 1
        return "lobby", (30, 30)
    nav.screen = changed
    with pytest.raises(ValueError, match="cancelled"):
        nav.run(c, 0)
    c.adapter.dispatch_tap.assert_not_called()


def test_failed_practice_gesture_is_not_retried():
    nav = object.__new__(PracticeNavigator)
    nav.screen = Mock(return_value=("lobby", (30, 30)))
    c = controller()
    c.adapter.dispatch_tap.return_value.returncode = 1
    with pytest.raises(ValueError, match="no retry"):
        nav.run(c, 0)
    assert c.adapter.dispatch_tap.call_count == 1


def test_practice_template_rejects_dimmed_or_modified_buttons(tmp_path):
    template = np.random.default_rng(4).integers(30, 255, (40, 60, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "lobby.png"), template)
    store.atomic_json(tmp_path / "practice-navigation.json", {
        "scope": "one_builtin_training_match", "buttons": [
            {"state": "lobby", "region": [20, 20, 60, 40], "target": [30, 30],
             "template": "lobby.png", "sha256": store.sha256(tmp_path / "lobby.png")}]})
    profile = SimpleNamespace(width=300, height=600, anchor=(10, 100, 40, 20))
    nav = PracticeNavigator(tmp_path, profile)
    image = np.zeros((600, 300, 3), np.uint8)
    image[20:60, 20:80] = template
    assert nav.screen(image) == ("lobby", (30, 30))
    image[20:60, 20:80] //= 2
    assert nav.screen(image) == ("unknown", None)
    cv2.imwrite(str(tmp_path / "lobby.png"), template // 2)
    with pytest.raises(ValueError, match="integrity"):
        PracticeNavigator(tmp_path, profile)


def test_practice_startup_stops_if_navigation_fails():
    async def scenario():
        app = OracleTerminal(poll=False, serial="0", model="selected",
                             profile="starter", auto_start=True, auto_play=True, practice=True)
        calls = []
        async def execute(command, epoch):
            calls.append(command)
            return command != "practice"
        app.execute = execute
        await app.bootstrap()
        assert calls == ["connect 0", "model selected", "profile starter", "practice"]
        app.service.close()
    asyncio.run(scenario())


def test_practice_requires_explicit_autoplay_on_cli():
    with pytest.raises(SystemExit):
        cli.main(["monitor", "--practice"])
