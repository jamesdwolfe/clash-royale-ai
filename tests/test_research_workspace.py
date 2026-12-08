import asyncio
from unittest.mock import Mock

import pytest

from royale.console_service import ConsoleService
from royale.terminal import OracleTerminal, preview_cells


@pytest.mark.parametrize("size", [(160, 46), (120, 40), (88, 25), (56, 30)])
def test_two_columns_use_available_width_without_simulator(size):
    async def scenario():
        app = OracleTerminal(poll=False, preview=True)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            left, right = [app.query_one(x) for x in ("#monitor", "#preview")]
            assert not list(app.query("#simulator"))
            assert left.region.right == right.region.x
            assert right.region.right <= size[0]
            assert left.region.height > 0 and right.display
            width, _ = preview_cells(900, 1600, size[0] - 32, size[1] - 2)
            assert right.region.width == width + 2
            assert left.region.width == size[0] - right.region.width - 2
            app.service.controller.armed = True
            await pilot.press("escape")
            assert not app.service.controller.armed
            await pilot.press("v")
            await pilot.pause()
            assert not right.display and left.region.width == size[0] - 2
            await pilot.press("v")
            await pilot.pause()
            assert right.display and left.region.right == right.region.x
    asyncio.run(scenario())


def test_sim_training_is_separate_and_cannot_race_pending_autoplay():
    jobs = Mock()
    jobs.processes = {}
    service = ConsoleService(jobs=jobs)
    service.execute("sim-train 4 2 42 cpu")
    kind, config = jobs.launch.call_args.args
    assert kind == "train-board" and config["games"] == 4
    service.controller.arm_request = {"pending": True}
    with pytest.raises(ValueError, match="Disarm"):
        service.execute("sim-train 4 2 42 cpu")


def test_general_training_does_not_silently_choose_newer_focused_corpus():
    jobs = Mock()
    jobs.processes = {}
    service = ConsoleService(jobs=jobs)
    service.datasets = lambda: [
        {"id": "new-focused", "scope": "all", "counts": {"accepted_battles": 5000}},
        {"id": "broad", "scope": "all", "counts": {"accepted_battles": 458881}}]
    service.execute("train bc 2 42 cpu")
    assert jobs.launch.call_args.args[1]["dataset_id"] == "broad"
