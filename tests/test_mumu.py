import json
import struct
import subprocess
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from royale import cli, emulator, mumu
from royale.emulator import ADB


def metadata(index=0, port=16384, running=True):
    return {"index": str(index), "name": "Android Device", "is_android_started": running,
            "is_process_started": running, "adb_host_ip": "127.0.0.1",
            "adb_port": port, "error_code": 0}


@pytest.mark.parametrize("shape", ["single", "array", "mapping", "successive"])
def test_manager_output_formats(shape):
    a, b = metadata(), metadata(1, 16416)
    payload = {"single": json.dumps(a), "array": json.dumps([a, b]),
               "mapping": json.dumps({"0": a, "1": b}),
               "successive": json.dumps(a) + "\n" + json.dumps(b)}[shape]
    rows = mumu.parse_instances(payload)
    assert rows[0]["kind"] == "mumu"
    assert rows[0]["serial"] == "127.0.0.1:16384"
    assert rows[0]["status"] == "device"
    assert len(rows) == (1 if shape == "single" else 2)


def test_stopped_and_remote_manager_endpoints_are_not_selectable():
    row = metadata()
    row["is_android_started"] = "false"
    stopped = mumu.parse_instances(json.dumps(row))
    with pytest.raises(ValueError, match="not ready"):
        mumu.select_instance(stopped, "0")
    row["is_android_started"] = True
    row["adb_host_ip"] = "192.168.0.5"
    remote = mumu.parse_instances(json.dumps(row))
    assert remote[0]["serial"] is None
    with pytest.raises(ValueError):
        mumu.select_instance(remote, "0")


def test_multiple_mumu_guests_require_explicit_selection():
    available = mumu.parse_instances(json.dumps([metadata(), metadata(1, 16416)]))
    with pytest.raises(ValueError, match="Select a running"):
        mumu.select_instance(available)
    assert mumu.select_instance(available, "1")["serial"] == "127.0.0.1:16416"
    assert mumu.select_instance(available, "mumu:0")["index"] == 0
    assert mumu.select_instance(available, "127.0.0.1:16384")["index"] == 0


def test_ambiguous_endpoint_metadata_fails_closed():
    with pytest.raises(ValueError, match="same endpoint"):
        mumu.parse_instances(json.dumps([metadata(), metadata(1, 16384)]))
    with pytest.raises(ValueError, match="duplicate"):
        mumu.parse_instances(json.dumps([metadata(), metadata()]))


def test_devices_queries_only_mumu_manager(monkeypatch):
    monkeypatch.setattr(mumu, "manager_path", lambda: r"C:\MuMu\MuMuManager.exe")
    run = Mock(return_value=subprocess.CompletedProcess(
        [], 0, json.dumps(metadata()).encode(), b""))
    monkeypatch.setattr(mumu.subprocess, "run", run)
    assert ADB(executable="test-adb").devices()[0]["index"] == 0
    assert run.call_args.args[0] == [r"C:\MuMu\MuMuManager.exe", "info", "-v", "all"]
    assert not run.call_args.kwargs.get("shell")


@pytest.mark.parametrize("selector", ["R58M123PHONE", "emulator-5554", "127.0.0.1:5555", "10.0.0.5:5555"])
def test_unverified_android_devices_cannot_connect(monkeypatch, selector):
    adb = ADB(executable="test-adb")
    monkeypatch.setattr(adb, "devices", lambda: mumu.parse_instances(json.dumps(metadata())))
    send = Mock()
    monkeypatch.setattr(adb, "run", send)
    with pytest.raises(ValueError):
        adb.connect(selector)
    send.assert_not_called()
    assert adb.serial is None and adb.instance is None


def test_capture_and_gestures_target_only_selected_mumu_with_phone_attached(monkeypatch):
    adb = ADB(executable="test-adb")
    adb.capture_backend = "raw"  # Exercise the subprocess compatibility path.
    monkeypatch.setattr(adb, "devices", lambda: mumu.parse_instances(json.dumps(metadata())))
    _, encoded = cv2.imencode(".png", np.zeros((20, 10, 3), np.uint8))
    calls = []

    def run(args, timeout=3):
        calls.append(args)
        if args[:1] == ["connect"]:
            return b"connected"
        if args == ["devices", "-l"]:
            return (b"List of devices attached\nR58M123PHONE device usb:1\n"
                    b"emulator-5554 device product:another-emulator\n127.0.0.1:16384 device\n")
        if args == ["-s", "127.0.0.1:16384", "exec-out", "screencap", "-p"]:
            return encoded.tobytes()
        if args == ["-s", "127.0.0.1:16384", "exec-out", "screencap"]:
            return struct.pack("<IIII", 10, 20, 1, 0) + bytes(10 * 20 * 4)
        raise AssertionError(f"Unexpected command: {args}")

    monkeypatch.setattr(adb, "run", run)
    popen = Mock()
    monkeypatch.setattr(emulator.subprocess, "Popen", popen)
    adb.connect("0")
    assert adb.capture().shape == (20, 10, 3)
    adb.dispatch((100, 200), (300, 400))
    assert popen.call_args.args[0] == [
        "test-adb", "-H", "127.0.0.1", "-P", "5037", "-s", "127.0.0.1:16384",
        "shell", "input", "swipe", "100", "200", "300", "400", "120"]
    assert all("R58M123PHONE" not in command for command in calls)


def test_transport_cannot_be_used_without_verified_instance(monkeypatch):
    adb = ADB(executable="test-adb")
    adb.serial = "127.0.0.1:16384"
    send = Mock()
    monkeypatch.setattr(adb, "run", send)
    with pytest.raises(ValueError, match="verified MuMu"):
        adb.capture()
    with pytest.raises(ValueError, match="verified MuMu"):
        adb.dispatch((0, 0), (1, 1))
    send.assert_not_called()


def test_failed_reconnection_clears_previous_target(monkeypatch):
    adb = ADB(executable="test-adb")
    adb.instance = mumu.parse_instances(json.dumps(metadata()))[0]
    adb.serial = adb.instance["serial"]
    with pytest.raises(ValueError):
        adb.connect("USB_PHONE")
    assert adb.instance is None and adb.serial is None


def test_mumu_bundled_adb_preferred_over_generic_path(tmp_path, monkeypatch):
    monkeypatch.delenv("ROYALE_ADB", raising=False)
    executable = tmp_path / "adb.exe"
    executable.touch()
    monkeypatch.setattr(mumu, "manager_path", lambda: str(tmp_path / "MuMuManager.exe"))
    assert mumu.bundled_adb() == str(executable)


def test_cli_accepts_mumu_instance_index(monkeypatch):
    import royale.terminal
    launch = Mock()
    monkeypatch.setattr(royale.terminal, "run_terminal", launch)
    cli.main(["monitor", "--instance", "0", "--preview"])
    assert launch.call_args.kwargs["serial"] == "0"
    assert launch.call_args.kwargs["preview"] is True
    with pytest.raises(SystemExit):
        cli.main(["monitor", "--instance", "0", "--serial", "127.0.0.1:16384"])
