import socket
import struct
from unittest.mock import Mock

import pytest

from royale import adb_stream
from royale.adb_stream import UnsupportedExec, capture_screenshot
from royale.emulator import ADB


class Stream:
    def __init__(self, response):
        self.response = bytearray(response)
        self.sent, self.timeouts = [], []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def sendall(self, data):
        self.sent.append(data)

    def settimeout(self, value):
        self.timeouts.append(value)

    def recv(self, count):
        count = min(count, 7, len(self.response))
        data = bytes(self.response[:count])
        del self.response[:count]
        return data


def connection(monkeypatch, response):
    stream = Stream(response)
    connect = Mock(return_value=stream)
    monkeypatch.setattr(adb_stream.socket, "create_connection", connect)
    return stream, connect


def test_fragmented_capture_uses_only_local_server_and_explicit_transport(monkeypatch):
    raw = struct.pack("<IIII", 10, 20, 1, 0) + bytes(10 * 20 * 4)
    stream, connect = connection(monkeypatch, b"OKAYOKAY" + raw)
    assert capture_screenshot("127.0.0.1:16384") == raw
    connect.assert_called_once_with(("127.0.0.1", 5037), timeout=2.)
    assert [data[4:] for data in stream.sent] == [b"host:transport:127.0.0.1:16384", b"exec:screencap"]
    assert all(int(data[:4], 16) == len(data[4:]) for data in stream.sent)
    assert stream.closed and all(0 < t <= 2 for t in stream.timeouts)


@pytest.mark.parametrize("serial", ["PHONE", "emulator-5554", "192.168.0.5:5555", "127.0.0.1:99999", None])
def test_nonlocal_or_invalid_transports_never_open_socket(monkeypatch, serial):
    _, connect = connection(monkeypatch, b"")
    with pytest.raises(ValueError):
        capture_screenshot(serial)
    connect.assert_not_called()


@pytest.mark.parametrize("response,error", [(b"OK", ConnectionError), (b"NOPE", ValueError),
                                           (b"FAILffff", ValueError), (b"FAILzzzz", ValueError)])
def test_truncated_and_malformed_server_replies_are_rejected(monkeypatch, response, error):
    stream, _ = connection(monkeypatch, response)
    with pytest.raises(error):
        capture_screenshot("127.0.0.1:16384")
    assert stream.closed


def test_unsupported_exec_is_distinct_from_disconnected_device(monkeypatch):
    message = b"unknown service"
    reply = b"FAIL" + f"{len(message):04x}".encode() + message
    connection(monkeypatch, b"OKAY" + reply)
    with pytest.raises(UnsupportedExec):
        capture_screenshot("127.0.0.1:16384")
    connection(monkeypatch, reply)
    with pytest.raises(ConnectionError):
        capture_screenshot("127.0.0.1:16384")


def test_capture_uses_one_total_deadline_not_unbounded_fragment_timeouts(monkeypatch):
    stream, _ = connection(monkeypatch, b"OKAYOKAY")
    times = iter((0., .1, .2, 2.1))
    monkeypatch.setattr(adb_stream.time, "monotonic", lambda: next(times))
    with pytest.raises(TimeoutError):
        capture_screenshot("127.0.0.1:16384")
    assert stream.closed


def test_adapter_socket_capture_is_still_manager_gated(monkeypatch):
    capture = Mock(return_value=struct.pack("<IIII", 10, 20, 1, 0) + bytes(800))
    monkeypatch.setattr("royale.emulator.capture_screenshot", capture)
    adapter = ADB(executable="unused")
    adapter.serial = "127.0.0.1:16384"
    with pytest.raises(ValueError, match="verified MuMu"):
        adapter.capture()
    capture.assert_not_called()
    adapter.instance = {"index": 0, "serial": adapter.serial}
    adapter.run = Mock(side_effect=AssertionError("No subprocess screenshot expected"))
    assert adapter.capture().shape == (20, 10, 3)
    capture.assert_called_once_with(adapter.serial, png=False)


def test_transport_timeout_is_not_silently_retried_as_another_backend(monkeypatch):
    adapter = ADB(executable="unused")
    adapter.serial = "127.0.0.1:16384"
    adapter.instance = {"index": 0, "serial": adapter.serial}
    monkeypatch.setattr("royale.emulator.capture_screenshot", Mock(side_effect=socket.timeout()))
    adapter.run = Mock()
    with pytest.raises(TimeoutError):
        adapter.capture()
    adapter.run.assert_not_called()
