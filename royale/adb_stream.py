"""Read-only screenshots through the local ADB server, without spawning adb.exe."""
from __future__ import annotations

import re
import socket
import time


class UnsupportedExec(RuntimeError):
    pass


def capture_screenshot(serial, timeout=2., *, png=False):
    # The caller additionally verifies this endpoint against the MuMu manager.
    match = re.fullmatch(r"127\.0\.0\.1:(\d{1,5})", serial or "")
    if not match or not 1024 <= int(match[1]) <= 65535:
        raise ValueError("Raw capture requires a local MuMu endpoint")
    deadline = time.monotonic() + timeout
    with socket.create_connection(("127.0.0.1", 5037), timeout=timeout) as stream:
        def receive(size, exact=False):
            chunks, remaining = [], size
            while remaining:
                budget = deadline - time.monotonic()
                if budget <= 0:
                    raise TimeoutError("ADB capture deadline exceeded")
                stream.settimeout(budget)
                data = stream.recv(remaining)
                if not data:
                    if exact:
                        raise ConnectionError("ADB server closed a truncated response")
                    break
                chunks.append(data)
                remaining -= len(data)
                if not exact:
                    break
            return b"".join(chunks)

        def service(name):
            payload = name.encode("utf-8")
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise TimeoutError("ADB capture deadline exceeded")
            stream.settimeout(budget)
            stream.sendall(f"{len(payload):04x}".encode("ascii") + payload)
            status = receive(4, exact=True)
            if status == b"OKAY":
                return
            if status != b"FAIL":
                raise ValueError("Malformed ADB service status")
            size = int(receive(4, exact=True), 16)
            if not 0 < size <= 4096:
                raise ValueError("Invalid ADB error length")
            message = receive(size, exact=True).decode("utf-8", errors="replace")
            if name.startswith("exec:") and any(s in message.lower() for s in ("unknown service", "not supported")):
                raise UnsupportedExec(message)
            raise ConnectionError(f"ADB capture service failed: {message}")

        service(f"host:transport:{serial}")
        service("exec:screencap -p" if png else "exec:screencap")
        chunks, size = [], 0
        while data := receive(256 * 1024):
            chunks.append(data)
            size += len(data)
            if size > 4096 * 4096 * 4 + 16:
                raise ValueError("ADB screenshot exceeds supported dimensions")
        return b"".join(chunks)
