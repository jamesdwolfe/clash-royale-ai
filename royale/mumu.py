"""Discover emulator guests through MuMu's own manager, never through USB devices."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess


def manager_path() -> str | None:
    configured = os.environ.get("ROYALE_MUMU_MANAGER")
    if configured:
        return str(Path(configured)) if Path(configured).is_file() else None
    homes = []
    if os.environ.get("ROYALE_MUMU_HOME"):
        homes.append(Path(os.environ["ROYALE_MUMU_HOME"]))
    if os.environ.get("ROYALE_ADB"):
        homes.append(Path(os.environ["ROYALE_ADB"]).parent)
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    homes.extend([program_files / "Netease" / "MuMuPlayerGlobal-12.0",
                  program_files / "Netease" / "MuMuPlayer-12.0"])
    for home in homes:
        for directory in (home / "nx_main", home):
            for name in ("MuMuManager.exe", "mumu-cli.exe"):
                candidate = directory / name
                if candidate.is_file():
                    return str(candidate)
    return None


def bundled_adb() -> str | None:
    configured = os.environ.get("ROYALE_ADB")
    if configured:
        return configured if Path(configured).is_file() else None
    manager = manager_path()
    candidate = Path(manager).parent / "adb.exe" if manager else None
    return str(candidate) if candidate and candidate.is_file() else None


def _enabled(value) -> bool:
    return value is True or value == 1 or (isinstance(value, str) and value.lower() == "true")


def parse_instances(output: str) -> list[dict]:
    """MuMu versions return one object, an array, an index map, or successive objects."""
    rows = []

    def visit(value):
        if isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, dict):
            if "index" in value:
                rows.append(value)
            else:
                for child in value.values():
                    if isinstance(child, (dict, list)):
                        visit(child)

    decoder = json.JSONDecoder()
    remaining = output.lstrip("\ufeff \t\r\n")
    try:
        while remaining:
            value, end = decoder.raw_decode(remaining)
            visit(value)
            remaining = remaining[end:].lstrip()
    except json.JSONDecodeError as exc:
        raise ValueError("MuMu returned invalid instance metadata") from exc
    instances, seen, endpoints = [], set(), set()
    for row in rows:
        index = str(row["index"])
        if not index.isdecimal() or index in seen:
            raise ValueError("MuMu returned an invalid or duplicate instance index")
        seen.add(index)
        running = _enabled(row.get("is_android_started")) and _enabled(row.get("is_process_started"))
        if row.get("error_code", 0) not in (0, "0"):
            running = False
        host = row.get("adb_host_ip", "127.0.0.1")
        port = row.get("adb_port")
        valid_port = not isinstance(port, bool) and str(port).isdecimal() and 1024 <= int(port) <= 65535
        serial = f"127.0.0.1:{int(port)}" if host == "127.0.0.1" and valid_port else None
        if serial in endpoints:
            raise ValueError("MuMu reported the same endpoint for multiple instances")
        if serial:
            endpoints.add(serial)
        instances.append({"index": int(index), "name": str(row.get("name") or f"MuMu {index}"),
                          "serial": serial, "status": "device" if running and serial else
                          "starting" if _enabled(row.get("is_process_started")) else "stopped",
                          "local": True, "kind": "mumu"})
    return sorted(instances, key=lambda instance: instance["index"])


def instances() -> list[dict]:
    manager = manager_path()
    if not manager:
        raise ValueError("MuMu manager not found. Set ROYALE_MUMU_HOME to the MuMu install folder.")
    try:
        result = subprocess.run([manager, "info", "-v", "all"], capture_output=True, timeout=5,
                                check=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Cannot query MuMu instances. Open MuMu and try again.") from exc
    return parse_instances(result.stdout.decode("utf-8", errors="replace"))


def select_instance(available: list[dict], selector: str | None = None) -> dict:
    selector = str(selector).strip() if selector is not None else "auto"
    if selector in ("", "auto"):
        candidates = [d for d in available if d["status"] == "device"]
        if len(candidates) != 1:
            raise ValueError("Select a running MuMu instance index; no automatic choice between instances.")
        return candidates[0]
    if selector.startswith("mumu:"):
        selector = selector[5:]
    candidates = [d for d in available if str(d["index"]) == selector or
                  (d["serial"] is not None and d["serial"] == selector)]
    if not candidates:
        raise ValueError("Not a local MuMu instance. Physical phones and generic Android serials are unsupported.")
    if candidates[0]["status"] != "device":
        raise ValueError(f"MuMu #{candidates[0]['index']} is not ready. Start its Android emulator first.")
    return candidates[0]
