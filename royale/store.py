from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = Path(os.environ.get("ROYALE_WORKSPACE", str(ROOT / "workspace"))).resolve()
_log_lock = threading.Lock()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def identifier(prefix: str) -> str:
    return f"{prefix}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def init_workspace() -> None:
    for name in ("datasets", "prepared", "runs", "sessions", "profiles", "exports"):
        (WORKSPACE / name).mkdir(parents=True, exist_ok=True)


def atomic_replace(source: Path, destination: Path) -> None:
    # Windows scanners and concurrent readers can briefly deny delete-sharing.
    # Keep the old file intact, and bound the retry rather than truncating it.
    for attempt in range(8):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.02 * (attempt + 1))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        atomic_replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def contained(base: Path, name: str) -> Path:
    target = (base / name).resolve()
    if not target.is_relative_to(base.resolve()) or target == base.resolve():
        raise ValueError("Path must remain within the selected workspace directory")
    return target


def event(kind: str, message: str, **payload) -> dict:
    record = {"time": utc(), "kind": kind, "message": message, **payload}
    init_workspace()
    with _log_lock, (WORKSPACE / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def tail_events(limit=80) -> list:
    path = WORKSPACE / "events.jsonl"
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 128000))
        lines = f.read().decode("utf-8", errors="replace").splitlines()
    records = []
    for line in lines[-limit:]:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return records


def disk_preflight(required_bytes: int) -> None:
    init_workspace()
    free = shutil.disk_usage(WORKSPACE).free
    if free < required_bytes + 2 * 1024**3:
        raise ValueError(f"Insufficient disk space: {free / 1024**3:.1f} GiB free")
