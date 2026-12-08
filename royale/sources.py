from __future__ import annotations

import os
import threading
from pathlib import Path

import httpx

from royale.store import WORKSPACE, atomic_json, disk_preflight, read_json, sha256, utc

CATALOG = [
    {"id": "cochon", "repo": "Cochon123/clash-royale-replays",
     "revision": "10cca44e9d863d06cf078f142d3e744f78698b0a", "license": "MIT / personal research",
     "kind": "Replay events", "status": "eligible", "reported_battles": 1592,
     "note": "Cleaned legacy subset. Source permits research/personal projects; underlying game terms apply.",
     "files": ["README.md", "card_costs.json", "cleaned-legacy/manifest.json",
               "cleaned-legacy/matches.jsonl", "cleaned-legacy/events.jsonl"]},
    {"id": "il-replay", "repo": "VanguardX101/IL_Replay",
     "revision": "059d43a02138a34b1b3009cc2acc7630fb99a638", "license": "Not declared",
     "kind": "Replay events", "status": "license_review", "reported_battles": 252238,
     "note": "Not downloaded or trained: no declared content license. Mirrors are not new data."},
    {"id": "il-1115", "repo": "A1A2CV3/IL_Replay_1115",
     "revision": "90273c9116825a50c9f4bea0b643368cb77bff56",
     "license": "Apache-2.0 for original compilation only", "kind": "Replay events",
     "status": "license_review", "reported_battles": 156160,
     "note": "License explicitly covers original contributions, not all underlying replay rights."},
    {"id": "aligned", "repo": "azygod/clash-royale-aligned-replays",
     "revision": "a87122814a8f4ff36e85e69da608f1cfdb6028f7", "license": "Apache-2.0 (upstream caveat)",
     "kind": "Simulator transitions", "status": "schema_blocked", "reported_battles": 28800,
     "note": "18x34 slot actions, privileged opponent elixir, no battle IDs. Cannot safely merge or split."},
    {"id": "tv-royale", "repo": "chrisrca/clash-royale-tv-replays",
     "revision": "f3a750881e008e0daf237afd45736231b51a955a", "license": "MIT",
     "kind": "Unlabeled video frames", "status": "annotation_needed",
     "note": "Source reports ~1.9 TB. No action labels; needs a separate vision annotation pipeline."},
    {"id": "battle-summary", "repo": "Grandediw/clash-royale-battle",
     "revision": "38e9c588688c79b1eac7c36ba33f289e5c61374e", "license": "MIT",
     "kind": "Battle summaries", "status": "schema_blocked",
     "note": "Deck/outcome records do not provide placement or timing supervision."},
    {"id": "lillyem", "repo": "lillyem/clash-royale-data",
     "revision": "18366e8b6377f409d732cb338c4ba1c1255845c0", "license": "MIT",
     "kind": "Deck features", "status": "schema_blocked",
     "note": "Deck/archetype statistics are not decision trajectories."},
    {"id": "detection", "repo": "SudhishNeel/clash-royale-detection",
     "revision": "964b5346ec62f6c9cf813e48910d1743a6a37a1c", "license": "Other",
     "kind": "Vision crops", "status": "license_review",
     "note": "Separate perception task, mixed human/predicted labels; license and recording splits need review."},
    {"id": "raymond", "repo": "raymond9326/clash-royale-battles",
     "revision": "5e87f3fe7af8b28d23d670b79146eaaaa508efe7", "license": "Not declared",
     "kind": "Battle summaries", "status": "license_review",
     "note": "Not eligible for policy training without both rights review and decision-level records."},
]


class Cancelled(Exception):
    pass


def check_cancel(cancel: threading.Event | None) -> None:
    if cancel and cancel.is_set():
        raise Cancelled("Job cancelled by operator")


def catalog() -> list[dict]:
    return [{**s, "local": read_json(WORKSPACE / "datasets" / s["id"] / "manifest.json")}
            for s in CATALOG]


def fetch(source_id: str, progress=lambda **kw: None, cancel=None) -> dict:
    source = next((s for s in CATALOG if s["id"] == source_id), None)
    if source is None or source["status"] != "eligible":
        raise ValueError("Source is not approved and compatible for personal research training")
    destination = WORKSPACE / "datasets" / source_id
    destination.mkdir(parents=True, exist_ok=True)
    disk_preflight(512 * 1024**2)
    files = []
    old = read_json(destination / "manifest.json", {})
    old_hashes = {f["path"]: f["sha256"] for f in old.get("files", [])}
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60, connect=15)) as client:
        for i, name in enumerate(source["files"]):
            check_cancel(cancel)
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if (target.exists() and old.get("revision") == source["revision"]
                    and sha256(target) == old_hashes.get(name)):
                files.append({"path": name, "sha256": old_hashes[name], "bytes": target.stat().st_size})
                continue
            url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{name}"
            partial = target.with_suffix(target.suffix + ".partial")
            for attempt in range(3):
                check_cancel(cancel)
                try:
                    with client.stream("GET", url) as response, partial.open("wb") as out:
                        response.raise_for_status()
                        total = int(response.headers.get("content-length", 0))
                        received = 0
                        for chunk in response.iter_bytes(1024 * 1024):
                            check_cancel(cancel)
                            out.write(chunk)
                            received += len(chunk)
                            progress(stage="download", file=name, bytes=received, total_bytes=total,
                                     fraction=(i + (received / total if total else 0)) / len(source["files"]),
                                     attempt=attempt + 1)
                        if total and received != total:
                            raise ValueError("Incomplete download")
                    os.replace(partial, target)
                    break
                except (httpx.HTTPError, ValueError):
                    if attempt == 2:
                        raise
            files.append({"path": name, "sha256": sha256(target), "bytes": target.stat().st_size})
    manifest = {**source, "files": files, "imported_at": utc(), "usage": "personal-research-only",
                "usage_review": "Dataset card explicitly permits research and personal projects.",
                "schema": "cochon-cleaned-legacy-v1"}
    atomic_json(destination / "manifest.json", manifest)
    progress(stage="download", fraction=1, message="Pinned source downloaded and hashed")
    return manifest
