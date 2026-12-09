"""Pinned positioning research downloads; never execute publisher code or load pickle."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

import httpx
import pyarrow.parquet as pq

from royale import store
from royale.replay_sources import download_file

SOURCES = {
    "tv-placement": {
        "repo": "chrisrca/clash-royale-tv-replays",
        "revision": "f3a750881e008e0daf237afd45736231b51a955a",
        "license": "MIT declared by uploader; underlying game/video rights not independently verified",
        "files": ("README.md", "dataset_info.json", "new_arena_placement.parquet"),
        "scope": "Real arena images and partially populated pixel placement labels; league and pre-play timing unverified.",
    },
    "aligned-replays": {
        "repo": "azygod/clash-royale-aligned-replays",
        "revision": "a87122814a8f4ff36e85e69da608f1cfdb6028f7",
        "license": "Apache-2.0 declared; derived from IL_Replay_1115 and an approximate simulator",
        "files": ("README.md", "dataset_stats.json"),
        "prefixes": ("data/",),
        "scope": "Replay actions paired with simulated boards on 18x34, NOT measured real board states. "
                 "Contains private opponent elixir, which must never become live input.",
    },
    "detection-labels": {
        "repo": "SudhishNeel/clash-royale-detection",
        "revision": "964b5346ec62f6c9cf813e48910d1743a6a37a1c",
        "license": "Other/unspecified; local inspection only, obtain rights before training or redistribution",
        "files": ("README.md", "SPEC.md", "LABELLING.md", "classes.txt", "data.yaml"),
        "prefixes": ("track_grades/",),
        "scope": "Tracked unit boxes and class labels, NOT human deployment targets; source video frames not included.",
    },
}


def tree(client, source):
    url = f"https://huggingface.co/api/datasets/{source['repo']}/tree/{source['revision']}?recursive=true&limit=1000"
    result = []
    while url:
        response = client.get(url)
        response.raise_for_status()
        result.extend(response.json())
        url = response.links.get("next", {}).get("url")
    return result


def fetch(name):
    source = SOURCES[name]
    target = store.WORKSPACE / "position-sources" / name
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        selected = [e for e in tree(client, source) if e["type"] == "file" and (
            e["path"] in source["files"] or any(e["path"].startswith(p) for p in source.get("prefixes", ())))]
        if not set(source["files"]) <= {e["path"] for e in selected}:
            raise ValueError("Pinned source is missing required files")
        size = sum(e["size"] for e in selected)
        if size > 4 * 1024**3 or shutil.disk_usage(store.WORKSPACE).free < size + 8 * 1024**3:
            raise ValueError("Source exceeds bounded download or available storage")
        target.mkdir(parents=True, exist_ok=True)
        manifest = {**source, "source": name, "status": "downloading", "files": [],
                    "download_bytes": size, "created_at": store.utc(), "used_for_tandem_training": False,
                    "authorization": "User requested public positioning research datasets for local use."}
        store.atomic_json(target / "manifest.json", manifest)

        def download(entry):
            path = store.contained(target, entry["path"])
            url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{entry['path']}"
            digest = entry.get("lfs", {}).get("oid")
            if digest is None and path.is_file() and path.stat().st_size == entry["size"]:
                content = path.read_bytes()
                git_hash = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                if git_hash == entry["oid"]:
                    return {"file": entry["path"], "sha256": store.sha256(path),
                            "bytes": len(content), "upstream_verified": True}
            result = download_file(client, url, path, expected=digest, size=entry["size"])
            if digest is None:
                content = path.read_bytes()
                git_hash = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                if git_hash != entry["oid"]:
                    raise ValueError("Pinned Git blob integrity failure")
            return {"file": entry["path"], **result, "upstream_verified": True}

        with ThreadPoolExecutor(max_workers=1 if name == "detection-labels" else 4) as pool:
            for result in pool.map(download, selected):
                manifest["files"].append(result)
                store.atomic_json(target / "manifest.json", manifest)
                print(json.dumps({"source": name, "downloaded": result["file"], "bytes": result["bytes"]}), flush=True)
        manifest.update(status="complete", completed_at=store.utc())
        if name == "tv-placement":
            table = pq.read_table(target / "new_arena_placement.parquet",
                                  columns=["card", "x", "y", "offset", "replay", "arena"]).to_pylist()
            valid = [r for r in table if r["x"] >= 0 and r["y"] >= 0]
            candidates = [r for r in valid if r["offset"] == 0]
            manifest["audit"] = {
                "rows": len(table), "rows_with_coordinates": len(valid),
                "offset0_candidates": len(candidates), "replays": len({r["replay"] for r in candidates}),
                "by_card_offset0": dict(Counter(r["card"] for r in candidates)),
                "arenas": sorted({r["arena"] for r in candidates}),
                "approved_for_live_placement_training": False,
                "reason": "Pixel calibration, label timing and expert provenance need review. Offset 0 is not certified pre-play."}
        elif name == "aligned-replays":
            paths = [target / e["file"] for e in manifest["files"] if "aligned_transitions/" in e["file"]]
            manifest["audit"] = {"rows": sum(pq.ParquetFile(p).metadata.num_rows for p in paths),
                                 "files": len(paths), "columns": pq.ParquetFile(paths[0]).schema_arrow.names,
                                 "approved_for_live_placement_training": False,
                                 "reason": "Synthetic board reconstruction, incompatible grid, no explicit battle IDs."}
        store.atomic_json(target / "manifest.json", manifest)
        return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*SOURCES, "all"))
    args = parser.parse_args(argv)
    for name in SOURCES if args.source == "all" else (args.source,):
        result = fetch(name)
        print(json.dumps({"source": name, "status": result["status"], "bytes": result["download_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
