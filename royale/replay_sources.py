"""Pinned bulk replay downloads. Research acknowledgement is not a license grant."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import threading

import httpx

from royale.sources import CATALOG, check_cancel
from royale import store


SOURCE_IDS = ("cochon", "il-replay", "il-1115")
SNAPSHOT = "snapshots/data-2026-11-01"
ACKNOWLEDGEMENT = (
    "Operator explicitly requested these public datasets for local research and acknowledged "
    "unresolved underlying replay-content permissions. No commercial or redistribution rights inferred."
)


def source_directory(source_id):
    if source_id not in SOURCE_IDS:
        raise ValueError("Unknown bulk replay source")
    return store.WORKSPACE / "replay-corpus" / source_id


def download_file(client, url, target, expected=None, size=None, cancel=None, progress=lambda **kw: None):
    """Resume partial transfers; only publish files after upstream integrity verification."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and expected and store.sha256(target) == expected:
        return {"sha256": expected, "bytes": target.stat().st_size}
    partial = target.with_name(target.name + ".partial")
    for attempt in range(3):
        check_cancel(cancel)
        offset = partial.stat().st_size if partial.exists() else 0
        if size and offset == size:
            digest = store.sha256(partial)
            if expected and digest == expected:
                store.atomic_replace(partial, target)
                return {"sha256": digest, "bytes": size}
            partial.unlink()
            offset = 0
        try:
            while size is None or offset < size:
                # Bounded ranges also work with network gateways that buffer a whole response.
                end = min(offset + 8 * 1024**2, size) - 1 if size is not None else None
                headers = {"Range": f"bytes={offset}-{end}"} if end is not None else {}
                with client.stream("GET", url, headers=headers) as response:
                    response.raise_for_status()
                    ranged = response.status_code == 206
                    if ranged and not response.headers.get("content-range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Invalid download range")
                    if offset and not ranged:
                        raise ValueError("Server ignored resume range")
                    with partial.open("ab" if offset else "wb") as out:
                        for chunk in response.iter_bytes(1024 * 1024):
                            check_cancel(cancel)
                            out.write(chunk)
                actual = partial.stat().st_size
                if actual <= offset:
                    raise ValueError("Empty download response")
                offset = actual
                progress(bytes=offset, total_bytes=size)
                if size is None:
                    break
            actual = partial.stat().st_size
            if size is not None and actual != size:
                raise ValueError(f"Download size mismatch: {target.name}")
            digest = store.sha256(partial)
            if expected and digest != expected:
                partial.unlink()
                raise ValueError(f"Download hash mismatch: {target.name}")
            store.atomic_replace(partial, target)
            return {"sha256": digest, "bytes": actual}
        except (httpx.HTTPError, ValueError):
            if attempt == 2:
                raise
    raise RuntimeError("Unreachable download state")


def fetch_bulk(source_id, acknowledge_research=False, progress=lambda **kw: None, cancel=None):
    source = next((s for s in CATALOG if s["id"] == source_id and s["id"] in SOURCE_IDS), None)
    if source is None:
        raise ValueError("Unknown replay source")
    if source["status"] == "license_review" and not acknowledge_research:
        raise ValueError("Explicit --acknowledge-research is required for unresolved content permissions")
    directory = source_directory(source_id)
    directory.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}"
    files = []
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120, connect=30)) as client:
        upstream_path = SNAPSHOT + ".manifest.json" if source_id == "cochon" else "manifest.json"
        response = client.get(f"{base}/{upstream_path}")
        response.raise_for_status()
        upstream = response.json()
        store.atomic_json(directory / "upstream-manifest.json", upstream)
        if source_id == "cochon":
            archive = upstream["archive"]
            descriptors = [{"path": SNAPSHOT + ".tar.gz", "bytes": archive["bytes"],
                            "sha256": archive["sha256"]}]
            metadata = ["README.md", "card_costs.json"]
        else:
            # Both tables are retained for audit, but payload_json already contains the actions.
            descriptors = upstream["files"]
            metadata = ["README.md", "SHA256SUMS"] + (["LICENSE"] if source_id == "il-1115" else [])
        remaining = sum(f["bytes"] for f in descriptors
                        if not store.contained(directory, f["path"]).exists())
        store.disk_preflight(remaining + 1024**3)
        for name in metadata:
            result = download_file(client, f"{base}/{name}", directory / name, cancel=cancel)
            files.append({"path": name, **result})
        files.append({"path": "upstream-manifest.json",
                      "sha256": store.sha256(directory / "upstream-manifest.json"),
                      "bytes": (directory / "upstream-manifest.json").stat().st_size})
        lock = threading.Lock()
        completed = 0
        total = len(descriptors)

        def fetch_one(item):
            nonlocal completed
            name = item["path"]
            def transfer_progress(**details):
                if item["bytes"] > 128 * 1024**2:
                    with lock:
                        progress(stage="transfer", source=source_id, file=name, **details)
            result = download_file(client, f"{base}/{name}", store.contained(directory, name),
                                   item["sha256"], item["bytes"], cancel, transfer_progress)
            with lock:
                completed += 1
                progress(stage="download", source=source_id, file=name, completed=completed, total=total)
            return {"path": name, **result}

        with ThreadPoolExecutor(max_workers=4) as pool:
            files.extend(pool.map(fetch_one, descriptors))
    manifest = {
        "id": source_id, "repo": source["repo"], "revision": source["revision"],
        "license": source["license"], "content_rights": source["status"],
        "usage": "local-research-only", "acknowledgement": ACKNOWLEDGEMENT if acknowledge_research else None,
        "imported_at": store.utc(), "files": sorted(files, key=lambda f: f["path"]),
        "schema": "cochon-snapshot" if source_id == "cochon" else "il-payload-parquet",
        "date_coverage": "2026-11-04 through 2026-11-15 (source-reported; per-battle dates removed)"
        if source_id == "il-1115" else "unknown; snapshot/import date is not battle date",
    }
    store.atomic_json(directory / "manifest.json", manifest)
    return manifest


def verify_source(source_id):
    directory = source_directory(source_id)
    manifest = store.read_json(directory / "manifest.json")
    if not manifest or manifest.get("usage") != "local-research-only":
        raise ValueError(f"Download source first: {source_id}")
    if manifest["content_rights"] == "license_review" and not manifest.get("acknowledgement"):
        raise ValueError("Missing operator research acknowledgement")
    for item in manifest["files"]:
        if store.sha256(store.contained(directory, item["path"])) != item["sha256"]:
            raise ValueError(f"Source integrity check failed: {source_id}/{item['path']}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=SOURCE_IDS, default=list(SOURCE_IDS))
    parser.add_argument("--acknowledge-research", action="store_true")
    args = parser.parse_args()
    for source in args.sources:
        manifest = fetch_bulk(source, args.acknowledge_research,
                              progress=lambda **d: print(json.dumps(d), flush=True))
        print(json.dumps({"source": source, "files": len(manifest["files"]), "status": "verified"}), flush=True)


if __name__ == "__main__":
    main()
