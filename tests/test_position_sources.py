import hashlib
from pathlib import Path

import pytest

from royale import position_sources, store


def git_hash(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def test_download_pins_and_hashes_only_selected_annotation_data(monkeypatch):
    content = b"synthetic test annotation, not actual training evidence\n"
    monkeypatch.setitem(position_sources.SOURCES, "detection-labels", {
        "repo": "test/fixture", "revision": "a" * 40, "files": ("README.md",),
        "prefixes": ("track_grades/",), "scope": "synthetic fixture", "license": "test"})
    entries = [{"type": "file", "path": name, "size": len(content), "oid": git_hash(content)}
               for name in ("README.md", "track_grades/video/grades.csv", "unrequested.py")]
    monkeypatch.setattr(position_sources, "tree", lambda *_: entries)
    calls = []
    def download(client, url, path, **kwargs):
        calls.append(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return {"sha256": store.sha256(path), "bytes": len(content)}
    monkeypatch.setattr(position_sources, "download_file", download)
    result = position_sources.fetch("detection-labels")
    assert result["status"] == "complete" and len(result["files"]) == 2
    assert all("/resolve/" + "a" * 40 + "/" in url for url in calls)
    assert not (store.WORKSPACE / "position-sources/detection-labels/unrequested.py").exists()
    assert not result["used_for_tandem_training"]
    position_sources.fetch("detection-labels")
    assert len(calls) == 2  # Verified completed files are reused after an interruption.


def test_small_download_hash_mismatch_never_completes(monkeypatch):
    monkeypatch.setitem(position_sources.SOURCES, "detection-labels", {
        "repo": "test/fixture", "revision": "b" * 40, "files": ("README.md",), "scope": "test", "license": "test"})
    monkeypatch.setattr(position_sources, "tree", lambda *_: [
        {"type": "file", "path": "README.md", "size": 4, "oid": git_hash(b"good")}])
    def download(client, url, path, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"evil")
        return {"sha256": store.sha256(path), "bytes": 4}
    monkeypatch.setattr(position_sources, "download_file", download)
    with pytest.raises(ValueError, match="integrity"):
        position_sources.fetch("detection-labels")
    result = store.read_json(store.WORKSPACE / "position-sources/detection-labels/manifest.json")
    assert result["status"] != "complete"


def test_download_rejects_path_escape(monkeypatch):
    monkeypatch.setitem(position_sources.SOURCES, "detection-labels", {
        "repo": "test/fixture", "revision": "b" * 40, "files": ("../../../escape.csv",),
        "scope": "test", "license": "test"})
    monkeypatch.setattr(position_sources, "tree", lambda *_: [
        {"type": "file", "path": "../../../escape.csv", "size": 4, "oid": git_hash(b"test")}])
    with pytest.raises(ValueError, match="within"):
        position_sources.fetch("detection-labels")
