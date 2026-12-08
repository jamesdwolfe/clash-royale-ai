import subprocess
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from royale import api, store


@pytest.fixture
def client():
    with TestClient(api.app, base_url="http://127.0.0.1:8765") as client:
        yield client


def test_dashboard_boots_and_reports_real_state(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Your arena. Your intelligence." in response.text
    assert "__TOKEN__" not in response.text
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    state = client.get("/api/state").json()
    assert not state["controller"]["armed"]
    assert state["runs"] == []
    assert state["datasets"] == []
    assert len(state["sources"]) >= 8


def test_mutations_require_local_token_and_same_origin(client):
    assert client.post("/api/agent/stop").status_code == 403
    assert client.post("/api/agent/stop", headers={
        "X-Studio-Token": api.TOKEN, "Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
    response = client.post("/api/agent/stop", headers={"X-Studio-Token": api.TOKEN})
    assert response.status_code == 200 and not response.json()["armed"]


def test_invalid_lifecycle_has_actionable_errors(client):
    headers = {"X-Studio-Token": api.TOKEN}
    assert client.post("/api/agent/start", headers=headers).status_code == 400
    assert client.post("/api/freeze", headers=headers).status_code == 400
    response = client.post("/api/connect", json={"serial": "10.0.0.1:5555"}, headers=headers)
    assert response.status_code == 400 and "local" in response.json()["detail"]
    assert client.get("/api/frame").status_code == 204
    assert client.post("/api/agent/arm", json={"authorization": "Private authorized test environment"},
                       headers=headers).status_code == 400


def test_training_configuration_is_validated_before_launch(client):
    response = client.post("/api/train", headers={"X-Studio-Token": api.TOKEN},
                           json={"dataset_id": "absent", "device": "cuda:9"})
    assert response.status_code == 400
    response = client.post("/api/train", headers={"X-Studio-Token": api.TOKEN},
                           json={"dataset_id": "absent", "steps": -1})
    assert response.status_code == 400


def test_fractional_nvidia_temperature(monkeypatch):
    monkeypatch.setattr(api.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        [], 0, b"NVIDIA GeForce RTX 4080, 16376, 2510, 12, 55.85\n", b""))
    d = api.diagnostics()
    assert d["gpu"]["temperature"] == 55.9
    assert d["gpu"]["name"] == "NVIDIA GeForce RTX 4080"


def test_windows_atomic_replace_retries_without_truncation(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    store.atomic_json(path, {"old": True})
    original = store.os.replace
    calls = []
    def fail_once(source, destination):
        calls.append(True)
        if len(calls) == 1:
            assert store.read_json(path) == {"old": True}
            raise PermissionError("Windows sharing lock")
        return original(source, destination)
    monkeypatch.setattr(store.os, "replace", fail_once)
    store.atomic_json(path, {"new": True})
    assert store.read_json(path) == {"new": True}
    assert len(calls) == 2


def test_bad_json_not_silently_ignored(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ValueError):
        store.read_json(path)
