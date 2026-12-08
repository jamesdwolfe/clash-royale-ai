import json
from pathlib import Path

import pytest

from royale import api, data, emulator, jobs, learning, sources, store
from royale.contracts import DECK


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    for module in (api, data, emulator, jobs, learning, sources, store):
        monkeypatch.setattr(module, "WORKSPACE", root)
    monkeypatch.setenv("ROYALE_WORKSPACE", str(root))
    store.init_workspace()
    monkeypatch.setattr(api, "controller", emulator.Controller())
    monkeypatch.setattr(api, "jobs", jobs.Jobs())
    monkeypatch.setattr(api, "_diagnostics_time", 0)
    return root


@pytest.fixture
def battles():
    result = []
    for i in range(120):
        result.append({
            "id": f"synthetic-test-battle-{i}", "patch": "synthetic", "source": "test-only",
            "decks": {"team": list(DECK), "opponent": list(DECK)},
            "crowns": {"team": i % 3, "opponent": (i + 1) % 3},
            "events": [
                {"time": 1 + i / 1000, "side": "team", "card": DECK[i % 8],
                 "x": 2500, "y": 5500, "kind": "card_play"},
                {"time": 2.25, "side": "opponent", "card": DECK[2],
                 "x": 14500, "y": 24500, "kind": "card_play"},
                {"time": 4.5, "side": "team", "card": DECK[(i + 1) % 8],
                 "x": 4500, "y": 14500, "kind": "card_play"},
            ],
        })
    return result


@pytest.fixture
def prepared(tmp_path, battles):
    path = tmp_path / "fixture.jsonl"
    path.write_text("\n".join(json.dumps(b) for b in battles), encoding="utf-8")
    manifest = {"license": "synthetic-test-only", "usage_review": "Generated only for isolated automated tests",
                "source_uri": str(path), "revision": "1"}
    return data.prepare((), imports=[(path, manifest)])
