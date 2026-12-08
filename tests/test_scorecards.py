import json

import pytest

from royale import scorecards, store


def fixture(directory, outcome="win"):
    directory.mkdir(parents=True, exist_ok=True)
    image = directory / "result.jpg"
    image.write_bytes(b"synthetic fixture bytes, not gameplay evidence")
    session = {"id": directory.name, "outcome": outcome,
               "result": {"outcome": outcome, "source": "visible_result_ocr", "score": .99,
                          "frame_ids": [100, 101], "result_image": image.name,
                          "image_sha256": store.sha256(image)}}
    store.atomic_json(directory / "session.json", session)
    return session


@pytest.mark.parametrize("source", ["visible_result_ocr", "reviewed_result_templates"])
@pytest.mark.parametrize("outcome", ["win", "loss", "draw"])
def test_accepts_matching_contained_hashed_result_with_two_frames(tmp_path, source, outcome):
    session = fixture(tmp_path, outcome)
    session["result"]["source"] = source
    store.atomic_json(tmp_path / "session.json", session)
    result = scorecards.session_scorecard(tmp_path)
    assert result["observed_outcome"] == outcome and result["outcome_evidence_verified"]


@pytest.mark.parametrize("change", [
    {"outcome": "loss"}, {"source": "guessed"}, {"source": "visible_result_guessed"},
    {"score": .89}, {"score": float("nan")}, {"score": True}, {"score": 5},
    {"frame_ids": [100, 100]}, {"frame_ids": [100]}, {"frame_ids": "100,101"},
    {"frame_ids": 101}, {"frame_ids": [True, 101]}, {"image_sha256": "tampered"},
    {"result_image": "missing.jpg"}, {"result_image": "\0"},
])
def test_incomplete_inconsistent_or_corrupt_evidence_stays_unknown(tmp_path, change):
    session = fixture(tmp_path)
    session["result"].update(change)
    # Deliberately bypass the writer's NaN rejection to exercise corrupt external evidence.
    (tmp_path / "session.json").write_text(json.dumps(session), encoding="utf-8")
    result = scorecards.session_scorecard(tmp_path)
    assert result["observed_outcome"] is None and not result["outcome_evidence_verified"]


def test_result_image_cannot_escape_session_even_with_matching_hash(tmp_path):
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"unrelated session")
    directory = tmp_path / "session"
    session = fixture(directory)
    session["result"].update(result_image="../outside.jpg", image_sha256=store.sha256(outside))
    store.atomic_json(directory / "session.json", session)
    assert scorecards.session_scorecard(directory)["observed_outcome"] is None


def test_image_tampering_invalidates_outcome(tmp_path):
    fixture(tmp_path)
    (tmp_path / "result.jpg").write_bytes(b"changed")
    assert scorecards.session_scorecard(tmp_path)["observed_outcome"] is None


def test_missing_and_malformed_result_stays_unknown(tmp_path):
    assert scorecards.session_scorecard(tmp_path)["observed_outcome"] is None
    for result in (None, [], "win"):
        store.atomic_json(tmp_path / "session.json", {"outcome": "win", "result": result})
        assert scorecards.session_scorecard(tmp_path)["observed_outcome"] is None


def test_dispatches_confirmations_and_vetoes_are_deduplicated(tmp_path):
    def event(kind, identity, state, **extra):
        return json.dumps({"kind": kind, "decision": {"id": identity, "state": state, **extra}})
    played = event("execution", "play1", "dispatched_unconfirmed", card="knight")
    confirmed = event("confirmation", "play1", "confirmed")
    blocked = event("positioning", "block1", "blocked")
    lines = [played, played, confirmed, confirmed, blocked, blocked,
             event("execution", "play2", "dispatched_unconfirmed", card="musketeer"),
             event("confirmation", "orphan", "confirmed"),
             event("decision", "wait1", "wait", action_id=0, reason="No safe ranged deployment"),
             "{", "null", "[]", json.dumps({"decision": []}),
             json.dumps({"kind": "state", "message": "waiting"})]
    (tmp_path / "events.jsonl").write_text("\n".join(lines), encoding="utf-8")
    row = scorecards.session_scorecard(tmp_path)
    assert row["plays_dispatched"] == 2 and row["plays_confirmed"] == 1
    assert row["unconfirmed_dispatches"] == 1 and row["ranged_dispatch_vetoes"] == 1
    assert row["cards_dispatched"] == {"knight": 1, "musketeer": 1}
    assert row["malformed_event_lines"] == 4
    assert row["wait_reasons"] == {"No safe ranged deployment": 1}


def test_report_preserves_unknown_denominator_and_refuses_overwrite(tmp_path):
    for name, outcome in (("session-1", "win"), ("session-2", "loss"), ("session-3", None)):
        fixture(store.WORKSPACE / "sessions" / name, outcome)
    result = scorecards.report()
    assert result["counts"] == {"win": 1, "loss": 1, "unknown": 1}
    assert result["recognized_matches"] == 2 and result["observed_win_fraction"] == .5
    assert result["live_win_rate_verified"] is None
    assert scorecards.report(1)["observed_win_fraction"] is None
    output = tmp_path / "report.json"
    scorecards.main(["--output", str(output)])
    with pytest.raises(SystemExit):
        scorecards.main(["--output", str(output)])


@pytest.mark.parametrize("limit", [0, -1, 1001, True])
def test_report_limit_is_bounded(limit):
    with pytest.raises(ValueError):
        scorecards.report(limit)
