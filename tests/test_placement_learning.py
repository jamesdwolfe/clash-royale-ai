import copy
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from royale import placement_data as data, placement_training as training, store
from royale.board_tactics import select
from royale.live_policy import visible_mask
from royale.placement_diagnostics import start_trace, summarize_sessions
from royale.placement_experiments import main, trial_report
from royale.placement_model import PlacementPredictor, PlacementRanker, features, rank_tile, reposition
from royale.positioning import choose_tile
from test_champion_positioning import CURRENT, setup
from test_live_general import general_profile, preview
from test_board_tactics import entity, moving_cluster


def manifest_fixture(tmp_path, training_rows=1):
    profile = general_profile().with_deck(CURRENT)
    profile.policy_strategy, profile.positioning_strategy = "board_assisted", "threat_aware"
    manifest = {"schema": data.SCHEMA, "provenance": "authorized-real-recordings",
                "authorization": "Synthetic automated-test fixture only",
                "annotation_review": "Synthetic, not a real Ultimate Champion recording", "episodes": [],
                "holdout": {"player_disjoint": True, "chronological": True}}
    for i, split in enumerate(data.SPLITS):
        samples = []
        for j in range(training_rows if split == "train" else 1):
            image = tmp_path / f"{split}-{j}.png"
            cv2.imwrite(str(image), np.full((10, 10, 3), i * 40 + j, dtype=np.uint8))
            when = 20. + j
            obs = {"valid": True, "battle": True, "board_ready": True, "confidence": 1.,
                   "frame_id": j + 1, "hand": profile.cards, "elixir": 10., "entities": [], "events": [],
                   "clock": {"valid": True, "elapsed": when, "remaining": 180 - when, "phase": "regulation"},
                   "towers": {k: {"valid": True, "hp": 4000, "max_hp": 4000} for k in data.TOWERS},
                   "observation_age_seconds": .05, "input_delay_seconds": .12}
            slot = sorted(profile.deck).index("battle-ram")
            samples.append({"time": when, "action_time": when + .1, "action": 2 + slot * 576 + 19 * 18 + 14,
                            "image": image.name, "image_sha256": store.sha256(image),
                            "label_source": "human-reviewed", "reviewer": "synthetic fixture",
                            "board_source": "reviewed-preplay-frame", "board_coverage_reviewed": True,
                            "observation": obs})
        manifest["episodes"].append({
            "split": split, "battle_id": f"fixture-{i}", "recording_id": f"recording-{i}",
            "player_id": f"player-{i}", "perspective": 0, "patch": "fixture", "consent": "fixture",
            "recorded_at": f"2026-12-0{i + 1}T00:00:00+00:00", "deck": profile.deck,
            "levels": {c: 10 for c in profile.deck}, "league": "Ultimate Champion",
            "league_evidence": "synthetic test annotation", "controller": "human",
            "coordinate_system": "own-bottom-18x32", "corpus_overlap_review": "isolated test",
            "result": {"outcome": 1, "reviewed": True, "evidence": "synthetic"},
            "samples": samples})
    path = tmp_path / "frames.json"
    store.atomic_json(path, manifest)
    return profile, path, manifest


@pytest.mark.parametrize("problem", [
    "future_frame", "future_event", "unknown_board", "league", "model_controller", "leaking_recording",
    "leaking_player", "date_order", "missing_health_status", "private", "tamper", "illegal",
    "nan_entity", "missing_split", "unreviewed", "unknown_elixir",
])
def test_data_rejects_unusable_or_leaking_boards(tmp_path, problem):
    profile, path, manifest = manifest_fixture(tmp_path)
    episode = manifest["episodes"][0]
    sample = episode["samples"][0]
    obs = sample["observation"]
    if problem == "future_frame":
        sample["action_time"] = sample["time"]
    elif problem == "future_event":
        obs["events"] = [{"time": sample["time"]}]
    elif problem == "unknown_board":
        sample["board_source"] = "estimated_from_deployments"
    elif problem == "league":
        episode["league"] = "Royal Champion"
    elif problem == "model_controller":
        episode["controller"] = "autoplay"
    elif problem == "leaking_recording":
        manifest["episodes"][1]["recording_id"] = episode["recording_id"]
    elif problem == "leaking_player":
        manifest["episodes"][1]["player_id"] = episode["player_id"]
    elif problem == "date_order":
        episode["recorded_at"] = "2026-12-08T00:00:00+00:00"
    elif problem == "missing_health_status":
        del obs["towers"]["own_left"]
    elif problem == "private":
        obs["enemy_elixir"] = 5
    elif problem == "tamper":
        sample["image_sha256"] = "wrong"
    elif problem == "illegal":
        sample["action"] = 2 + sorted(profile.deck).index("battle-ram") * 576 + 2
    elif problem == "nan_entity":
        obs["entities"] = [entity("knight", float("nan"), 20)]
    elif problem == "missing_split":
        manifest["episodes"].pop()
    elif problem == "unreviewed":
        sample["board_coverage_reviewed"] = False
    else:
        obs["elixir"] = None
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        data.import_examples(path, profile)
    assert not (store.WORKSPACE / "placement-datasets").exists()


def test_import_no_label_in_anchor_and_feature_parity(tmp_path):
    profile, path, _ = manifest_fixture(tmp_path)
    metadata = data.import_examples(path, profile)
    _, arrays, rows = data.load_dataset(metadata["id"])
    row = rows["train"][0]
    assert arrays["train"]["target"].tolist() == [19 * 18 + 14]
    assert arrays["train"]["context"][0, :3] == pytest.approx([3 / 17, 19 / 31, 1])
    profile.levels = row["levels"]
    live = features(row["observation"], profile, row["card"], [3, 19], extended=True)
    for key in live:
        np.testing.assert_array_equal(live[key], arrays["train"][key][0])
    assert row["lane"] == "right" and row["category"] == "lane_pressure"
    model = PlacementRanker(32, entity_features=16).eval()
    result = model({k: torch.as_tensor(v)[None] for k, v in live.items()})
    assert result.shape == (1, 576) and torch.isfinite(result).all()
    (store.WORKSPACE / "placement-datasets" / metadata["id"] / "test.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="integrity"):
        data.load_dataset(metadata["id"])


def test_training_best_checkpoint_and_matched_comparison(tmp_path):
    profile, path, _ = manifest_fixture(tmp_path, training_rows=20)
    metadata = data.import_examples(path, profile)
    run = training.train(training.Config(metadata["id"], steps=2, evaluate_every=1,
                                          hidden=32, batch_size=2))
    assert run["status"] == "completed" and run["best_step"] in (1, 2)
    assert run["test"]["by_category"]["lane_pressure"]["rows"] == 1
    assert run["live_promoted"] is False and not (store.WORKSPACE / "policy-settings.json").exists()
    predictor = PlacementPredictor(run["checkpoint"])
    assert predictor.supported == {"battle-ram"}
    result = training.compare(run["checkpoint"], metadata["id"])
    assert set(result["controllers"]) == {"baseline", "learned", "hybrid"}
    assert result["cases"][0]["choices"]["baseline"] == [3, 19]
    assert result["live_win_rate"] is None
    with pytest.raises(ValueError, match="held-out"):
        training.compare(run["checkpoint"], metadata["id"], "train")
    (store.WORKSPACE / "placement-runs" / run["checkpoint"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        PlacementPredictor(run["checkpoint"])


def test_diagnostics_explain_anchor_override_and_no_safe_tile():
    profile, obs = setup(["battle-ram", "cannon", "arrows", "fireball"])
    slot = profile.deck.index("battle-ram")
    legal = np.flatnonzero(visible_mask(obs, profile)[2 + slot * 576:2 + (slot + 1) * 576])
    prior = np.zeros(576)
    prior[19 * 18 + 14] = 100
    trace = {}
    choice = choose_tile("battle-ram", [3, 19], legal, obs, prior, diagnostics=trace)
    assert choice[0] == 19 * 18 + 3
    assert trace["top_alternatives"][0]["rejected_by"] == ["fixed_anchor_radius"]
    learned = choose_tile("battle-ram", [3, 19], legal, obs, np.zeros(576),
                          placement_scores=prior, mode="learned")
    assert learned[0] == 19 * 18 + 14
    assert choose_tile("battle-ram", [3, 19], [], obs, prior, diagnostics=trace) is None
    assert trace["decline_reason"] == "no_legal_nonspell_tiles"


def live_fixture():
    profile, obs = setup(["battle-ram", "cannon", "arrows", "fireball"])
    profile.placement_mode, profile.placement_max_entropy = "learned", .98
    obs.update(observation_age_seconds=.1, input_delay_seconds=.12)
    mask, scores = visible_mask(obs, profile), np.zeros(4610)
    trace = start_trace(profile.deck, scores, mask)
    action, _, _ = select(obs, profile, mask, scores, diagnostics=trace)
    logits = np.full(576, -50.)
    logits[19 * 18 + 14] = 0.
    predictor = SimpleNamespace(reference="synthetic", digest="synthetic",
                                scores=lambda *args: logits.copy())
    return profile, obs, mask, scores, trace, action, predictor


@pytest.mark.parametrize("mode", ["learned", "hybrid", "shadow", "baseline"])
def test_ranker_moves_only_tile_and_shadow_never_dispatches(mode):
    p, obs, mask, scores, trace, action, predictor = live_fixture()
    p.placement_mode = mode
    chosen, report = reposition(predictor, obs, p, action, mask, scores, trace)
    assert (chosen - 2) // 576 == (action - 2) // 576
    assert mask[chosen]
    if mode in ("shadow", "baseline"):
        assert chosen == action and not report["applied"]
    else:
        assert (chosen - 2) % 576 == 19 * 18 + 14 and report["applied"]
    assert reposition(predictor, obs, p, 0, mask, scores, trace)[0] == 0


@pytest.mark.parametrize("problem", ["stale", "no_model", "uncertain", "nan", "unsupported"])
def test_live_fallback_preserves_baseline(problem):
    p, obs, mask, scores, trace, action, predictor = live_fixture()
    if problem == "stale":
        obs["observation_age_seconds"] = .51
    elif problem == "no_model":
        predictor = None
    elif problem == "uncertain":
        predictor.scores = lambda *args: np.zeros(576)
    elif problem == "nan":
        predictor.scores = lambda *args: np.full(576, np.nan)
    else:
        def missing(*args):
            raise ValueError("unsupported card")
        predictor.scores = missing
    selected, report = reposition(predictor, obs, p, action, mask, scores, trace)
    assert selected == action and report["fallback"]


def test_confidence_in_rejected_tile_does_not_choose_arbitrary_safe_tile():
    p, obs = setup(["cannon", "battle-ram", "arrows", "fireball"],
                   enemies=[entity("hog-rider", 14, 20)], elixir=3)
    p.placement_mode = "learned"
    obs.update(observation_age_seconds=.1, input_delay_seconds=.12)
    mask, scores = visible_mask(obs, p), np.zeros(4610)
    trace = start_trace(p.deck, scores, mask)
    action, _, _ = select(obs, p, mask, scores, diagnostics=trace)
    logits = np.zeros(576)
    logits[20 * 18 + 14] = 100
    predictor = SimpleNamespace(reference="test", digest="test", scores=lambda *args: logits)
    selected, report = reposition(predictor, obs, p, action, mask, scores, trace)
    assert selected == action
    assert report["fallback"] == "uncertain_placement_distribution"
    assert report["normalized_entropy"] == pytest.approx(1.)


def test_learned_ranker_cannot_override_ranged_safety_or_building_geometry():
    p, obs = setup(["musketeer", "cannon", "arrows", "fireball"],
                   enemies=[entity("knight", 14, 20)])
    prior = np.zeros(576)
    prior[20 * 18 + 14] = 1000
    for card in ("musketeer", "cannon"):
        slot = p.deck.index(card)
        legal = np.flatnonzero(visible_mask(obs, p)[2 + slot * 576:2 + (slot + 1) * 576])
        choice = choose_tile(card, [8, 21], legal, obs, np.zeros(576),
                             threat=obs["entities"][0], placement_scores=prior, mode="learned")
        assert choice is not None and choice[0] != 20 * 18 + 14
        if card == "cannon":
            assert 6 <= choice[0] % 18 <= 11 and 19 <= choice[0] // 18 <= 24
        else:
            assert choice[1]["safety"]["allowed"]


def test_spell_ranker_preserves_predicted_hits_and_lethal_aim():
    p, obs = moving_cluster("arrows")
    mask, prior = visible_mask(obs, p), np.zeros(4610)
    trace = start_trace(p.deck, prior, mask)
    action, _, _ = select(obs, p, mask, prior, diagnostics=trace)
    proposal = next(t for t in trace["proposals"] if t.get("action_id") == action)
    scores = np.zeros(576)
    scores[0] = 100
    slot = sorted(p.deck).index("arrows")
    legal = np.flatnonzero(mask[2 + slot * 576:2 + (slot + 1) * 576])
    tile, details = rank_tile("arrows", obs, p, legal, np.zeros(576), scores, proposal, "learned")
    assert tile != 0 and details["constraint"] == "retain_every_baseline_predicted_target"
    proposal["reason"] = "Verified spell lethal"
    assert rank_tile("arrows", obs, p, legal, scores, scores, proposal, "learned")[0] is None


def test_preview_emits_json_safe_trace_and_missing_model_fallback(monkeypatch):
    model = preview(monkeypatch)
    p = general_profile()
    p.policy_strategy, p.positioning_strategy = "board_assisted", "threat_aware"
    obs = {"valid": True, "battle": True, "confidence": 1., "board_ready": True,
           "hand": p.cards, "elixir": 10., "entities": [],
           "clock": {"valid": True, "elapsed": 20, "remaining": 160}}
    decision = model.predict(obs, p)
    assert set(decision["placement_trace"]["cards"]) == set(p.deck)
    assert decision["placement_trace"]["dispatched_tile"] is None
    json.dumps(decision, allow_nan=False)
    p.placement_mode, p.placement_checkpoint = "shadow", "missing/best.pt"
    assert model.predict(obs, p)["placement_trace"]["ranker"]["load_error"]


def test_summary_deduplicates_actual_dispatches(tmp_path):
    session = tmp_path / "session-1"
    session.mkdir()
    decision = {"id": "1", "state": "dispatched_unconfirmed", "card": "battle-ram", "tile": [3, 19],
                "placement_trace": {"cards": {"battle-ram": {"model_top_legal_tiles": [{"tile": [14, 19]}]}}}}
    line = json.dumps({"decision": decision})
    (session / "events.jsonl").write_text(line + "\n" + line, encoding="utf-8")
    report = summarize_sessions(tmp_path)
    assert report["dispatches"] == 1
    assert report["by_card"]["battle-ram"]["model_top1_disagreements"] == 1


def test_actual_dispatch_populates_target_without_claiming_verified_landing():
    from test_autoplay import PERMISSION, ready
    controller = ready()
    controller.model.decision["placement_trace"] = {"dispatched_tile": None}
    dry = controller.step()
    assert dry["placement_trace"]["dispatched_tile"] is None
    controller.arm(PERMISSION, experimental=True)
    dispatched = controller.step()
    trace = dispatched["placement_trace"]
    assert trace["dispatched_card"] == "giant"
    assert trace["dispatched_tile"] == [7, 20] and trace["dispatch_frame_id"] == 1
    assert not trace["landing_position_verified"]


def test_trial_keeps_unassigned_and_mismatched_outcomes_unknown():
    plan = {"schema": "placement-live-trial-v1", "replay_model": "all/test/best.pt",
            "replay_sha256": "test", "placement_sha256": "test", "profile_sha256": "test",
            "source_sha256": {}, "schedule": [
                {"mode": "baseline", "session": None}, {"mode": "learned", "session": "missing"}]}
    report = trial_report(plan)
    assert report["arms"]["baseline"]["unassigned"] == 1
    assert report["arms"]["learned"]["protocol_mismatch"] == 1
    assert report["arms"]["learned"]["win_fraction_among_verified"] is None


def test_cli_preserves_existing_outputs(tmp_path):
    path = tmp_path / "existing.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["summarize", "--output", str(path)])


def test_train_does_not_substitute_action_history_for_boards():
    with pytest.raises(ValueError, match="Reviewed placement dataset required"):
        training.train(training.Config("missing-real-boards", steps=1, evaluate_every=1))
    assert not (store.WORKSPACE / "placement-runs").exists()


def test_trial_schedule_and_verified_denominators(tmp_path, monkeypatch):
    from royale.placement_experiments import trial_plan
    from test_scorecards import fixture
    profile = general_profile()
    profile.policy_strategy, profile.positioning_strategy = "board_assisted", "threat_aware"
    monkeypatch.setattr("royale.placement_model.PlacementPredictor", lambda _: SimpleNamespace(
        supported=set(profile.deck), digest="placement-hash"))
    replay = store.WORKSPACE / "multideck" / "runs" / "test" / "best.pt"
    replay.parent.mkdir(parents=True)
    replay.write_bytes(b"synthetic-test-model")
    plan = trial_plan(profile.model_dump(), "all/test/best.pt", "test/best.pt", 2, 57)
    assert len(plan["schedule"]) == 6
    assert {r["mode"] for r in plan["schedule"][:3]} == {"baseline", "learned", "hybrid"}
    for i, assignment in enumerate(plan["schedule"][:3]):
        directory = store.WORKSPACE / "sessions" / f"session-trial-{i}"
        session = fixture(directory, "win" if i == 0 else "loss")
        session.update(model=plan["replay_model"], replay_checkpoint_sha256=plan["replay_sha256"],
                       placement_checkpoint_sha256=plan["placement_sha256"],
                       placement_profile_sha256=plan["profile_sha256"], first_arm_elapsed=1.,
                       decision_settings={"placement_mode": assignment["mode"]},
                       source_files_at_start_sha256=plan["source_sha256"])
        store.atomic_json(directory / "session.json", session)
        assignment["session"] = directory.name
    result = trial_report(plan)
    assert sum(r["verified_games"] for r in result["arms"].values()) == 3
    assert sum(r["unassigned"] for r in result["arms"].values()) == 3
    plan["schedule"][-1]["session"] = plan["schedule"][0]["session"]
    with pytest.raises(ValueError, match="two trial assignments"):
        trial_report(plan)
