import copy
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from royale import store
from royale.board_tactics import select
from royale.decision_timing import DecisionTiming
from royale.live_policy import decode, visible_mask
from royale.outcomes import ResultReader, classify_play_again
from royale.placement_diagnostics import start_trace
from royale.placement_model import PlacementRanker, features
from royale.placement_review import export, readiness
from test_action_confirmation import ANIMATION, clock, dispatched, observe
from test_board_tactics import entity
from test_live_general import general_profile
from test_model_advice import advice_setup, decide, model_scores


@pytest.mark.parametrize("units", [("princess", "knight"), ("skeleton-dragon", "skeleton-dragon")])
def test_fireball_values_real_detected_support_groups(units):
    p, obs = advice_setup(entities=[entity(u, 3 + i, 13) for i, u in enumerate(units)])
    result, _, _, trace = decide(p, obs, model_scores(p, obs, "fireball"))
    assert result[0] == "fireball"
    assert trace["spells"]["fireball"]["proposed"] > 0
    assert trace["spells"]["fireball"]["best_value"] >= 4


def test_fireball_motion_rejection_is_explained_and_not_relaxed():
    p, obs = advice_setup(entities=[{**entity("wizard", 3, 13), "motion_samples": 1}])
    result, _, _, trace = decide(p, obs, model_scores(p, obs, "fireball"))
    assert result[0] != "fireball"
    assert trace["spells"]["fireball"]["rejected_motion"] == 1


def hog_state(elixir=6, enemies=(), own=()):
    p = general_profile().with_deck(["hog-rider", "musketeer", "valkyrie", "fireball",
                                     "arrows", "skeletons", "electro-spirit", "cannon"])
    p.deck = sorted(p.deck)
    p.model_advice_weight = 2.
    p.positioning_strategy = "threat_aware"
    obs = {"valid": True, "battle": True, "board_ready": True, "confidence": 1.,
           "hand": ["hog-rider", "fireball", "arrows", "skeletons"], "elixir": elixir,
           "clock": {"valid": True, "elapsed": 30}, "events": [], "entities": [*enemies, *own]}
    return p, obs


def test_hog_can_join_verified_surviving_support_without_waiting_for_six_elixir():
    ally = {**entity("valkyrie", 3, 21, "own"), "track_age_seconds": 2}
    p, obs = hog_state(5, own=[ally])
    result, reason, _, _ = decide(p, obs, model_scores(p, obs, "hog-rider", play=.01))
    assert result[0] == "hog-rider" and "Counterpush" in reason


@pytest.mark.parametrize("blocker", ["urgent", "building", "unaffordable", "fresh_ally", "own_building"])
def test_hog_counterpush_keeps_defense_and_reserve_guards(blocker):
    ally = {**entity("valkyrie", 3, 21, "own"), "track_age_seconds": 2}
    p, obs = hog_state(5, own=[ally])
    if blocker == "urgent":
        obs["entities"].append(entity("giant", 3, 23))
    elif blocker == "building":
        obs["entities"].append(entity("cannon", 7, 11))
    elif blocker == "unaffordable":
        obs["elixir"] = 3
    elif blocker == "fresh_ally":
        ally["track_age_seconds"] = .1
    else:
        ally.update(card="cannon", unit="cannon")
    assert decide(p, obs, model_scores(p, obs, "hog-rider", play=.01))[0][0] != "hog-rider"


def test_sustained_safe_pressure_releases_wait_without_overriding_new_threat():
    p, obs = hog_state()
    scores = model_scores(p, obs, "hog-rider", play=.01)
    assert decide(p, obs, scores)[0][0] is None
    obs["decision_timing"] = {"safe_pressure_wait_seconds": 2.1}
    assert decide(p, obs, scores)[0][0] == "hog-rider"
    obs["entities"] = [entity("giant", 3, 21)]
    assert decide(p, obs, scores)[0][0] != "hog-rider"


def test_projectile_does_not_invent_a_defensive_troop_threat():
    p, obs = hog_state(enemies=[entity("giant-snowball", 3, 22)])
    obs["decision_timing"] = {"safe_pressure_wait_seconds": 3}
    result, _, _, trace = decide(p, obs, model_scores(p, obs, "hog-rider", play=.01))
    assert result[0] == "hog-rider" and trace["pressure"]["home_threats"] == 0


def test_spend_and_departure_confirm_early_but_unreadable_hand_cannot_dispatch(clock):
    c = dispatched()
    observe(c, clock, ANIMATION, elixir=3.)
    assert c.pending and not c.confirmed
    c.confirm()
    assert c.pending and not c.confirmed
    observe(c, clock, ANIMATION, elixir=3.)
    assert c.pending is None and c.confirmed == 1
    assert c.last_decision["confirmation"]["source"] == "observed_spend_and_slot_departure"
    c.step()
    assert len(c.adapter.commands) == 1


@pytest.mark.parametrize("elixir,hand", [
    (4., ANIMATION), (None, ANIMATION), (3., [None, "fireball", None, "archers"]),
    (3., ["knight", "arrows", None, "archers"]),
])
def test_early_confirmation_needs_full_spend_and_three_untouched_slots(clock, elixir, hand):
    c = dispatched()
    observe(c, clock, hand, elixir=elixir)
    observe(c, clock, hand, elixir=elixir)
    assert c.pending and c.confirmed == 0


def test_time_metrics_exclude_unknown_state_and_long_gaps():
    timing = DecisionTiming()
    for i in range(5):
        obs = {"valid": True, "battle": True, "frame_id": i, "elixir": 10,
               "clock": {"valid": True, "elapsed": 30 + i / 2}}
        decision = {"frame_id": i, "action_id": 0, "placement_trace": {"pressure": {"pressure_available": True}}}
        timing.observe(obs, i / 2, decision)
    assert timing.summary()["observed_elixir_cap_seconds"] == 2.
    assert timing.summary()["cap_wait_seconds"] == 2.
    assert timing.context(2.)["safe_pressure_wait_seconds"] == 2.
    assert timing.context(4.)["safe_pressure_wait_seconds"] == 0.
    timing.observe({"valid": False}, 2.5)
    assert timing.summary()["unknown_state_seconds"] == .5
    timing.observe(obs, 10.)
    assert timing.summary()["observation_gaps_excluded"] == 1


def test_sequential_wait_context_releases_only_after_two_observed_seconds():
    timing = DecisionTiming()
    p, obs = hog_state()
    scores = model_scores(p, obs, "hog-rider", play=.01)
    for frame_id in range(5):
        captured = frame_id * .5
        obs.update(frame_id=frame_id, decision_timing=timing.context(captured))
        choice, _, _, trace = decide(p, obs, scores)
        assert choice[0] == ("hog-rider" if captured == 2. else None)
        decision = {"frame_id": frame_id, "action_id": 0 if choice[0] is None else 2,
                    "placement_trace": trace}
        timing.observe(obs, captured, decision)
    assert timing.summary()["wait_seconds"] == 2.
    assert timing.context(2.5)["safe_pressure_wait_seconds"] == 0.


def test_unknown_frame_resets_threat_response_and_does_not_invent_missed_window():
    timing = DecisionTiming()
    threat = {**entity("knight", 3, 23), "track_id": 1}
    _, obs = hog_state(enemies=[threat])
    obs["frame_id"] = 1
    decision = {"frame_id": 1, "action_id": 0,
                "placement_trace": {"pressure": {"counterpush_available": True}}}
    timing.observe(obs, 0., decision)
    timing.observe({"valid": False, "frame_id": 2}, .5)
    assert not timing.threats
    assert timing.summary()["closed_unplayed_windows"] == 0
    obs["frame_id"] = 3
    timing.observe(obs, 1., {"frame_id": 3, "action_id": 2, "card": "musketeer",
                           "tile": [3, 27], "state": "dispatched_unconfirmed"})
    assert timing.summary()["defensive_response_p50_seconds"] == 0.


def test_result_evidence_is_saved_even_when_regular_frames_are_disabled(tmp_path):
    from royale.emulator import Frame
    from test_outcomes import ready
    controller = ready(tmp_path)
    controller.record_frames = False
    controller.observe_result(controller.frame, {"battle": False})
    directory = store.WORKSPACE / "sessions" / controller.session_id / "observations"
    assert (directory / "000001-result_candidate.json").exists()
    controller.last_result_check = 0
    controller.observe_result(Frame(2, 2., controller.frame.image), {"battle": False})
    assert (directory / "000002-result.json").exists()
    assert store.sha256(directory / "000002.jpg") == controller.match_result["image_sha256"]


def test_perception_reports_hand_hud_and_unit_compute_separately(tmp_path, monkeypatch):
    from royale.board_vision import BoardPerception
    from royale.vision import save_templates
    from test_learned_vision import FakeVision, profile
    p = profile()
    image = np.random.default_rng(19).integers(0, 255, (600, 300, 3), dtype=np.uint8)
    save_templates(image, p, tmp_path)
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: FakeVision(p.cards))
    reader = BoardPerception(p, tmp_path)
    reader.process(image, 1, 1.)
    observation = reader.process(image, 2, 1.5)
    assert observation["valid"]
    stages = observation["perception_stages"]
    assert set(stages) == {"battle_gate_ms", "hand_recognition_ms", "hud_recognition_ms", "unit_detection_ms"}
    assert all(0 <= milliseconds <= observation["perception_ms"] + .01 for milliseconds in stages.values())


def test_partial_rematch_word_requires_independent_result_layout_evidence():
    from test_play_again import observed_result_lines
    lines = observed_result_lines()
    lines[1][1], lines[1][2] = "Pla", ".735"
    assert classify_play_again(lines, (1600, 900, 3)) is None
    assert classify_play_again(lines, (1600, 900, 3), verified_result_layout=True)


def test_result_templates_accept_rematch_only_after_matching_winner_and_versus(tmp_path):
    rng = np.random.default_rng(8)
    patches = {"winner": rng.integers(0, 255, (30, 80, 3), np.uint8),
               "versus": rng.integers(0, 255, (20, 40, 3), np.uint8),
               "ok": rng.integers(0, 255, (40, 60, 3), np.uint8)}
    manifest = {"label_kind": "visually_reviewed_result_layout", "reference_size": [300, 600]}
    for name, patch in patches.items():
        path = tmp_path / f"{name}.png"
        cv2.imwrite(str(path), patch)
        manifest[name] = {"image": path.name, "sha256": store.sha256(path)}
    manifest["winner"]["search"] = [50, 40, 200, 400]
    manifest["versus"]["search"] = [80, 220, 140, 80]
    manifest["ok"]["region"] = [100, 530, 60, 40]
    store.atomic_json(tmp_path / "result-templates.json", manifest)
    reader = ResultReader(tmp_path)
    reader.rematch_reader = SimpleNamespace(read=Mock(return_value={"target": [100, 550], "score": .72}))
    image = np.zeros((600, 300, 3), np.uint8)
    image[350:380, 100:180] = patches["winner"]
    image[250:270, 110:150] = patches["versus"]
    assert reader.read(image)["outcome"] == "win"
    assert reader.read(image)["terminal_button"] == "play_again"
    image[250:270, 110:150] = 0
    assert reader.read(image) is None


def test_board_model_distinguishes_unknown_motion_from_observed_stationary_troop():
    p, obs = hog_state(own=[entity("musketeer", 3, 25, "own")])
    obs["clock"]["remaining"] = 150
    unknown = features(obs, p, "musketeer", extended=True)
    obs["entities"][0].update(motion_samples=3, velocity=[0., 0.])
    known = features(obs, p, "musketeer", extended=True)
    assert unknown["entities"].shape == (32, 16)
    assert unknown["entities"][0, 10] == 0 and known["entities"][0, 10] == 1
    torch.manual_seed(12)
    model = PlacementRanker(32, 16).eval()
    x = {k: torch.as_tensor(v)[None] for k, v in unknown.items()}
    y = {k: torch.as_tensor(v)[None] for k, v in known.items()}
    with torch.no_grad():
        assert not torch.equal(model(x), model(y))
    changed = copy.deepcopy(obs)
    changed["entities"].append(entity("knight", 3, 21))
    z = features(changed, p, "musketeer", extended=True)
    with torch.no_grad():
        assert not torch.equal(model(y), model({k: torch.as_tensor(v)[None] for k, v in z.items()}))


def test_musketeer_review_export_never_self_labels_autoplay(tmp_path):
    directory = store.WORKSPACE / "sessions/session-review"
    observations = directory / "observations"
    observations.mkdir(parents=True)
    store.atomic_json(directory / "session.json", {"authorization": "Synthetic permitted test fixture"})
    image = observations / "000001.jpg"
    cv2.imwrite(str(image), np.full((20, 20, 3), 127, np.uint8))
    obs = {"battle": True, "clock": {"valid": True, "elapsed": 20},
           "hand": ["musketeer"], "entities": [entity("knight", 3, 21)]}
    store.atomic_json(observations / "000001-before.json", {
        "observation": obs, "decision": {"card": "musketeer"}, "frame_id": 1,
        "image": image.name, "image_sha256": store.sha256(image)})
    result = export(limit=4, sessions=1)
    assert result["cases"] == 1 and not result["training_eligible"]
    queue = store.read_json(store.WORKSPACE / "review-queues" / result["id"] / "review.json")
    assert queue["cases"][0]["reviewer"] is None
    assert queue["cases"][0]["expert_action"] is None
    assert not readiness()["board_training_ready"]
