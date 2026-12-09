import cv2
import numpy as np
import pytest

from royale.board_vision import BoardPerception
from royale import store
from royale.learned_vision import UNITS, LearnedVision, canonical_card, ctc_read, decode_units
from royale.live_policy import conditional_scores, visible_mask
from royale.vision import Profile, battle_ready, critical_ready, save_templates


def profile():
    deck = ["archers", "arrows", "fireball", "giant", "knight", "mini-pekka", "minions", "musketeer"]
    return Profile(name="Synthetic learned-vision fixture", serial="127.0.0.1:16384",
                   width=300, height=600, arena=[(20, 20), (280, 20), (280, 450), (20, 450)],
                   slots=[(5 + i * 73, 490, 65, 65) for i in range(4)],
                   anchor=(80, 70, 40, 40), elixir=(30, 570, 240, 10),
                   cards=deck[:4], deck=deck, costs={c: 4 for c in deck},
                   spells=["arrows", "fireball"], vision_backend="learned",
                   timer_region=(180, 20, 60, 30), elixir_number_region=(10, 550, 20, 25))


def test_ctc_collapses_runs_but_preserves_repeated_separated_digits():
    p = np.full((6, 11), .001)
    p[np.arange(6), [2, 2, 0, 2, 1, 0]] = [.7, .95, .99, .91, .99, .99]
    result = ctc_read(p, "0123456789")
    assert result["text"] == "110" and result["score"] == pytest.approx(.91)
    p[3, 2] = .5
    assert ctc_read(p, "0123456789") is None
    p[3, 2] = float("nan")
    assert ctc_read(p, "0123456789") is None


def test_art_aliases_do_not_drop_distinct_cards():
    assert canonical_card("minipekka") == "mini-pekka"
    assert canonical_card("mini_pekka") == "mini-pekka"
    assert canonical_card("knight_ev1") == "knight-ev1"
    assert canonical_card("golden_knight") == "golden-knight"


def test_tile_decoder_preserves_side_feet_and_nearby_swarm_units():
    p = np.zeros((220, 64, 36), np.float32)
    offsets = np.zeros((2, 64, 36), np.float32)
    knight = 2 * UNITS.index("knight")
    p[knight, 40, 12] = .9
    p[knight, 40, 13] = .8  # duplicate within 0.6 tiles
    p[knight + 1, 40, 12] = .85  # opposing side must not be merged
    p[knight, 40, 15] = .75
    entities = decode_units(p, offsets, profile())
    assert len(UNITS) == 110 and len(entities) == 3
    assert entities[0]["team"] == "own" and entities[0]["tile"] == [5.5, 19.5]
    assert entities[1]["team"] == "enemy"
    assert all(e["position_reference"] == "learned_foot" for e in entities)
    with pytest.raises(ValueError):
        decode_units(p[:, :32], offsets, profile())


def test_missing_or_modified_weights_are_not_loaded(tmp_path):
    with pytest.raises(ValueError, match="verified vision models"):
        LearnedVision(tmp_path)


def test_learned_acceptance_is_not_fabricated_99_percent_confidence():
    obs = {"hand_source": "learned_embedding", "confidence": .8, "hand_accepted": True,
           "battle": True, "battle_score": .999, "elixir_verified": True}
    assert critical_ready(obs)
    for key in ("hand_accepted", "battle", "elixir_verified"):
        assert not critical_ready({**obs, key: False})
    assert not critical_ready({"confidence": .8})


def test_camera_effect_requires_independent_timer_corroboration():
    obs = {"battle": True, "battle_score": .98, "hand_source": "learned_embedding",
           "hand_accepted": True, "elixir_verified": True}
    assert not battle_ready(obs) and not critical_ready(obs)
    obs["battle_corroboration"] = {"timer_score": .999, "remaining": 140}
    assert battle_ready(obs) and critical_ready(obs)
    obs["battle_corroboration"]["timer_score"] = .95
    assert not battle_ready(obs)
    obs["battle_corroboration"] = {"timer_score": 1., "remaining": float("nan")}
    assert not battle_ready(obs)


class FakeVision:
    def __init__(self, cards):
        self.cards = cards

    def hand(self, image, p):
        return self.cards[:], [{"similarity": .85, "margin": .4} for _ in range(4)]

    def number(self, image, region, kind):
        return {"value": 170 if kind == "timer" else 8, "score": .95}

    def units(self, image, p, bars):
        return []


class ClockVision(FakeVision):
    phase, remaining = "regulation", 2
    timer_score, resource_score = .999, .999

    def number(self, image, region, kind):
        if kind == "timer":
            return {"value": self.remaining, "score": self.timer_score, "phase": self.phase}
        return {"value": 8, "score": self.resource_score}


@pytest.mark.parametrize("state,notice", [
    ("result", "Match finished"), ("lobby", "Lobby"),
    ("practice_menu", "Training Camp menu"), ("training_confirm", "Training Camp confirmation"),
    ("unknown", "Battle screen not recognized"), ("battle", "Battle screen not recognized"),
])
def test_reviewed_nonbattle_screen_labels_never_enable_gameplay(tmp_path, monkeypatch, state, notice):
    from types import SimpleNamespace
    p = profile()
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: FakeVision(p.cards))
    reader = BoardPerception(p, tmp_path)
    reader.screen_reader = SimpleNamespace(screen=lambda image: (state, (1, 1)))
    obs = reader.process(np.zeros((600, 300, 3), np.uint8), 1, 1.)
    assert notice in obs["reason"]
    assert not obs["battle"] and not obs["valid"] and not obs["board_ready"]
    assert not visible_mask(obs, p)[1:].any()
    assert obs["screen"] == ("unknown" if state == "battle" else state)


def test_clock_requires_explicit_overtime_and_never_jumps_back_to_regulation(tmp_path, monkeypatch):
    p = profile()
    vision = ClockVision(p.cards)
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(p, tmp_path)
    image = np.zeros((600, 300, 3), np.uint8)
    reader._hud(image, 1.)
    reader._hud(image, 1.5)
    assert reader.clock["elapsed"] == 178
    vision.remaining = 120
    reader._hud(image, 2.)
    reader._hud(image, 2.5)
    assert not reader.clock["valid"]
    vision.phase = "overtime"
    reader._hud(image, 3.)
    vision.remaining = 119
    reader._hud(image, 3.5)
    assert reader.clock["phase"] == "overtime" and reader.clock["elapsed"] == 181
    vision.phase = "regulation"
    reader._hud(image, 4.)
    assert not reader.clock["valid"]
    reader.reset()
    vision.remaining = 170
    reader._hud(image, 5.)
    reader._hud(image, 5.5)
    assert reader.clock["elapsed"] == 10


def test_overtime_without_time_left_anchor_needs_matching_visible_hud(tmp_path, monkeypatch):
    p = profile()
    vision = ClockVision(p.cards)
    vision.phase, vision.remaining = "overtime", 110
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(p, tmp_path)
    image = np.zeros((600, 300, 3), np.uint8)
    obs = reader.battle_frame(image, 1.)
    assert obs["battle"] and obs["battle_corroboration"]["phase"] == "overtime"
    vision.cards = [None] * 4
    assert not reader.battle_frame(image, 1.5)["battle"]


def test_end_of_regulation_transition_preserves_state_but_never_allows_input(tmp_path, monkeypatch):
    p = profile()
    vision = ClockVision(p.cards)
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(p, tmp_path)
    image = np.zeros((600, 300, 3), np.uint8)
    reader._hud(image, .5)
    reader._hud(image, 1.)
    reader.last_battle_captured = 1.
    vision.timer_score = .964
    for frame, captured in enumerate((1.3, 1.6, 1.9), 1):
        obs = reader.process(image, frame, captured)
        assert obs["battle_transition"] and not obs["battle"] and not obs["valid"]
        assert not visible_mask(obs, p)[1:].any()
        assert reader.clock_remaining == 2
    obs = reader.process(image, 4, 3.1)
    assert not obs.get("battle_transition") and reader.clock_remaining is None


def test_transition_requires_recent_end_clock_and_full_visible_hand(tmp_path, monkeypatch):
    p = profile()
    vision = ClockVision(p.cards)
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(p, tmp_path)
    image = np.zeros((600, 300, 3), np.uint8)
    assert not reader.battle_frame(image, 1.).get("battle_transition")
    reader.clock_remaining, reader.last_battle_captured = 2, 1.
    vision.cards = [None] * 4
    assert not reader.battle_frame(image, 1.3).get("battle_transition")
    vision.cards = p.cards
    vision.resource_score = .7
    assert not reader.battle_frame(image, 1.3).get("battle_transition")
    vision.resource_score = .999
    vision.remaining = 150
    assert not reader.battle_frame(image, 1.3).get("battle_transition")


def test_learned_board_requires_stable_hand_and_temporal_elixir(tmp_path, monkeypatch):
    p = profile()
    image = np.random.default_rng(19).integers(0, 255, (600, 300, 3), dtype=np.uint8)
    save_templates(image, p, tmp_path)
    vision = FakeVision(p.cards)
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(p, tmp_path)
    first = reader.process(image, 1, 1.)
    second = reader.process(image, 2, 1.5)
    assert not first["valid"] and second["valid"] and second["board_ready"]
    assert second["confidence"] == .85 and second["elixir"] == 8
    assert visible_mask(second, p)[2:].any()
    vision.cards = ["minions", *p.cards[1:]]
    assert not reader.process(image, 3, 2.)["valid"]
    assert reader.process(image, 4, 2.5)["valid"]
    menu = reader.process(np.zeros_like(image), 5, 3.)
    assert not menu["valid"] and not menu["battle"] and not menu["board_ready"]
    assert not visible_mask(menu, p)[1:].any()


def test_live_perception_skips_unit_health_but_keeps_tower_ocr(tmp_path, monkeypatch):
    p = profile()
    p.tower_regions = {"own_left": (20, 100, 40, 30)}
    image = np.random.default_rng(19).integers(0, 255, (600, 300, 3), dtype=np.uint8)
    save_templates(image, p, tmp_path)
    vision = FakeVision(p.cards)
    def units(frame, calibration, bars):
        assert bars == []
        return [{"card": "knight", "team": "own", "tile": [8., 20.],
                 "confidence": .9, "health_fraction": .7}]
    vision.units = units
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    monkeypatch.setattr("royale.board_vision.unit_markers",
                        lambda *_: pytest.fail("Learned detection must not scan unit bars"))
    reader = BoardPerception(p, tmp_path)
    first = reader.process(image, 1, 1.)
    observed = reader.process(image, 2, 1.5)
    assert observed["board_ready"]
    assert observed["towers"]["own_left"]["hp"] == 8
    assert observed["towers"]["own_left"]["valid"]
    tracked = observed["entities"][0]
    assert tracked["track_id"] == first["entities"][0]["track_id"]
    assert tracked["tile"] == [8., 20.] and tracked["motion_samples"] == 2
    assert tracked["health_fraction"] is None
    assert "health_observed_at" not in tracked
    assert observed["board_coverage"]["unit_health_tracking"] == "disabled"
    assert observed["board_coverage"]["tower_hp_known"] == 1
    assert "unmatched_healthbars" not in observed


def test_elixir_gap_never_reuses_value_but_preserves_recent_comparison(tmp_path, monkeypatch):
    vision = FakeVision(profile().cards)
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(profile(), tmp_path)
    image = np.zeros((600, 300, 3), np.uint8)
    def read(value, timestamp):
        vision.number = lambda *args: None if value is None else {"value": value, "score": .999}
        reader._resource(image, timestamp)
        return reader.number_elixir
    assert read(4, 1.) is None
    assert read(None, 1.2) is None
    assert reader.elixir_reading is None
    assert read(4, 1.4) == 4
    assert read(3, 1.6) is None
    assert read(None, 1.8) is None
    assert read(3, 2.) == 3
    assert read(3, 4.1) is None  # Old evidence expires.
    reader.reset()
    assert read(3, 4.3) is None


def test_no_forced_deck_assignment_for_unknown_or_ambiguous_art():
    vision = object.__new__(LearnedVision)
    vision.names = ["archers", "arrows", "fireball", "giant", "blank", "knight"]
    vision.vectors = np.eye(6, dtype=np.float32)
    # A strong out-of-deck Knight must be rejected, not forcibly called Giant.
    embeddings = np.stack([vision.vectors[i] for i in [0, 1, 4, 5]])
    vision.run = lambda name, crops: [embeddings.copy()]
    p = profile()
    p.deck = ["archers", "arrows", "fireball", "giant", "minions", "musketeer", "goblins", "witch"]
    hand, _ = vision.hand(np.zeros((600, 300, 3), np.uint8), p)
    assert hand == ["archers", "arrows", None, None]


def test_legality_conditions_placement_but_preserves_learned_play_gate():
    probabilities = np.array([.4, 0, .1, .2, .3])
    with np.errstate(divide="ignore"):
        scores = np.log(probabilities)
    mask = np.array([True, False, False, True, False])
    conditioned = conditional_scores(scores, mask)
    assert np.exp(conditioned[0]) == pytest.approx(.4)
    assert np.exp(conditioned[3]) == pytest.approx(.6)
    assert np.isneginf(conditioned[[1, 2, 4]]).all()
    mask[3] = False
    assert np.isneginf(conditional_scores(scores, mask)[1:]).all()
    with pytest.raises(ValueError):
        conditional_scores(np.array([float("nan")]), np.array([True]))


def test_local_prototypes_require_reviewed_identity_and_image_integrity(tmp_path):
    vision = object.__new__(LearnedVision)
    vision.names = ["mini-pekka", "witch"]
    vision.vectors = np.eye(2, dtype=np.float32)
    vision.run = lambda name, images: [np.array([[.6, .8]], np.float32)]
    with pytest.raises(ValueError, match="reviewed"):
        vision.add_prototypes(tmp_path, ["mini-pekka"])
    image = np.ones((72, 56, 3), np.uint8) * 100
    cv2.imwrite(str(tmp_path / "sample.png"), image)
    manifest = {"label_kind": "visually_reviewed_calibration",
                "samples": [{"card": "mini-pekka", "image": "sample.png",
                             "source_sha256": "synthetic-test-only",
                             "sha256": store.sha256(tmp_path / "sample.png")}]}
    store.atomic_json(tmp_path / "card-prototypes.json", manifest)
    vision.add_prototypes(tmp_path, ["mini-pekka"])
    assert vision.names == ["mini-pekka", "witch", "mini-pekka"]
    assert vision.vectors.shape == (3, 2)
    cv2.imwrite(str(tmp_path / "sample.png"), image // 2)
    with pytest.raises(ValueError, match="integrity"):
        vision.add_prototypes(tmp_path, ["mini-pekka"])


@pytest.mark.parametrize("primary,alternate,maximum,expected", [
    (None, 1624, None, 1624),
    (1512, None, None, 1512),
    (1512, 1512, None, 1512),
    (1512, 1624, None, None),
    (1512, None, 1400, None),
    (None, None, None, None),
])
def test_tower_label_variants_require_agreement_and_temporal_confirmation(
        tmp_path, monkeypatch, primary, alternate, maximum, expected):
    p = profile()
    original, variant = (20, 100, 40, 30), (20, 140, 40, 30)
    p.tower_regions = {"enemy_left": original}
    p.tower_number_regions = {"enemy_left": [variant]}
    p.tower_max_hp = {} if maximum is None else {"enemy_left": maximum}
    vision = FakeVision(p.cards)
    def number(image, region, kind):
        value = primary if region == original else alternate if region == variant else 170
        return None if value is None else {"value": value, "score": .999}
    vision.number = number
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(p, tmp_path)
    image = np.zeros((600, 300, 3), np.uint8)
    reader._hud(image, 1.)
    assert "enemy_left" not in reader.towers
    reader._hud(image, 1.4)
    if expected is None:
        assert "enemy_left" not in reader.towers
    else:
        assert reader.towers["enemy_left"]["hp"] == expected
        assert reader.towers["enemy_left"]["max_hp"] == maximum
        assert reader.towers["enemy_left"]["valid"]
        assert not reader.towers["enemy_left"]["destroyed"]


@pytest.mark.parametrize("variants", [
    {"enemy_left": [(290, 100, 40, 30)]},
    {"unknown_tower": [(20, 100, 40, 30)]},
    {"enemy_left": []},
    {"enemy_left": [(20, 100, 40, 30)] * 4},
])
def test_tower_label_variants_are_bounded_calibration_regions(variants):
    values = profile().model_dump()
    values.update(tower_regions={"enemy_left": (20, 100, 40, 30)}, tower_number_regions=variants)
    with pytest.raises(ValueError):
        Profile(**values)
