import asyncio
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from textual.widgets import Input, Static

from royale import store
from royale.board_vision import BoardPerception
from royale.cards import CARDS, base_card, deck_identity
from royale.console_service import ConsoleService
from royale.deck_detection import DeckDetection
from royale.emulator import Controller, Frame
from royale.learned_vision import LearnedVision
from royale.live_policy import visible_mask
from royale.terminal import OracleTerminal
from royale.vision import Profile


STARTER = ["archers", "arrows", "fireball", "giant", "knight", "mini-pekka", "minions", "musketeer"]
CURRENT = ["skeletons", *STARTER[1:]]


def profile(deck=None):
    deck = deck or STARTER
    return Profile(name="Deck detection test", serial="127.0.0.1:16384", width=300, height=600,
                   arena=[(20, 20), (280, 20), (280, 450), (20, 450)],
                   slots=[(5 + i * 73, 490, 65, 65) for i in range(4)],
                   next_card_region=(5, 560, 20, 30),
                   anchor=(80, 70, 40, 40), elixir=(30, 570, 240, 10),
                   cards=deck[:4], deck=deck)


def evidence(card, deck=STARTER, **overrides):
    return {"card": base_card(card), "observed_art": card, "deck_card": deck_identity(card, deck),
            "similarity": .9, "margin": .3, "recognized": True, **overrides}


def complete():
    detector = DeckDetection()
    for i, hand in enumerate((CURRENT[:4], CURRENT[:4], CURRENT[4:], CURRENT[4:]), 1):
        result = detector.observe([evidence(c) for c in hand], None, i * .2)
    return result


@pytest.mark.parametrize("card", sorted(CARDS))
def test_every_card_form_recognizes_in_hand_next_preview_and_deck_suggestion(card):
    deck = [card, *[c for c in STARTER if base_card(c) != base_card(card)][:7]]
    p = profile(deck)
    vision = object.__new__(LearnedVision)
    vision.names = [*deck, "blank"]
    vision.vectors = np.eye(9, dtype=np.float32)
    vision.run = lambda name, crops: [vision.vectors[:len(crops)].copy()]
    image = np.zeros((600, 300, 3), np.uint8)
    hand, readings = vision.hand(image, p)
    assert hand == deck[:4]
    assert vision.next_card(image, p)["observed_art"] == card
    detector = DeckDetection()
    assert detector.observe(readings, None, 1.)["cards"] == []
    assert card in detector.observe(readings, None, 1.2)["cards"]


def test_detection_uses_next_card_but_never_fills_unseen_slots_from_configured_deck():
    detector = DeckDetection()
    readings = [evidence(c) for c in CURRENT[:4]]
    for captured in (1., 1.2):
        result = detector.observe(readings, evidence("knight"), captured)
    assert result["cards"] == sorted(CURRENT[:5])
    assert not result["complete"] and not result["conflict"]
    assert complete()["cards"] == sorted(CURRENT)
    assert complete()["complete"]


@pytest.mark.parametrize("bad", [
    {"recognized": False}, {"similarity": .64}, {"margin": .09},
    {"similarity": float("nan")}, {"margin": float("inf")}, {"card": "blank"},
])
def test_uncertain_or_placeholder_cards_do_not_enter_detected_deck(bad):
    detector = DeckDetection()
    readings = [{**evidence("skeletons"), **bad}, *[evidence(c) for c in STARTER[1:4]]]
    detector.observe(readings, None, 1.)
    result = detector.observe(readings, None, 1.2)
    assert "skeletons" not in result["cards"] and len(result["cards"]) == 3


def test_stability_requires_same_slot_recent_consecutive_frames_and_no_duplicates():
    readings = [evidence(c) for c in CURRENT[:4]]
    for next_readings, preview, timestamp in (
        (readings, None, 4.), (readings[::-1], None, 1.2),
        ([readings[0]] * 4, readings[0], 1.2),
    ):
        detector = DeckDetection()
        detector.observe(readings, None, 1.)
        assert not detector.observe(next_readings, preview, timestamp)["cards"]
    detector = DeckDetection()
    detector.observe(readings, None, 1.)
    detector.observe([], None, 1.1)
    assert not detector.observe(readings, None, 1.2)["cards"]


def test_conflicting_ninth_card_blocks_suggestion_until_match_reset():
    detector = DeckDetection()
    for i, hand in enumerate((CURRENT[:4], CURRENT[:4], CURRENT[4:], CURRENT[4:]), 1):
        result = detector.observe([evidence(c) for c in hand], None, i * .2)
    assert result["complete"]
    for captured in (1., 1.2):
        result = detector.observe([evidence(c) for c in STARTER[:4]], None, captured)
    assert result["conflict"] and not result["complete"]
    detector.reset()
    assert not detector.observe([evidence(c) for c in CURRENT[:4]], None, 2.)["cards"]


def test_perception_detects_changed_deck_without_unlocking_mismatched_hand(tmp_path, monkeypatch):
    p = profile()
    p.vision_backend = "learned"
    cards, preview = CURRENT[:4], CURRENT[4]
    vision = SimpleNamespace(
        hand=lambda *_: ([deck_identity(c, p.deck) for c in cards], [evidence(c) for c in cards]),
        next_card=lambda *_: evidence(preview),
        number=lambda *_: {"value": 10, "score": .99}, units=lambda *_: [])
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(p, tmp_path)
    reader.battle_frame = lambda *_: {"battle": True, "valid": False, "battle_score": 1}
    image = np.zeros((600, 300, 3), np.uint8)
    for frame in (1, 2):
        reader.process(image, frame, frame * .2)
    cards, preview = [CURRENT[0], *CURRENT[5:]], CURRENT[4]
    for frame in (3, 4):
        obs = reader.process(image, frame, frame * .2)
    assert obs["detected_deck"]["cards"] == sorted(CURRENT)
    assert obs["detected_deck"]["complete"]
    assert "deck sync" in obs["reason"]
    assert obs["reason"].startswith("Deck reading uncertain:")
    assert "Waiting for a matching hand" in obs["reason"]
    assert obs["deck_mismatch"] == ["skeletons"] and obs["hand"][0] is None
    assert not obs["valid"] and not visible_mask(obs, p)[1:].any()
    reader.battle_frame = lambda *_: {"battle": False, "valid": False}
    for frame in (5, 6, 7):
        reader.process(image, frame, frame * .2)
    assert not reader.deck_detection.seen


def controller(tmp_path):
    c = Controller()
    c.profile, c.profile_dir = profile(), tmp_path
    c.frame = Frame(1, time.monotonic(), np.zeros((600, 300, 3), np.uint8))
    c.observation = {"battle": True, "frame_id": 1, "detected_deck": complete()}
    c.model, c.model_family = Mock(), "all"
    return c


def test_sync_saves_changed_deck_and_clears_state_without_resuming_inputs(tmp_path, monkeypatch):
    c = controller(tmp_path)
    c.armed = c.running = True
    c.autoplay_authorization, c.autoplay_paused = "synthetic permission", False
    monkeypatch.setattr("royale.emulator.BoardPerception", Mock())
    service = ConsoleService(controller=c)
    result = service.execute("deck sync")
    assert c.profile.deck == sorted(CURRENT) and c.profile.costs["skeletons"] == 1
    assert "archers" not in c.profile.costs and c.profile.spells == ["arrows", "fireball"]
    assert c.profile.next_card_region == (5, 560, 20, 30)
    assert store.read_json(tmp_path / "profile.json")["deck"] == sorted(CURRENT)
    assert not c.armed and not c.running and c.autoplay_paused
    assert c.observation is None and c.last_decision is None
    c.model.validate_profile.assert_called_once()
    assert "paused" in result[-1]
    service.close()


@pytest.mark.parametrize("problem", ["stale", "frame", "menu", "partial", "conflict", "source", "model"])
def test_sync_rejects_incomplete_stale_conflicting_or_unsupported_decks(tmp_path, problem):
    c = controller(tmp_path)
    old = c.profile
    if problem == "stale":
        c.frame.captured -= 3
    elif problem == "frame":
        c.observation["frame_id"] = 2
    elif problem == "menu":
        c.observation["battle"] = False
    elif problem == "partial":
        c.observation["detected_deck"].update(complete=False, cards=CURRENT[:5])
    elif problem == "conflict":
        c.observation["detected_deck"]["conflict"] = True
    elif problem == "source":
        c.observation["detected_deck"]["source"] = "unconfirmed"
    else:
        c.model.validate_profile.side_effect = ValueError("Absent from model")
    with pytest.raises(ValueError):
        c.sync_deck()
    assert c.profile is old and not (tmp_path / "profile.json").exists()


def test_deck_editor_prefills_detected_cards_and_shows_recognized_mismatch(tmp_path):
    async def scenario():
        app = OracleTerminal(poll=False)
        app.service.controller = controller(tmp_path)
        c = app.service.controller
        c.observation.update(hand=[None, "arrows", "fireball", "giant"],
                             hand_evidence=[evidence(c) for c in CURRENT[:4]])
        async with app.run_test(size=(120, 40)) as pilot:
            app.render_telemetry(c.status())
            assert "skeletons*" in str(app.query_one("#history", Static).render())
            c.frame.captured = time.monotonic()
            await pilot.press("d")
            assert app.screen.query_one(Input).value == ",".join(sorted(CURRENT))
            assert not c.armed and c.autoplay_paused
            await pilot.press("escape")
            assert c.profile.deck == STARTER
    asyncio.run(scenario())


def test_next_card_region_is_optional_and_validated():
    p = profile().model_dump()
    assert Profile(**{**p, "next_card_region": None}).next_card_region is None
    with pytest.raises(ValueError, match="outside frame"):
        Profile(**{**p, "next_card_region": [290, 580, 20, 30]})
