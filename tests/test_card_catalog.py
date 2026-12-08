import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from textual.widgets import Input

from royale import store
from royale.board_tactics import select
from royale.cards import (BASE_CARDS, CARDS, CHAMPIONS, EVOLUTIONS, HEROES, base_card,
                          canonical_card, play_details, validate_deck)
from royale.console_service import ConsoleService
from royale.emulator import Controller
from royale.learned_vision import LearnedVision
from royale.live_policy import AllDeckPreview, decode, visible_mask
from royale.terminal import Form, OracleTerminal
from royale.vision import Profile

STARTER = ["archers", "arrows", "fireball", "giant", "knight", "mini-pekka", "minions", "musketeer"]


def profile(card="goblins"):
    deck = [card, *[c for c in STARTER if base_card(c) != base_card(card)][:7]]
    return Profile(name="Card coverage fixture", serial="127.0.0.1:16384", width=300, height=600,
                   arena=[(20, 20), (280, 20), (280, 450), (20, 450)],
                   slots=[(5 + i * 73, 490, 65, 65) for i in range(4)],
                   anchor=(80, 70, 40, 40), elixir=(30, 570, 240, 10),
                   cards=deck[:4], deck=deck, policy_strategy="board_assisted")


def observation(p):
    return {"valid": True, "battle": True, "board_ready": True, "confidence": 1.,
            "hand": p.cards, "elixir": 10., "entities": [],
            "clock": {"valid": True, "elapsed": 30, "remaining": 150}, "events": []}


def card_mask(mask, p, card):
    start = 2 + sorted(p.deck).index(card) * 576
    return mask[start:start + 576].reshape(32, 18)


def test_complete_catalog_and_current_costs():
    assert (len(BASE_CARDS), len(EVOLUTIONS), len(HEROES), len(CHAMPIONS)) == (123, 45, 18, 8)
    assert len(CARDS) == 186
    assert CARDS["goblins"].cost == CARDS["goblins-hero"].cost == 2
    assert CARDS["ronin"].cost == CARDS["void"].cost == 5
    assert CARDS["goblin-hut"].cost == 4
    assert CARDS["spirit-empress"].cost == 6
    assert CARDS["minion-giant"].cost == 4
    assert not {"blank", "tower-princess", "super-knight"} & CARDS.keys()


@pytest.mark.parametrize("name,expected", [
    ("Mini P.E.K.K.A", "mini-pekka"), ("P.E.K.K.A", "pekka"),
    ("knight_ev1", "knight-ev1"), ("knight-evolution", "knight-ev1"),
    ("goblins_hero", "goblins-hero"), ("snowball", "giant-snowball"),
])
def test_canonical_forms_preserve_identity(name, expected):
    assert canonical_card(name) == expected


@pytest.mark.parametrize("card", sorted(CARDS))
def test_every_catalog_card_has_profile_mask_and_tactical_support(card):
    p = profile(card)
    assert p.costs[card] == CARDS[card].cost
    obs = observation(p)
    mask = visible_mask(obs, p)
    if base_card(card) == "mirror":
        assert not card_mask(mask, p, card).any()
        obs["events"] = [{"side": "own", "kind": "play", "card": "archers", "time": 20}]
        mask = visible_mask(obs, p)
    assert card_mask(mask, p, card).any()
    assert not mask[1]
    for entities in ([], [{"card": "giant", "unit": "giant", "tile": [4, 21],
                          "team": "enemy", "visible": True, "confidence": 1.}],
                     [{"card": "giant", "tile": [4, 20], "team": "own",
                       "visible": True, "confidence": 1.}]):
        obs["entities"] = entities
        action, _, _ = select(obs, p, mask, np.zeros(4610))
        assert mask[action]
        assert action == 0 or decode(action, sorted(p.deck))[0] in obs["hand"]


@pytest.mark.parametrize("bad", ["goblins-ev1", "giant-ev2", "not-a-card", "../knight", "blank"])
def test_invalid_cards_and_unreleased_forms_are_rejected(bad):
    with pytest.raises(ValueError, match="Unknown card"):
        profile(bad)


def test_base_and_upgraded_forms_cannot_occupy_two_deck_slots():
    with pytest.raises(ValueError, match="share one deck slot"):
        validate_deck(["knight", "knight-hero", *STARTER[:6]])


def test_deck_change_refreshes_costs_spells_and_invalidates_ability():
    p = profile("knight-hero")
    p.ability_card, p.ability_region = "knight-hero", (10, 400, 40, 40)
    p.spell_tower_damage = {"fireball": 150}
    changed = p.with_deck(["goblins" if c == "fireball" else
                           "knight-ev1" if c == "knight-hero" else c for c in p.deck])
    assert changed.costs["goblins"] == 2
    assert "fireball" not in changed.costs and "fireball" not in changed.spells
    assert not changed.spell_tower_damage
    assert changed.ability_card is None and changed.ability_region is None
    assert changed.arena == p.arena
    assert p.ability_card == "knight-hero" and "fireball" in p.deck


def test_hero_and_evolution_art_resolve_to_configured_slot_without_false_margin():
    p = profile("knight-ev1")
    vision = object.__new__(LearnedVision)
    vision.names = ["knight", "knight-ev1", "archers", "arrows", "fireball", "blank", "goblins-hero"]
    vision.vectors = np.vstack([np.eye(6)[0], np.eye(6)])
    vision.run = lambda name, crops: [np.eye(6)[[0, 1, 2, 3]].copy()]
    frame = np.zeros((600, 300, 3), np.uint8)
    hand, evidence = vision.hand(frame, p)
    assert hand == p.cards
    assert evidence[0]["margin"] == pytest.approx(1.)
    p = profile("goblins-hero")
    vision.run = lambda name, crops: [np.eye(6)[[5, 1, 2, 3]].copy()]
    assert vision.hand(frame, p)[0] == p.cards


def test_old_calibration_prototypes_remain_valid_after_card_is_removed(tmp_path):
    vision = object.__new__(LearnedVision)
    vision.names = ["fireball", "goblins"]
    vision.vectors = np.eye(2, dtype=np.float32)
    vision.run = lambda name, crops: [np.array([[1., 0.]], np.float32)]
    path = tmp_path / "fireball.png"
    cv2.imwrite(str(path), np.ones((32, 32, 3), np.uint8))
    store.atomic_json(tmp_path / "card-prototypes.json", {
        "label_kind": "visually_reviewed_calibration",
        "samples": [{"card": "fireball", "image": path.name, "sha256": store.sha256(path),
                     "source_sha256": "synthetic-test"}]})
    vision.add_prototypes(tmp_path, ["goblins"])
    assert vision.names == ["fireball", "goblins", "fireball"]


@pytest.mark.parametrize("card", ["the-log", "royal-delivery", "goblin-drill", "poison", "zap-ev1"])
def test_deployment_rules_do_not_depend_on_manually_maintained_spell_list(card):
    p = profile(card)
    p.spells = []
    tiles = card_mask(visible_mask(observation(p), p), p, card)
    assert bool(tiles[:18].any()) == (CARDS[card].deployment == "anywhere")
    p.card_rules[card] = "unsupported"
    assert not card_mask(visible_mask(observation(p), p), p, card).any()


def test_mirror_never_plays_for_zero_and_uses_copied_deployment():
    p, card = profile("mirror-ev1"), "mirror-ev1"
    obs = observation(p)
    assert play_details(obs, p, card) is None
    obs["events"] = [{"side": "own", "kind": "play", "card": "fireball"}]
    assert play_details(obs, p, card) == (5, "anywhere", "fireball")
    obs["elixir"] = 4
    assert not card_mask(visible_mask(obs, p), p, card).any()
    obs["elixir"] = 5
    assert card_mask(visible_mask(obs, p), p, card).all()
    p.card_rules[card] = "unsupported"
    assert not card_mask(visible_mask(obs, p), p, card).any()


def test_spirit_empress_resource_dependent_cost():
    p = profile("spirit-empress")
    for elixir, expected in ((2, 3), (3, 3), (5, 3), (6, 6), (10, 6)):
        obs = {**observation(p), "elixir": elixir}
        assert play_details(obs, p, "spirit-empress")[0] == expected
        assert bool(card_mask(visible_mask(obs, p), p, "spirit-empress").any()) == (elixir >= expected)


def test_all_deck_model_retains_hero_and_evolution_tokens():
    model = object.__new__(AllDeckPreview)
    model.vocabulary = {"<pad>": 0, "<ability>": 1, "<unknown>": 2,
                        **{c: i + 3 for i, c in enumerate(sorted(CARDS))}}
    p = profile("goblins-hero").with_deck(
        ["goblins-hero", "knight-ev1", "zap-ev1", "archer-queen", "minion-giant",
         "ronin", "mirror", "void"])
    model.validate_profile(p)
    batch = model.inputs(p, observation(p))
    assert batch["deck"].tolist() == [[model.vocabulary[c] for c in sorted(p.deck)]]


def test_console_deck_replacement_persists_and_stays_disarmed(tmp_path, monkeypatch):
    c = Controller()
    c.profile = profile("fireball")
    c.profile_dir = tmp_path
    c.armed = c.running = True
    c.autoplay_authorization, c.autoplay_paused = "permitted synthetic test", False
    c.model, c.model_family = Mock(), "all"
    c.model.vocabulary = dict.fromkeys(CARDS)
    c.observation, c.last_decision = {"old": True}, {"old": True}
    perception = SimpleNamespace(reset=Mock())
    monkeypatch.setattr("royale.emulator.BoardPerception", lambda *args: perception)
    service = ConsoleService(controller=c)
    response = service.execute("deck replace fireball goblins")
    assert "goblins" in c.profile.deck and "fireball" not in c.profile.deck
    assert c.profile.costs["goblins"] == 2
    assert not c.armed and not c.running and c.autoplay_paused
    assert c.observation is None and c.last_decision is None
    assert store.read_json(tmp_path / "profile.json")["deck"] == c.profile.deck
    assert any("paused" in line for line in response)
    assert any("goblins-hero" in line for line in service.execute("cards goblins"))
    before = c.profile
    with pytest.raises(ValueError):
        service.execute("deck replace goblins imaginary")
    assert c.profile is before
    service.close()


def test_deck_editor_prefills_current_deck_and_disarms():
    async def scenario():
        app = OracleTerminal(poll=False)
        app.service.controller.profile = profile()
        app.service.controller.armed = True
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("d")
            assert isinstance(app.screen, Form)
            assert app.screen.query_one(Input).value == ",".join(app.service.controller.profile.deck)
            assert not app.service.controller.armed
            await pilot.press("escape")
            assert not isinstance(app.screen, Form)
    asyncio.run(scenario())


def test_supplemental_card_art_checks_identity_embedder_and_integrity(tmp_path):
    from royale.card_art import MANIFEST, SCHEMA, load
    from royale.cards import CATALOG_VERSION
    from royale.learned_vision import FILES
    path = tmp_path / "references.npz"
    np.savez_compressed(path, names=np.array(["goblins-hero", "minion-giant"]),
                        vectors=np.eye(2, dtype=np.float32))
    manifest = {"schema": SCHEMA, "catalog": CATALOG_VERSION, "file": path.name,
                "embedder_sha256": FILES["card_embedder.onnx"], "sha256": store.sha256(path),
                "sources": [{"card": "goblins-hero"}, {"card": "minion-giant"}]}
    store.atomic_json(tmp_path / MANIFEST, manifest)
    vision = SimpleNamespace(directory=tmp_path, names=["knight"], vectors=np.array([[.6, .8]]))
    load(vision)
    assert vision.names == ["knight", "goblins-hero", "minion-giant"]
    assert vision.vectors.shape == (3, 2)
    store.atomic_json(tmp_path / MANIFEST, {**manifest, "embedder_sha256": "modified"})
    with pytest.raises(ValueError, match="integrity"):
        load(vision)
    store.atomic_json(tmp_path / MANIFEST, manifest)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="integrity"):
        load(vision)


def test_out_of_deck_goblins_reports_actionable_mismatch(tmp_path, monkeypatch):
    from royale.board_vision import BoardPerception
    p = profile("fireball")
    p.vision_backend = "learned"
    vision = SimpleNamespace(
        hand=lambda *_: ([None, *p.cards[1:]], [
            {"card": "goblins", "similarity": .85, "margin": .35,
             "recognized": True, "deck_card": None, "accepted": False},
            *[{"card": c, "similarity": .95, "recognized": True, "deck_card": c}
              for c in p.cards[1:]]]),
        number=lambda *_: None, units=lambda *_: [])
    monkeypatch.setattr("royale.learned_vision.LearnedVision", lambda: vision)
    reader = BoardPerception(p, tmp_path)
    reader.battle_frame = lambda *_: {"battle": True, "valid": False, "battle_score": 1}
    obs = reader.process(np.zeros((600, 300, 3), np.uint8), 1, 1.)
    assert obs["deck_mismatch"] == ["goblins"]
    assert "Press d" in obs["reason"] and not obs["valid"]
    assert not visible_mask(obs, p)[1:].any()
