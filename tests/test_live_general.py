import asyncio
from queue import Queue
import threading
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from royale import cli, live_policy, store
from royale.emulator import Controller, Frame
from royale.live_policy import AllDeckPreview, decode, visible_mask
from royale.native_preview import NativePreview
from royale.terminal import OracleTerminal
from royale.vision import Profile, perceive, save_templates


def general_profile():
    deck = ["archers", "arrows", "fireball", "giant", "knight", "mini-pekka", "minions", "musketeer"]
    return Profile(name="Synthetic starter test", serial="127.0.0.1:16384", width=300, height=600,
                   arena=[(20, 20), (280, 20), (280, 450), (20, 450)],
                   slots=[(5 + i * 73, 490, 65, 65) for i in range(4)],
                   anchor=(80, 70, 40, 40), elixir=(30, 570, 240, 10),
                   cards=["knight", "fireball", "giant", "archers"], deck=deck,
                   costs=dict(zip(deck, [3, 3, 4, 5, 3, 4, 3, 4])),
                   spells=["arrows", "fireball"], levels={c: 3 for c in deck})


class Network(torch.nn.Module):
    def forward(self, batch):
        logits = torch.full((1, 4610), -100.)
        logits[0, 2 + 3 * 576 + 20 * 18 + 7] = 0  # Giant, not legacy Fireball.
        return logits, logits


def preview(monkeypatch):
    p = general_profile()
    metadata = {"vocabulary": {c: i + 3 for i, c in enumerate(p.deck)}, "step": 20000}
    monkeypatch.setattr(live_policy, "load_checkpoint", lambda *args: (Network(), metadata))
    return AllDeckPreview("general/best.pt")


def test_dynamic_profile_recognizes_non_hog_cards(tmp_path):
    p = general_profile()
    image = np.random.default_rng(2).integers(0, 255, (600, 300, 3), dtype=np.uint8)
    image[570:580, 30:270] = [140, 20, 180]
    save_templates(image, p, tmp_path)
    result = perceive(image, p, tmp_path)
    assert result["valid"] and result["hand"] == p.cards
    with pytest.raises(ValueError):
        Profile(**{**p.model_dump(), "deck": ["../unsafe"] + p.deck[1:]})


def test_general_mask_uses_current_deck_costs_and_rejects_abilities():
    p = general_profile()
    observation = {"valid": True, "battle": True, "hand": p.cards, "elixir": 4., "confidence": 1.}
    mask = visible_mask(observation, p)
    assert mask[0] and not mask[1]
    for action in np.flatnonzero(mask)[1:]:
        card, tile = decode(int(action), sorted(p.deck))
        assert card in observation["hand"] and p.costs[card] <= 4
        if card not in p.spells:
            assert tile[1] >= 18
    assert not mask[2 + 3 * 576:2 + 4 * 576].any()  # Giant costs five.


def test_all_four_king_tower_rows_are_excluded_for_troop_deployments():
    from royale.contracts import DECK, legal_mask
    p = general_profile()
    observation = {"valid": True, "battle": True, "hand": p.cards, "elixir": 10., "confidence": 1.}
    mask = visible_mask(observation, p)
    knight = mask[2 + 4 * 576:2 + 5 * 576].reshape(32, 18)
    assert not knight[27:31, 7:11].any() and knight[26, 8]
    hog = legal_mask(list(DECK[:4]), 10.)[1:577].reshape(32, 18)
    assert not hog[27:31, 7:11].any() and hog[26, 8]


def test_general_mask_supports_visible_ability_and_card_rules():
    p = general_profile()
    p.ability_card, p.ability_region = "knight", (10, 400, 40, 40)
    p.card_rules = {"giant": "unsupported", "fireball": "anywhere", "knight": "home"}
    observation = {"valid": True, "battle": True, "hand": p.cards, "elixir": 5., "confidence": 1.,
                   "ability": {"known": True, "ready": True, "card": "knight", "cost": 1,
                               "active_unit_observed": True}}
    mask = visible_mask(observation, p)
    assert mask[1]
    assert not mask[2 + 3 * 576:2 + 4 * 576].any()  # Giant explicitly unsupported.
    fireball = mask[2 + 2 * 576:2 + 3 * 576].reshape(32, 18)
    knight = mask[2 + 4 * 576:2 + 5 * 576].reshape(32, 18)
    assert fireball.all()
    assert knight[:18].sum() == 0 and knight[18:].any()


def test_all_card_preview_returns_correct_identity_without_invented_history(monkeypatch):
    model = preview(monkeypatch)
    p = general_profile()
    observation = {"valid": True, "battle": True, "hand": p.cards, "elixir": 8., "confidence": 1.,
                   "clock": {"valid": True, "elapsed": 30., "remaining": 150.},
                   "events": [{"card": "knight", "side": "own", "time": 22., "tile": [4, 25], "kind": "play"}]}
    decision = model.predict(observation, p)
    assert decision["card"] == "giant" and decision["tile"] == [7, 20]
    assert decision["execution_permitted"] is False
    assert decision["board_input"]["consumer"] == "not_used_by_replay_network"
    assert not decision["board_input"]["neural_board_features"]
    assert "clock unavailable" not in decision["input_limitations"]
    inputs = model.inputs(p, observation)
    assert inputs["clock"][0, 0].item() > 0
    assert inputs["history"][0, -1, 0].item() == 1
    assert inputs["history"][0, -1, 5].item() == 1
    assert inputs["cards"][0, -1].item() == model.vocabulary["knight"]


@pytest.mark.parametrize("card,expected_y", [("arrows", 16), ("fireball", 17)])
def test_live_board_assistance_leads_spells_through_capture_and_drag_delay(monkeypatch, card, expected_y):
    model = preview(monkeypatch)
    p = general_profile()
    p.policy_strategy = "board_assisted"
    units = ("archer", "archer") if card == "arrows" else ("musketeer", "wizard")
    obs = {"valid": True, "battle": True, "confidence": 1., "board_ready": True,
           "hand": [card, "giant", "knight", "mini-pekka"], "elixir": 4., "captured": 100.,
           "entities": [{"unit": unit, "card": unit, "tile": [x, 10.], "velocity": [0., 3.],
                         "visible": True, "team": "enemy", "confidence": .9}
                        for unit, x in zip(units, (12., 14.))]}
    monkeypatch.setattr("royale.spell_targeting.time.monotonic", lambda: 100.3)
    decision = model.predict(obs, p)
    assert decision["card"] == card and decision["tile"] == [13, expected_y]
    assert decision["execution_permitted"] is False
    assert decision["board_input"]["consumer"] == "engineered_tactics"
    assert decision["board_input"]["coverage"]["visible_units"] == 2
    assert decision["spell_forecast"]["target"] == decision["tile"]
    assert decision["spell_forecast"]["frame_to_impact_seconds"] > 1.
    assert obs["captured"] == 100. and "observation_age_seconds" not in obs


def test_unknown_vocabulary_is_not_silently_mapped(monkeypatch):
    model = preview(monkeypatch)
    p = general_profile()
    model.vocabulary.pop("giant")
    with pytest.raises(ValueError, match="absent"):
        model.validate_profile(p)


def test_controller_runs_general_inference_but_cannot_arm(monkeypatch):
    model = preview(monkeypatch)
    c = Controller()
    c.model, c.model_family = model, "all"
    c.profile = general_profile()
    c.adapter.serial = c.profile.serial
    c.profile_dir = store.WORKSPACE / "profiles" / "starter"
    c.frame = Frame(1, time.monotonic(), np.zeros((600, 300, 3), np.uint8))
    c.observation = {"valid": True, "battle": True, "hand": c.profile.cards,
                     "elixir": 8., "confidence": 1.}
    c.adapter.dispatch = Mock()
    c.start()
    decision = c.step()
    assert c.running and decision["state"] == "dry_run" and decision["card"] == "giant"
    with pytest.raises(ValueError, match="cannot dispatch"):
        c.arm("Operator confirmed a permitted test environment")
    assert not c.armed
    c.adapter.dispatch.assert_not_called()
    assert c.history.own == []


def test_native_preview_publishes_full_resolution_and_never_blocks():
    viewer = NativePreview()
    viewer.process = Mock()
    viewer.process.is_alive.return_value = True
    viewer.stopped = threading.Event()
    viewer.frames = Queue(maxsize=1)
    frame = Frame(1, time.monotonic(), np.zeros((1600, 900, 3), np.uint8))
    viewer.publish(frame)
    assert viewer.frames.qsize() == 1
    start = time.monotonic()
    viewer.publish(Frame(2, time.monotonic(), frame.image))
    assert time.monotonic() - start < .1
    actual = viewer.frames.get_nowait()
    assert actual.shape == (1600, 900, 3)
    assert actual is not frame.image


def test_start_flag_never_means_arm(monkeypatch):
    import royale.terminal
    launch = Mock()
    monkeypatch.setattr(royale.terminal, "run_terminal", launch)
    cli.main(["monitor", "--instance", "0", "--profile", "starter", "--dry-run", "--preview"])
    assert launch.call_args.kwargs["auto_start"] is True
    assert "armed" not in launch.call_args.kwargs
    assert launch.call_args.kwargs["profile"] == "starter"


def test_bootstrap_loads_profile_before_start(monkeypatch):
    async def scenario():
        app = OracleTerminal(poll=False, serial="0", model="all/general/best.pt",
                             profile="starter", auto_start=True)
        commands = []
        async def execute(command, epoch):
            commands.append(command)
        app.execute = execute
        await app.bootstrap()
        assert commands == ["connect 0", "model all/general/best.pt", "profile starter", "start"]
        app.service.close()
    asyncio.run(scenario())


def test_dry_run_can_wait_for_first_connected_frame(monkeypatch):
    c = Controller()
    c.model, c.model_family = preview(monkeypatch), "all"
    c.profile = general_profile()
    c.profile_dir = store.WORKSPACE / "profiles" / "starter"
    c.adapter.serial = c.profile.serial
    result = c.start()
    assert result["running"] and not result["armed"]
    assert result["frame_id"] is None
    assert "permitted test battle" in result["input_gate"]
    c.stop()
