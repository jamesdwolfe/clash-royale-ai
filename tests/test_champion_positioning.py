import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from royale import store
from royale.board_tactics import select
from royale.cards import CARDS
from royale.combined_policy import create_bundle
from royale.console_service import ConsoleService
from royale.live_policy import decode, visible_mask
from royale.positioning import choose_tile, projected_threat
from test_autoplay import ready
from test_board_tactics import entity, moving_cluster
from test_combined_policy import components

CURRENT = ["arrows", "battle-ram", "cannon", "fireball", "knight", "minions", "musketeer", "skeletons"]


def setup(hand, enemies=(), own=(), elixir=10):
    p = SimpleNamespace(deck=sorted(CURRENT), costs={c: CARDS[c].cost for c in CURRENT},
                        spells=["arrows", "fireball"], card_rules={}, levels={},
                        positioning_strategy="threat_aware", defense_strategy="capability",
                        ability_card=None, ability_region=None)
    obs = {"valid": True, "battle": True, "board_ready": True, "confidence": 1.,
           "hand": hand, "elixir": elixir, "entities": [*enemies, *own],
           "clock": {"valid": True, "elapsed": 30}, "events": []}
    return p, obs


def decision(p, obs, scores=None, mask=None):
    mask = visible_mask(obs, p) if mask is None else mask
    scores = np.zeros(4610) if scores is None else scores
    action, reason, candidates = select(obs, p, mask, scores)
    assert mask[action]
    return decode(action, sorted(p.deck)), reason, candidates


def test_empty_board_does_not_dump_cannon_or_spells_even_with_high_replay_prior():
    p, obs = setup(["cannon", "arrows", "fireball", "musketeer"], elixir=5)
    scores = np.zeros(4610)
    scores[2 + p.deck.index("cannon") * 576:2 + (p.deck.index("cannon") + 1) * 576] = 100
    assert decision(p, obs, scores)[0] == (None, None)


@pytest.mark.parametrize("x,expected_x", [(3, 7), (14, 10)])
def test_defensive_building_mirrors_the_threat_lane(x, expected_x):
    p, obs = setup(["cannon", "arrows", "fireball", "battle-ram"],
                   enemies=[entity("hog-rider", x, 20)], elixir=3)
    (card, tile), _, candidates = decision(p, obs)
    assert card == "cannon" and tile == (expected_x, 21)
    assert candidates[0]["positioning"]["rule"] == "threat-side central building pull"


def test_existing_healthy_cannon_suppresses_duplicate_lane_building():
    p, obs = setup(["cannon", "arrows", "fireball", "battle-ram"],
                   enemies=[entity("hog-rider", 3, 20)],
                   own=[entity("cannon", 7, 21, "own")], elixir=3)
    assert decision(p, obs)[0] == (None, None)
    obs["entities"][-1]["health_fraction"] = .05
    (card, tile), _, _ = decision(p, obs)
    assert card == "cannon" and np.linalg.norm(np.array(tile) - (7, 21)) >= 3


def test_opposite_lane_building_is_still_available():
    p, obs = setup(["cannon", "arrows", "fireball", "battle-ram"],
                   enemies=[entity("hog-rider", 14, 20)],
                   own=[entity("cannon", 7, 21, "own")], elixir=3)
    assert decision(p, obs)[0] == ("cannon", (10, 21))


def test_static_enemy_defense_across_river_does_not_trigger_defensive_spending():
    p, obs = setup(["cannon", "arrows", "fireball", "musketeer"],
                   enemies=[entity("tesla", 3, 14)], elixir=3)
    assert decision(p, obs)[0] == (None, None)


def test_siege_is_a_threat_but_not_a_target_for_central_building_pull():
    p, obs = setup(["cannon", "arrows", "fireball", "musketeer"],
                   enemies=[entity("x-bow", 3, 14)], elixir=4)
    assert decision(p, obs)[0][0] == "musketeer"


def test_knight_closes_on_ranged_threat_instead_of_attempting_central_kite():
    p, obs = setup(["cannon", "arrows", "fireball", "knight"],
                   enemies=[entity("archer", 2, 19)], elixir=3)
    (card, tile), reason, _ = decision(p, obs)
    assert card == "knight" and abs(tile[0] - 2) <= 2
    assert "Pull" not in reason


@pytest.mark.parametrize("x", [5.9, 11.1])
def test_trapped_late_musketeer_waits_when_no_safe_backline_remains(x):
    p, obs = setup(["musketeer", "arrows", "fireball", "battle-ram"],
                   enemies=[entity("mini-pekka", x, 26.8)], elixir=4)
    (card, tile), reason, _ = decision(p, obs)
    assert card is None and tile is None
    assert "No safe ranged deployment" in reason


def test_ranged_placements_avoid_stacking_on_existing_support():
    p, obs = setup(["musketeer", "arrows", "fireball", "battle-ram"],
                   enemies=[entity("knight", 3, 21)],
                   own=[entity("musketeer", 4, 25, "own")], elixir=4)
    (card, tile), _, _ = decision(p, obs)
    assert card == "musketeer" and np.linalg.norm(np.array(tile) - (4, 25)) >= 2


def test_replay_preference_cannot_pull_defense_to_opposite_lane():
    p, obs = setup(["musketeer", "arrows", "fireball", "battle-ram"],
                   enemies=[entity("knight", 14, 20)], elixir=4)
    scores = np.zeros(4610)
    scores[2 + p.deck.index("musketeer") * 576 + 20 * 18 + 3] = 1000
    (card, tile), _, _ = decision(p, obs, scores)
    assert card == "musketeer" and tile[0] > 8


def test_missing_legal_spatial_option_waits_instead_of_using_distant_tile():
    p, obs = setup(["musketeer", "arrows", "fireball", "battle-ram"],
                   enemies=[entity("knight", 14, 20)], elixir=4)
    mask = np.zeros(4610, dtype=bool)
    mask[0] = mask[2 + p.deck.index("musketeer") * 576 + 30 * 18 + 1] = True
    assert decision(p, obs, mask=mask)[0] == (None, None)


@pytest.mark.parametrize("card", ["arrows", "fireball"])
def test_positioning_does_not_shift_already_validated_spell_aim(card):
    p, obs = moving_cluster(card)
    before = decision(p, obs)[0]
    p.positioning_strategy = "threat_aware"
    assert decision(p, obs)[0] == before


def test_measured_motion_is_bounded_and_bad_motion_does_not_invent_positions():
    e = {**entity("knight", 3, 19), "velocity": [0, 2], "motion_samples": 3}
    obs = {"observation_age_seconds": .2, "input_delay_seconds": .1}
    original = copy.deepcopy(e)
    assert projected_threat(e, obs).tolist() == pytest.approx([3, 20.6])
    assert e == original
    for changes in ({"velocity": [0, float("nan")]}, {"motion_samples": None},
                    {"position_uncertainty_tiles": 3}, {"velocity": [0, 20]}):
        assert projected_threat({**e, **changes}, obs).tolist() == [3, 19]


def test_ground_building_does_not_block_needed_air_capable_building():
    p, obs = setup(["cannon", "arrows", "fireball", "battle-ram"],
                   enemies=[entity("minion", 3, 20)], own=[entity("cannon", 7, 21, "own")])
    legal = np.flatnonzero(visible_mask(obs, p)[2 + 2 * 576:2 + 3 * 576])
    chosen = choose_tile("inferno-tower", (8, 21), legal, obs, np.zeros(576), threat=obs["entities"][0])
    assert chosen is not None


def test_rollback_hides_and_blocks_board_models_without_deleting_weights(components):
    bundle = create_bundle(*components)
    c = ready()
    store.atomic_json(store.WORKSPACE / "policy-settings.json",
                      {"default_model": components[0], "experimental_board_models": False})
    service = ConsoleService(controller=c)
    assert service._reference("latest") == components[0]
    assert all(not m["reference"].startswith(("competitive/", "combined/")) for m in service.models())
    for reference in (components[1], bundle["reference"]):
        with pytest.raises(ValueError, match="rollback"):
            c.load_model(reference)
    c.load_model(components[0])
    assert c.model_family == "all"
    assert (store.WORKSPACE / "competitive-runs" / "board-fixture" / "best.pt").exists()


@pytest.mark.skipif(os.name != "nt", reason="PowerShell launcher test")
@pytest.mark.parametrize("name,arguments,expected", [
    ("start-champion.ps1", [], "--autoplay"),
    ("start-champion.ps1", ["-DryRun"], "--dry-run"),
    ("start-research.ps1", [], "--autoplay"),
    ("start-live.ps1", [], "--practice"),
    ("start-combined.ps1", ["-Mode", "combined", "-Selection", "missing.json"], "--autoplay"),
])
def test_launchers_resolve_only_the_single_champion_model(tmp_path, name, arguments, expected):
    root = Path(__file__).resolve().parents[1]
    for filename in ("start-champion.ps1", "start-research.ps1", "start-live.ps1", "start-combined.ps1"):
        shutil.copy(root / filename, tmp_path / filename)
    (tmp_path / "workspace").mkdir(exist_ok=True)
    (tmp_path / "workspace" / "policy-settings.json").write_text(
        json.dumps({"default_model": "all/champion-fixture/best.pt"}), encoding="utf-8")
    (tmp_path / "launch.ps1").write_text('ConvertTo-Json -InputObject @($args) -Compress\n', encoding="utf-8")
    result = subprocess.run(["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-File",
                             str(tmp_path / name), *arguments], capture_output=True, text=True, check=True)
    args = json.loads(result.stdout.strip().splitlines()[-1])
    assert args[args.index("--model") + 1] == "all/champion-fixture/best.pt"
    assert expected in args and "--profile" in args
