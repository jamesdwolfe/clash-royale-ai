import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from royale import store
from royale.anydeck_data import collect, deck_key, deck_population, partition, scene
from royale.anydeck_model import AnyDeckPolicy, RULES_HASH, SCHEMA, VOCABULARY, expand_starter, role_properties
from royale.anydeck_training import Config, train
from royale.cards import CARDS, validate_deck
from royale.combined_policy import CombinedPolicy, create_bundle
from royale.competitive_policy import (BoardLivePolicy, features, load_model, make_model,
                                       SPATIAL_SCHEMA, tensor_sequence)
from royale.learning import save_checkpoint
from royale.simulator import DECK, Sandbox
from test_combined_policy import components

CURRENT = ["arrows", "battle-ram", "cannon", "fireball", "knight", "minions", "musketeer", "skeletons"]
VARIED = ["miner", "poison", "tesla-ev1", "archer-queen", "goblins-hero", "ice-spirit", "the-log", "balloon"]


def profile(deck):
    deck = sorted(validate_deck(deck))
    return SimpleNamespace(
        deck=deck, costs={c: CARDS[c].cost for c in deck}, levels={c: 12 for c in deck},
        spells=[c for c in deck if CARDS[c].kind == "spell"], card_rules={},
        spell_delays={}, spell_tower_damage={}, ability_card=None, ability_region=None,
        policy_strategy="board_assisted", defense_strategy="capability", planning_budget_ms=0)


def observation(p):
    obs = Sandbox().observe()
    obs.update(hand=p.deck[:4], elixir=10., frame_id=1, events=[])
    return obs


@pytest.fixture
def general_checkpoint(components):
    parent, _ = load_model(components[1].removeprefix("competitive/"))
    model = expand_starter(parent)
    directory = store.WORKSPACE / "competitive-runs" / "anydeck-fixture"
    directory.mkdir(parents=True)
    save_checkpoint(directory / "best.pt", {
        "schema": SCHEMA, "rules_hash": RULES_HASH, "vocabulary": VOCABULARY,
        "context_features": 80, "hidden": 64, "model": model.state_dict(),
        "step": 1, "live_compatible": False})
    store.atomic_json(directory / "run.json", {"status": "completed"})
    return "anydeck-fixture/best.pt"


def test_catalog_is_complete_and_combat_unknowns_are_not_invented():
    assert set(CARDS) <= VOCABULARY.keys()
    model = AnyDeckPolicy(64)
    for card in ("battle-ram", "skeletons", "archer-queen"):
        token = VOCABULARY[card]
        assert model.role_properties[token, -1] == 1
        assert model.card_properties[token, -1] == 0  # No combat-statistics assertion.
        assert model.card_properties[token, 1:7].sum() == 0
    assert role_properties()[VOCABULARY["skeletons"], 0] == pytest.approx(.1)


def test_starter_transfer_preserves_outputs_exactly_and_parent_is_untouched():
    torch.manual_seed(5)
    old = make_model(64, schema=SPATIAL_SCHEMA).eval()
    original = copy.deepcopy(old.state_dict())
    expanded = expand_starter(old).eval()
    env = Sandbox()
    legacy = tensor_sequence([features(env.observe(), env.profile)])
    general = tensor_sequence([features(env.observe(), env.profile, any_deck=True)])
    with torch.no_grad():
        before = old(legacy)
        after = expanded(general)
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert all(torch.equal(v, original[k]) for k, v in old.state_dict().items())


@pytest.mark.parametrize("deck", [CURRENT, VARIED])
def test_features_and_decoding_use_actual_deck_slots(general_checkpoint, deck):
    policy = BoardLivePolicy(general_checkpoint)
    p = profile(deck)
    obs = observation(p)
    row = features(obs, p, any_deck=True)
    assert row["deck"].tolist() == [VOCABULARY[c] for c in sorted(deck)]
    assert row["board"][8:16].tolist() == [float(c in obs["hand"]) for c in sorted(deck)]
    assert row["context"][48:56].tolist() == pytest.approx([.6] * 8)
    result = policy.predict(obs, p)
    assert row["legal"][result["action_id"]]
    if result["action_id"] >= 2:
        assert result["card"] == sorted(deck)[(result["action_id"] - 2) // 576]
    assert result["value_estimate"] is None and result["return_distribution"] is None


def test_anydeck_profile_order_does_not_change_features():
    p = profile(CURRENT)
    obs = observation(p)
    a = features(obs, p, any_deck=True)
    p.deck.reverse()
    b = features(obs, p, any_deck=True)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_legacy_policy_still_rejects_untrained_deck(components):
    old = BoardLivePolicy(components[1].removeprefix("competitive/"))
    with pytest.raises(ValueError, match="starter"):
        old.validate_profile(profile(CURRENT))


def test_changed_deck_resets_memory_even_on_same_frame(general_checkpoint):
    policy = BoardLivePolicy(general_checkpoint)
    starts = []
    handle = policy.network.register_forward_pre_hook(lambda m, args: starts.append(args[1]))
    try:
        p = profile(CURRENT)
        policy.predict(observation(p), p)
        p = profile(VARIED)
        policy.predict(observation(p), p)
    finally:
        handle.remove()
    assert starts == [None, None]


def test_catalog_decks_and_forms_never_cross_unseen_holdout():
    anchors = [list(DECK), CURRENT]
    populations = {s: deck_population(s, 256 if s == "train" else 16, 90 + i, anchors, s == "train")
                   for i, s in enumerate(("train", "validation", "test"))}
    keys = {s: {deck_key(d) for d in decks} for s, decks in populations.items()}
    assert not keys["train"] & keys["validation"]
    assert not keys["train"] & keys["test"]
    assert not keys["validation"] & keys["test"]
    assert {c for d in populations["train"] for c in d} == set(CARDS)
    assert partition(CURRENT, anchors) == "train"
    variant = [c + "-ev1" if c == "knight" else c for c in CURRENT]
    assert partition(variant, anchors) == "train"
    assert populations["train"] == deck_population("train", 256, 90, anchors, True)


def test_synthetic_scenes_are_legal_causal_and_have_no_outcome_labels():
    for i, kind in enumerate(("quiet", "air", "ground", "split", "support", "cluster", "low_resources")):
        row, action, _ = scene(VARIED, 200 + i, kind)
        repeated, again, _ = scene(VARIED, 200 + i, kind)
        assert row["legal"][action] and action == again
        assert not row["events"].any()
        assert not ({"outcome", "enemy_hand", "enemy_elixir"} & row.keys())
        for key in row:
            np.testing.assert_array_equal(row[key], repeated[key])


def test_anydeck_combo_has_correct_identity_and_explicit_missing_replay_fallback(components, general_checkpoint):
    reference = create_bundle(components[0], general_checkpoint, mode="combined")["reference"]
    policy, p = CombinedPolicy(reference), profile(CURRENT)
    policy.validate_profile(p)
    result = policy.predict(observation(p), p)
    assert policy.metadata["deck_scope"] == "catalog" and policy.metadata["deck"] is None
    assert "Replay vocabulary missing" in result["combination"]["fallback"]
    if result["action_id"] >= 2:
        assert result["card"] == p.deck[(result["action_id"] - 2) // 576]
    shadow = CombinedPolicy(create_bundle(components[0], general_checkpoint)["reference"])
    assert shadow.predict(observation(p), p)["action_id"] == 0


def test_anydeck_training_selection_and_checkpoint_roundtrip(components, tmp_path, monkeypatch):
    import royale.anydeck_training as training
    # Keep the optimizer test small; population disjointness/coverage is tested above.
    def small_prepare(directory, anchors, **kwargs):
        data, audit = {}, {}
        for i, name in enumerate(("train", "validation", "test", "anchor_validation", "anchor_test")):
            data[name], audit[name] = collect([CURRENT, list(DECK)], 8, i * 1000)
        store.atomic_json(directory / "dataset.json", {"test_fixture": True})
        return data, audit

    monkeypatch.setattr(training, "prepare", small_prepare)
    output = tmp_path / "training.json"
    config = Config(components[1].removeprefix("competitive/"), steps=2, batch_size=8,
                    device="cpu", evaluate_every=1)
    source = store.sha256(store.WORKSPACE / "competitive-runs" / config.initialize)
    original_evaluate = training.evaluate
    test_calls = []

    def guarded(model, data, device):
        report = store.read_json(output)
        test_calls.append(report.get("selection_frozen_at"))
        return original_evaluate(model, data, device)

    monkeypatch.setattr(training, "evaluate", guarded)
    result = train(config, [CURRENT, list(DECK)], output, progress=lambda **kw: None)
    assert result["status"] == "completed" and result["parent_unchanged"]
    assert all(test_calls[-2:]) and result["live_win_rate"] is None
    model, checkpoint = load_model(result["selected_checkpoint"])
    assert isinstance(model, AnyDeckPolicy) and checkpoint["schema"] == SCHEMA
    assert checkpoint["value_training"].startswith("not supervised")
    assert result["test"]["illegal_action_rate"] == 0
    assert store.sha256(store.WORKSPACE / "competitive-runs" / config.initialize) == source
    BoardLivePolicy(result["selected_checkpoint"]).validate_profile(profile(CURRENT))


@pytest.mark.parametrize("options", [{"steps": True}, {"scenes_per_deck": 1000000},
                                   {"learning_rate": float("nan")}, {"min_delta": float("nan")},
                                   {"device": "unknown"}])
def test_anydeck_training_config_rejects_invalid_settings(options):
    with pytest.raises(ValueError):
        Config("unused", **options).validate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_anydeck_cuda_parity_and_gradients():
    torch.manual_seed(6)
    cpu = AnyDeckPolicy(64).eval()
    gpu = copy.deepcopy(cpu).cuda()
    row, action, _ = scene(CURRENT, 203, "mixed")
    with torch.no_grad():
        a = cpu(tensor_sequence([row]))[0]
        b = gpu(tensor_sequence([row], "cuda:0"))[0].cpu()
    torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)
    gpu.train()
    loss = -gpu(tensor_sequence([row], "cuda:0"))[0][0, 0, action]
    loss.backward()
    assert gpu.roles.weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in gpu.parameters())
