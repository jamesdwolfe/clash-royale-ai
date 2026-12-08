import numpy as np
import pytest
import torch

from royale import store
from royale.board_learning import (BoardPolicy, Config, SandboxAgent, batch, collect,
                                  features, legal_masks, train)
from royale.emulator import Controller
from royale.simulator import Sandbox, Unit


def tensor_input(env):
    return {k: torch.as_tensor(v)[None, None] for k, v in features(env).items()}


def test_board_encoder_is_used_and_empty_attention_is_finite():
    torch.manual_seed(1)
    env, model = Sandbox(), BoardPolicy(hidden=64).eval()
    x = tensor_input(env)
    with torch.no_grad():
        logits, value, hidden = model(x)
        assert logits.shape == (1, 1, 4610) and hidden.shape == (1, 1, 64)
        assert torch.isfinite(logits).all() and torch.isfinite(value).all()
        env.units.append(Unit(1, "giant", 1, 5., 20., 2000, 2400, 0))
        changed, _, _ = model(tensor_input(env))
        assert not torch.allclose(logits, changed)
        _, _, next_hidden = model(x, hidden)
        assert not torch.allclose(hidden, next_hidden)
    logits, value, _ = model(tensor_input(env))
    (-logits[..., 0].mean() + value.square().mean()).backward()
    assert model.entity_encoder[0].weight.grad is not None
    assert model.entity_encoder[0].weight.grad.abs().sum() > 0


def test_live_and_training_legal_masks_match():
    env = Sandbox(1)
    for side in (0, 1):
        for elixir in (0., 2.9, 2.9999999999, 3., 3.9999999999, 4., 5., 10.):
            env.elixir[side] = elixir
            encoded = features(env, side)
            actual = legal_masks(torch.tensor(encoded["board"])[None, None])[0, 0].numpy()
            assert np.array_equal(actual, env.legal_mask(side))


def test_sequence_batches_never_cross_games_and_padding_is_explicit():
    data = collect(4, 50, 10)
    x = batch(data, [(4, 5), (5, 10)], 4, "cpu")
    assert x["valid"].tolist() == [[True, False, False, False], [True] * 4]
    for start, end in data["ranges"]:
        assert len(set(data["episode"][start:end])) == 1
        assert np.all(data["outcome"][start:end] == data["outcome"][start])
    other = collect(4, 1000050, 10)
    assert set(data["episode"]).isdisjoint(other["episode"])


def test_short_real_training_checkpoint_is_simulation_only():
    result = train(Config(games=4, steps=2, device="cpu", hidden=64,
                          batch_size=2, sequence=4, duration=10, evaluation_games=1))
    assert result["status"] == "completed" and result["live_compatible"] is False
    assert result["dataset"]["train"]["games"] == 4
    assert result["simulation_evaluation"]["live_win_rate"] is None
    agent = SandboxAgent(result["id"])
    env = Sandbox()
    action, hidden = agent.act(env)
    assert env.legal_mask()[action] and hidden is not None
    # The live loader has no board-runs route and cannot silently promote it.
    with pytest.raises((ValueError, FileNotFoundError)):
        Controller().load_model("board/" + result["id"] + "/best.pt")
    path = store.WORKSPACE / "board-runs" / result["id"] / "best.pt"
    path.write_bytes(b"modified checkpoint")
    with pytest.raises(ValueError, match="integrity"):
        SandboxAgent(result["id"])


def test_invalid_training_configuration_rejected():
    with pytest.raises(ValueError):
        Config(games=0).validate()
