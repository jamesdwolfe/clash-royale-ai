import numpy as np
import pytest
import torch

from royale import learning
from royale.contracts import FEATURES, N_ACTIONS
from royale.learning import (Policy, TrainConfig, choose_actions, evaluate, load_checkpoint,
                             metric_summary, train, verify_checkpoint)
from royale.sources import Cancelled


def test_hierarchical_decoder_does_not_compete_wait_with_single_tile():
    logits = torch.zeros(2, N_ACTIONS)
    logits[0, 0] = 2
    logits[0, 100] = 1
    logits[1, 0] = 20
    assert choose_actions(logits).tolist() == [100, 0]
    assert choose_actions(logits, False).tolist() == [0, 0]
    logits[:, 1:] = -torch.inf
    assert choose_actions(logits).tolist() == [0, 0]


def test_cpu_train_updates_weights_and_safe_reload(prepared):
    config = TrainConfig(prepared["id"], device="cpu", steps=3, batch_size=8, hidden=64)
    torch.manual_seed(config.seed)
    initial = Policy(64)
    run = train(config)
    model, checkpoint = load_checkpoint(run["id"] + "/latest.pt")
    assert checkpoint["step"] == 3
    assert not torch.equal(initial.actor.weight, model.actor.weight)
    x = torch.randn(3, FEATURES)
    model2, _ = load_checkpoint(run["id"] + "/latest.pt")
    torch.testing.assert_close(model(x)[0], model2(x)[0], rtol=0, atol=0)
    report = evaluate(run["id"] + "/best.pt")
    assert report["win_rate"] is None
    assert report["split_hash"] == prepared["splits"]["test"]["hash"]
    assert "wait_only" in report["baselines"]


def test_exact_optimizer_and_rng_resume(prepared):
    kwargs = dict(dataset_id=prepared["id"], device="cpu", batch_size=8, hidden=64, seed=71)
    uninterrupted = train(TrainConfig(**kwargs, steps=6))
    first = train(TrainConfig(**kwargs, steps=3))
    resumed = train(TrainConfig(**kwargs, steps=3, resume=first["id"] + "/latest.pt"))
    a, ca = load_checkpoint(uninterrupted["id"] + "/latest.pt")
    b, cb = load_checkpoint(resumed["id"] + "/latest.pt")
    assert ca["step"] == cb["step"] == 6
    for name, weight in a.state_dict().items():
        torch.testing.assert_close(weight, b.state_dict()[name], rtol=0, atol=0)


def test_cql_finite_and_checkpoint_compatibility(prepared):
    run = train(TrainConfig(prepared["id"], algorithm="bc_cql", device="cpu", steps=3,
                            batch_size=8, hidden=64))
    assert run["history"][-1]["cql_loss"] > 0
    assert np.isfinite(run["history"][-1]["td_loss"])
    _, checkpoint = load_checkpoint(run["id"] + "/latest.pt")
    checkpoint["action_schema"] = "wrong"
    with pytest.raises(ValueError, match="schema"):
        verify_checkpoint(checkpoint)


def test_corrupt_weights_rejected(prepared):
    run = train(TrainConfig(prepared["id"], device="cpu", steps=1, batch_size=8, hidden=64))
    path = learning.WORKSPACE / "runs" / run["id"] / "latest.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="integrity"):
        load_checkpoint(run["id"] + "/latest.pt")


def test_cancellation_and_resume_config(prepared):
    class Cancel:
        def is_set(self):
            return True
    with pytest.raises(Cancelled):
        train(TrainConfig(prepared["id"], device="cpu", steps=10, batch_size=8, hidden=64), cancel=Cancel())
    run = learning.list_runs()[0]
    assert run["status"] == "cancelled" and run["step"] == 0
    with pytest.raises(ValueError, match="mismatch"):
        train(TrainConfig(prepared["id"], device="cpu", steps=1, batch_size=16, hidden=64,
                          resume=run["id"] + "/latest.pt"))


def test_invalid_device_and_configuration():
    with pytest.raises(ValueError):
        TrainConfig("test", device="cuda:9").validate()
    with pytest.raises(ValueError):
        TrainConfig("test", steps=0).validate()
    with pytest.raises(ValueError):
        TrainConfig("test", learning_rate=float("nan")).validate()


def test_wait_accuracy_is_not_play_quality():
    m = metric_summary(np.array([0] * 90 + [1] * 10), np.zeros(100, dtype=int))
    assert m["exact_accuracy"] == .9
    assert m["play_recall"] == 0
    assert m["tile_distance_given_correct_card"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware unavailable")
def test_actual_cuda_training_and_cpu_prediction_parity(prepared):
    run = train(TrainConfig(prepared["id"], device="cuda:0", steps=2, batch_size=8, hidden=64))
    cpu, _ = load_checkpoint(run["id"] + "/latest.pt", "cpu")
    gpu, _ = load_checkpoint(run["id"] + "/latest.pt", "cuda:0")
    x = torch.randn(2, FEATURES)
    torch.testing.assert_close(cpu(x)[0], gpu(x.cuda())[0].cpu(), rtol=1e-4, atol=1e-5)
    assert "NVIDIA" in run["device_name"]
