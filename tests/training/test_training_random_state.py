import json
import random
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.runtime.training_random_state import (
    TRAINING_RANDOM_STATE_KEY,
    capture_training_random_state,
    restore_training_random_state,
)


def _draw(device):
    return (
        random.random(),
        np.random.random(),
        tuple(torch.rand(4).tolist()),
        tuple(torch.rand(4, device=device).tolist()),
    )


def _checkpoint(device, scaler=None):
    snapshot = capture_training_random_state(step=2, device=device, scaler=scaler)
    return json.loads(json.dumps({"step": 2, TRAINING_RANDOM_STATE_KEY: snapshot}))


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param(
        "cuda",
        marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")],
    ),
])
def test_random_state_and_grad_scaler_continue_after_serialization(device):
    def update(weight, optimizer, scaler):
        random_weight = (1 + random.random() + np.random.random()) * torch.rand((), device=device)
        loss = ((weight - torch.rand(()).to(device)) * random_weight).square()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    # A nonzero growth tracker must carry into the next update and grow the scale.
    scaler = torch.amp.GradScaler(device, init_scale=64, growth_interval=2)
    weight = torch.nn.Parameter(torch.ones((), device=device))
    optimizer = torch.optim.SGD([weight], lr=0.01)
    update(weight, optimizer, scaler)
    meta = _checkpoint(device, scaler)
    expected_draw = _draw(device)
    resumed_weight = torch.nn.Parameter(weight.detach().clone())
    update(weight, optimizer, scaler)

    _draw(device)
    resumed_scaler = torch.amp.GradScaler(device)
    assert restore_training_random_state(meta, device=device, scaler=resumed_scaler)
    assert _draw(device) == expected_draw
    resumed_optimizer = torch.optim.SGD([resumed_weight], lr=0.01)
    update(resumed_weight, resumed_optimizer, resumed_scaler)
    assert resumed_scaler.state_dict() == scaler.state_dict()
    assert resumed_scaler.get_scale() == 128
    torch.testing.assert_close(resumed_weight, weight, rtol=0, atol=0)


def test_resume_rejects_corrupt_or_wrong_step_state_and_handles_legacy():
    legacy = {"step": 2}
    assert not restore_training_random_state(legacy, device="cpu")
    with pytest.raises(ValueError, match="FP16 resume requires a checkpoint with saved RNG and GradScaler"):
        restore_training_random_state(legacy, device="cpu", scaler=torch.amp.GradScaler("cpu"))

    meta = _checkpoint("cpu")
    with pytest.raises(ValueError, match="checkpoint step mismatch"):
        restore_training_random_state({**meta, "step": 3}, device="cpu")
    meta[TRAINING_RANDOM_STATE_KEY]["ranks"][0]["torch_cpu"] = ""
    with pytest.raises(ValueError, match="checksum mismatch"):
        restore_training_random_state(meta, device="cpu")


def _distributed_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        random.seed(rank + 100)
        np.random.seed(rank + 100)
        torch.manual_seed(rank + 100)
        meta = _checkpoint("cpu")
        assert meta[TRAINING_RANDOM_STATE_KEY]["ranks"][0] != meta[TRAINING_RANDOM_STATE_KEY]["ranks"][1]
        expected = _draw("cpu")
        _draw("cpu")
        assert restore_training_random_state(meta, device="cpu")
        assert _draw("cpu") == expected
        # A rank-local failure must surface on all ranks.
        if rank == 1:
            del meta[TRAINING_RANDOM_STATE_KEY]["sha256"]
        with pytest.raises(ValueError, match="on rank 1"):
            restore_training_random_state(meta, device="cpu")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_random_state_is_rank_local(tmp_path):
    mp.spawn(_distributed_worker, args=((tmp_path / "rng-rdzv").as_uri(),), nprocs=2)
