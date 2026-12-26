"""Embedding AdamW state storage and precision-preserving checkpoint restore."""

from copy import deepcopy

import pytest
import torch

from nanochat.optim import MuonAdamW


def make_optimizer(param, *, state_dtype="float32"):
    return MuonAdamW([dict(
        kind="adamw", params=[param], lr=0.01, betas=(0.8, 0.95),
        eps=1e-10, weight_decay=0.001, state_dtype=state_dtype,
    )])


def test_fp32_moments_survive_bf16_parameter_checkpoint_restore():
    param = torch.nn.Parameter(torch.ones(8, 4, dtype=torch.bfloat16))
    optimizer = make_optimizer(param)
    # The low bits make a BF16 round trip observably lossy.
    moment = torch.linspace(0.1, 0.9, param.numel(), dtype=torch.float32).reshape(param.shape)
    moment += 2 ** -17
    assert not torch.equal(moment, moment.to(torch.bfloat16).float())
    optimizer.state[param] = {
        "step": 4,
        "master_version": 1, "master_dtype": param.dtype, "master_weight": param.detach().float(),
        "exp_avg": moment.clone(),
        "exp_avg_sq": (moment.square() + 2 ** -20).clone(),
    }
    saved = deepcopy(optimizer.state_dict())

    restored_param = torch.nn.Parameter(param.detach().clone())
    restored = make_optimizer(restored_param)
    restored.load_state_dict(saved)
    state = restored.state[restored_param]
    assert state["step"] == 4
    for name in ("exp_avg", "exp_avg_sq"):
        assert state[name].dtype == torch.float32
        assert state[name].device == restored_param.device
        assert state[name].data_ptr() != saved["state"][0][name].data_ptr()
        torch.testing.assert_close(state[name], optimizer.state[param][name], rtol=0, atol=0)


def test_state_policy_mismatch_rejected_before_loading():
    param = torch.nn.Parameter(torch.ones(8, 4, dtype=torch.bfloat16))
    optimizer = make_optimizer(param)
    optimizer.state[param] = {
        "step": 1,
        "exp_avg": torch.ones_like(param, dtype=torch.float32),
        "exp_avg_sq": torch.ones_like(param, dtype=torch.float32),
    }
    saved = deepcopy(optimizer.state_dict())
    default_param = torch.nn.Parameter(param.detach().clone())
    default_optimizer = make_optimizer(default_param, state_dtype="param")
    with pytest.raises(ValueError, match="state dtype policy"):
        default_optimizer.load_state_dict(saved)
    assert not default_optimizer.state


@pytest.mark.parametrize("state_dtype", ["float32", "param"])
def test_moment_shape_mismatch_rejected_before_loading(state_dtype):
    param = torch.nn.Parameter(torch.ones(8, 4, dtype=torch.bfloat16))
    optimizer = make_optimizer(param, state_dtype=state_dtype)
    optimizer.state[param] = {
        "step": 1,
        "exp_avg": torch.ones_like(param, dtype=torch.float32),
        "exp_avg_sq": torch.ones_like(param, dtype=torch.float32),
    }
    saved = deepcopy(optimizer.state_dict())
    saved["state"][0]["exp_avg_sq"] = torch.ones(2, 16, dtype=torch.float32)
    restored_param = torch.nn.Parameter(param.detach().clone())
    restored = make_optimizer(restored_param, state_dtype=state_dtype)
    with pytest.raises(ValueError, match="invalid exp_avg_sq shape"):
        restored.load_state_dict(saved)
    assert not restored.state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused optimizer step needs CUDA")
def test_fp32_moment_resume_matches_uninterrupted_cuda_step():
    torch.manual_seed(123)
    source_param = torch.nn.Parameter(torch.randn(32, 16, device="cuda", dtype=torch.bfloat16))
    source = make_optimizer(source_param)
    for index in range(3):
        source_param.grad = torch.randn(
            source_param.shape, generator=torch.Generator(device="cuda").manual_seed(index),
            device="cuda", dtype=torch.bfloat16,
        )
        source.step()
    saved_param = source_param.detach().clone()
    saved_optimizer = deepcopy(source.state_dict())

    restored_param = torch.nn.Parameter(saved_param.clone())
    restored = make_optimizer(restored_param)
    restored.load_state_dict(saved_optimizer)
    for name in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            restored.state[restored_param][name], source.state[source_param][name],
            rtol=0, atol=0,
        )

    next_grad = torch.randn(
        source_param.shape, generator=torch.Generator(device="cuda").manual_seed(900),
        device="cuda", dtype=torch.bfloat16,
    )
    source_param.grad = next_grad.clone()
    restored_param.grad = next_grad.clone()
    source.step()
    restored.step()
    torch.testing.assert_close(restored_param, source_param, rtol=0, atol=0)
    for name in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            restored.state[restored_param][name], source.state[source_param][name],
            rtol=0, atol=0,
        )
