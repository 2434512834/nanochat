from copy import deepcopy
import inspect

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nanochat.gpt import GPT, GPTConfig
from nanochat.optim import MuonAdamW, muon_step_fused, polar_express_coeffs, polar_express_coeffs_8
from scripts.generate_pe8 import schedule


def test_eight_step_coefficients():
    assert len(polar_express_coeffs_8) == 8
    for actual, expected in zip(polar_express_coeffs_8, schedule()):
        assert actual == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("steps", [5, 8])
@pytest.mark.parametrize("rows", [0, 8, 2])
def test_iteration_count_and_gram_shape(steps, rows):
    shapes = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.bmm.default:
                shapes.append(tuple(out.shape))
            return out

    grad = torch.randn(2, 24, 8)
    param = torch.zeros_like(grad)
    with Recorder():
        inspect.unwrap(muon_step_fused)(
            grad, param, torch.zeros_like(grad), torch.zeros(2, 24, 1),
            *map(torch.tensor, (0.95, 0.02, 0., 0.9)), steps, -1, False, rows,
        )
    assert len(shapes) == 3 * steps
    assert shapes[::3] == [(48 // (rows or 24), rows or 8, rows or 8)] * steps
    assert torch.isfinite(param).all() and param.norm() > 0


def test_only_gdn_qkv_is_split_and_resume_checks_layout():
    # FFN width deliberately collides with the QKV matrix shape.
    model = GPT(GPTConfig(n_layer=4, n_embd=128, n_head=2, n_kv_head=2,
                          sequence_len=128, vocab_size=256, qsa_budget=16,
                          ffn_hidden_dim=384, ffn_activation="swiglu"))
    head = model.setup_optimizer(gdn_qkv_split="head")
    proj = model.setup_optimizer(gdn_qkv_split="projection")
    for opt, rows in ((head, 64), (proj, 128)):
        affected = {p for group in opt.param_groups if group.get("block_rows") == rows
                    for p in group["params"]}
        assert affected == {b.attn.qkv.weight for b in model.transformer.h[:3]}
        opt.load_state_dict(opt.state_dict())
    with pytest.raises(ValueError, match="block_rows"):
        head.load_state_dict(proj.state_dict())


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_grouped_gdn_projection_uses_the_entire_value_matrix(device):
    model = GPT(GPTConfig(n_layer=4, n_embd=64, n_head=2, n_kv_head=2,
                          sequence_len=64, vocab_size=256, qsa_budget=16,
                          attention_layout="grouped-qsa", ffn_hidden_dim=256)).to(device)
    qkv = model.transformer.h[0].attn.qkv.weight
    assert qkv.shape == (256, 64)
    layout = model.setup_optimizer(gdn_qkv_split="projection", muon_ns_steps=3)
    group = next(g for g in layout.param_groups if any(p is qkv for p in g["params"]))
    assert {id(p) for p in group["params"]} == {id(b.attn.qkv.weight) for b in model.transformer.h[:3]}
    optimizer = MuonAdamW([dict(group, params=[qkv], use_bf16=False)])

    rng = torch.Generator().manual_seed(42)
    initial = torch.randn(qkv.shape, generator=rng)
    grad = torch.randn(qkv.shape, generator=rng)
    with torch.no_grad():
        qkv.copy_(initial)
    qkv.grad = grad.to(device, copy=True)
    optimizer.step()
    actual = qkv.detach().cpu()

    # Independent per-projection polynomial in FP64. Keep the existing
    # full-parameter moment, normalization and effective LR conventions.
    direction = grad.double() * (1 - group["momentum"] ** 2)
    target = direction.norm() / direction.shape[0] ** 0.5
    direction *= target / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    updates = []
    for block in direction.split((64, 64, 128)):
        x = block / (block.norm() * 1.01 + 1e-6)
        for a, b, c in polar_express_coeffs[:3]:
            gram = x.T @ x
            x = x @ (a * torch.eye(gram.shape[0], dtype=x.dtype) + b * gram + c * (gram @ gram))
        updates.append(x)
    direction = torch.cat(updates)
    direction *= 64 ** 0.5 / direction.norm()
    variance = (1 - group["beta2"]) * direction.square().mean(dim=-1, keepdim=True)
    preconditioned = direction * variance.clamp_min(1e-10).rsqrt()
    direction = preconditioned * (direction.norm() / preconditioned.norm())
    effective_lr = group["lr"] * (256 / 64) ** 0.5
    torch.testing.assert_close(actual, (initial - effective_lr * direction).float(), atol=2e-6, rtol=2e-6)
    assert group.get("block_splits") == (64, 64, 128)
    checkpoint = deepcopy(optimizer.state_dict())
    optimizer.load_state_dict(checkpoint, require_initialized=True)
    checkpoint["param_groups"][0].pop("block_splits")
    with pytest.raises(ValueError, match="block_splits"):
        optimizer.load_state_dict(checkpoint, require_initialized=True)
    for requested, size in (("whole", 0), ("head", 32)):
        other = model.setup_optimizer(gdn_qkv_split=requested)
        bindings = [g for g in other.param_groups if any(p is qkv for p in g["params"])]
        assert len(bindings) == 1 and bindings[0]["block_rows"] == size
        assert not bindings[0].get("block_splits")
