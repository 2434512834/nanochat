"""Regression for finite FP16 MoE outputs whose routing dot products exceed 65504."""
import pytest
import torch

from nanochat.gpt import GPTConfig, MLP
from nanochat.latent_moe import LatentMoE
from nanochat.training_routes.experts import SparseExperts


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("backend", ["local", "grouped", "fused"])
def test_fp16_router_gradient_reduction(k, backend):
    device = "cpu" if backend == "local" else "cuda"
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("requires Ampere or newer CUDA GPU")
        pytest.importorskip("triton")

    cfg = GPTConfig(n_layer=1, n_head=1, n_kv_head=1, n_embd=64, experts=3,
                    expert_top_k=k, expert_hidden_dim=64, ffn_activation="relu2")
    layer = SparseExperts(cfg, MLP).to(device)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[2].fill_(-1)  # two equal probabilities, one empty expert
        for j, expert in enumerate(layer.experts):
            expert.c_fc.weight.copy_(torch.eye(64))
            expert.c_proj.weight.copy_((32 - 16 * j) * torch.eye(64))

    def run(dtype, mode):
        layer.grouped = layer.require_grouped = mode != "local"
        layer.fused = layer.require_fusion = mode == "fused"
        x = torch.ones((1, 1, 64), dtype=dtype, device=device, requires_grad=True)
        y = layer(x)
        # The sum of 64 products is 131072 or 65536 before softmax backward.
        loss = y.float().sum() * 64
        gradients = torch.autograd.grad(loss, (x, *layer.parameters()))
        return y.float(), loss, *(g.float() for g in gradients)

    expected = run(torch.float32, "local")
    assert expected[3].abs().max() > 0  # router
    actual = run(torch.float16, backend)
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref)


def test_fp16_latent_router_gradient_product():
    layer = LatentMoE(4, 2, experts=3, top_k=1).half()
    with torch.no_grad():
        for p in layer.parameters():
            p.zero_()
        layer.down.bias.fill_(1)
        for expert in layer.experts:
            expert[-1].bias[0] = 1025
        layer.up.weight.copy_(torch.eye(4, 2))
    y = layer(torch.ones(1, 4, dtype=torch.float16))
    # Keep the original rounded FP16 gate in forward. Even one backward
    # product (1025 * 64) needs FP32 before reduction.
    assert y[0, 0].item() == 341.5
    (y.float().sum() * 64).backward()
    logits = torch.zeros(3, requires_grad=True)
    loss = logits.softmax(-1).topk(1).values.sum() * 1025 * 64
    expected, = torch.autograd.grad(loss, logits)
    torch.testing.assert_close(layer.router.bias.grad, expected.half())

