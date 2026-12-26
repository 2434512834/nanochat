"""Bit-level regression for the BF16 SwiGLU shared by dense and grouped FFNs."""
import pytest
import torch
import torch.nn.functional as F

from nanochat.gpt import GPTConfig, MLP


def _layer(device):
    if device == "cuda":
        if not (torch.version.cuda and torch.cuda.is_available()
                and torch.cuda.is_bf16_supported(including_emulation=False)):
            pytest.skip("requires CUDA with native BF16")
        pytest.importorskip("triton")
    layer = MLP(GPTConfig(n_embd=64, ffn_hidden_dim=192, ffn_activation="swiglu")).to(device)
    layer.fused_swiglu = True
    return layer


def _forward_backward(layer, gate, value, dy, *, fused):
    y = layer.gated_product(gate, value) if layer is not None else F.silu(gate) * value
    if layer is not None:
        assert (type(y.grad_fn).__name__ == "FusedSwiGLUBackward") == fused
    return y, *torch.autograd.grad(y, (gate, value), dy)


def _assert_bits(actual, expected):
    for got, ref in zip(actual, expected, strict=True):
        assert got.dtype == ref.dtype == torch.bfloat16
        # Compare signed zeros, subnormals and NaN representations too.
        torch.testing.assert_close(got.view(torch.int16), ref.view(torch.int16), atol=0, rtol=0)


def _inputs(case, device):
    if isinstance(case, tuple):
        rng = torch.Generator(device=device).manual_seed(7319)

        def noise(shape):
            return torch.randn(shape, generator=rng, device=device).bfloat16()

        return noise(case), noise(case), noise((*case, 2))[..., 0]
    gates = torch.arange(65536, device=device).to(torch.int16).view(torch.bfloat16)
    if case == "all_gate_bits":
        return gates, torch.ones_like(gates), torch.ones_like(gates)
    # Cross every BF16 mantissa in [1, 2) with the finite gates near SiLU's transition.
    scales = torch.arange(0x3F80, 0x4000, device=device).to(torch.int16).view(torch.bfloat16)
    selected = gates[torch.isfinite(gates) & (gates.abs() <= 96)]
    gate = selected[:, None].expand(-1, len(scales)).contiguous()
    return gate, torch.ones_like(gate), scales.expand_as(gate)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("case", [(1,), (7, 133), (4096, 1408), "all_gate_bits", "gate_mantissas"])
def test_swiglu_bf16_forward_and_backward(device, case):
    layer = _layer(device)
    gate, value, dy = _inputs(case, device)
    inputs = (gate.requires_grad_(), value.requires_grad_(), dy)
    expected = _forward_backward(None, *inputs, fused=False)
    actual = _forward_backward(layer, *inputs, fused=device == "cuda")
    _assert_bits(actual, expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_swiglu_eager_guards(device):
    layer = _layer(device)
    for case in ("empty", "strided", "eval", "disabled", "float32", "float16"):
        layer.train(case != "eval")
        layer.fused_swiglu = case != "disabled"
        dtype = {"float32": torch.float32, "float16": torch.float16}.get(case, torch.bfloat16)
        shape = (2, 0 if case == "empty" else 7, 3)
        gate, value, dy = (torch.randn(shape, device=device, dtype=dtype) for _ in range(3))
        if case == "strided":
            gate = gate.transpose(1, 2).contiguous().transpose(1, 2)
            assert not gate.is_contiguous()
        inputs = (gate.requires_grad_(), value.requires_grad_(), dy)
        expected = _forward_backward(None, *inputs, fused=False)
        actual = _forward_backward(layer, *inputs, fused=False)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_swiglu_graph_replays_new_inputs():
    layer = _layer("cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gate, value, dy = (torch.randn(128, 192, device="cuda", dtype=torch.bfloat16)
                           for _ in range(3))
        inputs = (gate.requires_grad_(), value.requires_grad_(), dy)
        for _ in range(3):
            _forward_backward(layer, *inputs, fused=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = _forward_backward(layer, *inputs, fused=True)
        for _ in range(2):
            with torch.no_grad():
                for tensor in inputs:
                    tensor.normal_()
            graph.replay()
            _assert_bits(captured, _forward_backward(None, *inputs, fused=False))
    torch.cuda.current_stream().wait_stream(stream)
