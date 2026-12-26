from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nanochat.attention.kernel_linear import PerformerAttention, _performer_chunk, _slot_chunk
from nanochat.attention.linear import _decay_chunk
from nanochat.attention.recurrent import affine_scan, causal_depthwise
from nanochat.attention.ssm import MambaSelectiveSSM, _selective_decay


@pytest.mark.parametrize("gate_width", [1, 3])
def test_decay_chunk_matches_token_recurrence(gate_width):
    generator = torch.Generator().manual_seed(123)
    q, k = [torch.randn(2, 2, 7, 3, generator=generator, dtype=torch.float64).requires_grad_()
            for _ in range(2)]
    v = torch.randn(2, 2, 7, 5, generator=generator, dtype=torch.float64).requires_grad_()
    decay = -torch.rand(2, 2, 7, gate_width, generator=generator, dtype=torch.float64).requires_grad_()
    keep = torch.tensor([[1, 1, 0, 1, 1, 1, 1], [1, 1, 1, 1, 0, 1, 0]], dtype=torch.bool)
    incoming = torch.randn(2, 2, 3, 5, generator=generator, dtype=torch.float64).requires_grad_()
    state = incoming
    pieces = []
    for span in (slice(0, 3), slice(3, 6), slice(6, 7)):
        piece, state = _decay_chunk(q[:, :, span], k[:, :, span], v[:, :, span], decay[:, :, span],
                                    state, keep[:, span])
        pieces.append(piece)
    actual = torch.cat(pieces, dim=2)

    reference_state = incoming
    expected = []
    for step in range(q.size(2)):
        rate = decay[:, :, step].exp() * keep[:, step, None, None]
        writes = k[:, :, step].unsqueeze(-1) * v[:, :, step].unsqueeze(-2)
        reference_state = rate.unsqueeze(-1) * reference_state + writes
        expected.append((q[:, :, step].unsqueeze(-1) * reference_state).sum(dim=-2))
    expected = torch.stack(expected, dim=2)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(state, reference_state)
    params = (q, k, v, decay, incoming)
    actual_grads = torch.autograd.grad(actual.square().sum() + state.square().sum(), params)
    expected_grads = torch.autograd.grad(expected.square().sum() + reference_state.square().sum(), params)
    torch.testing.assert_close(actual_grads, expected_grads)


def test_parallel_affine_scan_and_convolution_match_token_updates():
    generator = torch.Generator().manual_seed(44)
    decay = torch.rand(2, 17, 3, generator=generator, dtype=torch.float64)
    tokens = torch.randn(2, 17, 3, generator=generator, dtype=torch.float64)
    incoming = torch.randn(2, 3, generator=generator, dtype=torch.float64)
    taps = torch.randn(3, 4, generator=generator, dtype=torch.float64)
    history = torch.randn(2, 3, 3, generator=generator, dtype=torch.float64)
    keep = torch.ones(2, 17, dtype=torch.bool)
    keep[0, 7] = False
    keep[1, 3] = keep[1, 16] = False
    filtered, final_history = causal_depthwise(tokens, history, taps, keep)
    zeroed = decay.masked_fill(~keep.unsqueeze(-1), 0)
    actual = affine_scan(zeroed, filtered, incoming)

    state, expected = incoming, []
    for token in range(tokens.size(1)):
        history = history.masked_fill(~keep[:, token, None, None], 0)
        window = torch.cat((history, tokens[:, token:token + 1]), dim=1)
        update = (window * taps.T).sum(dim=1)
        state = zeroed[:, token] * state + update
        history = window[:, 1:]
        expected.append(state)
    torch.testing.assert_close(actual, torch.stack(expected, dim=1))
    torch.testing.assert_close(final_history, history)


def test_mamba_decay_preserves_normal_fp32_values_and_gradients():
    generator = torch.Generator().manual_seed(43)
    logits = torch.randn(2, 7, 5, generator=generator).requires_grad_()
    a_log = torch.randn(5, 4, generator=generator).requires_grad_()
    step = F.softplus(logits)
    rates = -a_log.exp()
    actual = _selective_decay(logits, step, a_log, rates)
    expected = (step.unsqueeze(-1) * rates).exp()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    parameters = (logits, a_log)
    actual_grads = torch.autograd.grad(actual.sum(), parameters, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.sum(), parameters)
    torch.testing.assert_close(actual_grads, expected_grads, atol=0, rtol=0)


def test_mamba_decay_combines_extreme_rates_with_tiny_steps():
    logits = torch.tensor([[[-150.], [-102.], [-90.], [0.], [1e36]]], requires_grad=True)
    a_log = torch.tensor([[150., 102., 90., 75., -83., -120.]], requires_grad=True)
    actual = _selective_decay(logits, F.softplus(logits), a_log, -a_log.clamp(max=88.).exp())
    expected = (-F.softplus(logits.double()).unsqueeze(-1) * a_log.double().exp()).exp().float()
    torch.testing.assert_close(actual, expected, rtol=3e-6, atol=2e-7)
    # A step that rounds to zero in FP32 has a representable decay and gradient
    # when paired with a large rate.
    torch.testing.assert_close(actual[0, 0, 0, 0], torch.tensor(-1.).exp())
    parameters = (logits, a_log)
    actual_grads = torch.autograd.grad(actual.sum(), parameters)
    expected_grads = torch.autograd.grad(expected.sum(), parameters)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=3e-6, atol=4e-7)


def test_mamba_layer_backpropagates_through_saturated_decay():
    module = MambaSelectiveSSM(SimpleNamespace(n_embd=8), 0)
    with torch.no_grad():
        module.a_log.fill_(90.)
    tokens = torch.randn(2, 35, 8, generator=torch.Generator().manual_seed(77))
    output = module(tokens, None, (-1, 0), None)
    assert output.isfinite().all()
    output.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())
    assert torch.count_nonzero(module.a_log.grad) == 0
    assert torch.count_nonzero(module.c_proj.weight.grad) > 0


def test_slot_read_matches_separate_key_and_value_memories():
    generator = torch.Generator().manual_seed(48)
    q, k, v = [torch.randn(2, 5, 2, 3, generator=generator, dtype=torch.float64) for _ in range(3)]
    log_decay = -torch.rand(2, 5, 2, 4, generator=generator, dtype=torch.float64)
    initial = torch.randn(2, 2, 4, 6, generator=generator, dtype=torch.float64)
    keep = torch.tensor([[1, 0, 1, 1, 1], [1, 1, 1, 0, 1]], dtype=torch.bool)
    actual, state = _slot_chunk(q, torch.cat((k, v), dim=-1), log_decay, initial, keep)

    keys, values = initial.chunk(2, dim=-1)
    expected = []
    for token in range(q.size(1)):
        rate = log_decay[:, token].exp().unsqueeze(-1)
        retain = rate * keep[:, token, None, None, None]
        keys = retain * keys + (1 - rate) * k[:, token].unsqueeze(-2)
        values = retain * values + (1 - rate) * v[:, token].unsqueeze(-2)
        probabilities = torch.einsum("bhd,bhmd->bhm", q[:, token], keys).softmax(-1)
        expected.append(torch.einsum("bhm,bhmd->bhd", probabilities, values))
    torch.testing.assert_close(actual, torch.stack(expected, dim=1))
    torch.testing.assert_close(state, torch.cat((keys, values), dim=-1))


def test_performer_running_normalizer_matches_dense_kernel():
    generator = torch.Generator().manual_seed(72)
    log_q, log_k = [torch.randn(2, 2, 7, 8, generator=generator) for _ in range(2)]
    log_k += torch.tensor([0., 10., 30., 80., -10., 60., 70.])[None, None, :, None]
    v = torch.randn(2, 2, 7, 5, generator=generator)
    parameters = tuple(tensor.requires_grad_() for tensor in (log_q, log_k, v))
    keep = torch.tensor([[1, 1, 1, 1, 0, 1, 1], [1, 1, 1, 0, 1, 1, 1]], dtype=torch.bool)
    accumulated = torch.zeros(2, 2, 8, 6)
    peak = torch.full((2, 2, 8), -torch.inf)
    chunks = []
    for start, end in ((0, 3), (3, 6), (6, 7)):
        span = slice(start, end)
        actual, accumulated, peak = _performer_chunk(
            log_q[:, :, span], log_k[:, :, span], F.pad(v[:, :, span], (0, 1), value=1),
            accumulated, peak, keep[:, span])
        chunks.append(actual)

    scores = log_q.double().exp() @ log_k.double().exp().transpose(-1, -2)
    documents = (~keep).cumsum(dim=1)
    visible = (documents.unsqueeze(-1) == documents.unsqueeze(-2)).tril()
    scores = scores.masked_fill(~visible.unsqueeze(1), 0)
    expected = (scores / scores.sum(-1, keepdim=True)) @ v.double()
    actual = torch.cat(chunks, dim=2)
    torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=2e-7)
    actual_grads = torch.autograd.grad(actual.square().sum(), parameters)
    expected_grads = torch.autograd.grad(expected.square().sum(), parameters)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=3e-5, atol=3e-6)


def test_performer_single_token_with_disjoint_feature_peaks_returns_value():
    module = PerformerAttention(SimpleNamespace(n_embd=8, n_head=1), 0).eval()
    with torch.no_grad():
        module.qkv.weight.zero_()
        module.qkv.weight[0, 0] = 200
        module.qkv.weight[8, 0] = -200
        module.qkv.weight[16:, 0] = torch.arange(1., 9.)
        module.c_proj.weight.copy_(torch.eye(8))
        actual = module(torch.ones(1, 1, 8), None, (-1, 0), None)
    torch.testing.assert_close(actual, torch.arange(1., 9.).view(1, 1, -1))


def test_performer_preserves_smaller_key_features_in_cached_chunks():
    log_q = torch.tensor([[[[0., 0.], [400., -400.], [800., -800.]]]])
    log_k = torch.tensor([[[[0., 400.], [-200., 500.], [-400., 600.]]]])
    values = torch.tensor([[[[5., 1.], [11., 1.], [23., 1.]]]])
    state = torch.zeros(1, 1, 2, 2)
    peak = torch.full((1, 1, 2), -torch.inf)
    first, state, peak = _performer_chunk(log_q[:, :, :1], log_k[:, :, :1], values[:, :, :1], state, peak, None)
    rest, _, _ = _performer_chunk(log_q[:, :, 1:], log_k[:, :, 1:], values[:, :, 1:], state, peak, None)
    reference_kernel = torch.logsumexp(log_q.double().unsqueeze(-2) + log_k.double().unsqueeze(-3), dim=-1)
    reference_kernel = reference_kernel.masked_fill(torch.ones(3, 3, dtype=torch.bool).triu(1), -torch.inf)
    expected = (reference_kernel.softmax(-1) @ values[..., :1].double()).float()
    torch.testing.assert_close(torch.cat((first, rest), dim=2), expected)
