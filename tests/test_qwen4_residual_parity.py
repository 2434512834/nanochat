"""Qwen4 text residual and normalization graph checks.

The reference equations follow Qwen4MoeTextGatedResidual and
Qwen4MoeTextModel in the Hugging Face Qwen4 MoE implementation.
"""

import torch
import torch.nn.functional as F
import pytest

from nanochat.gpt import GPT, GPTConfig
from nanochat.residual import StreamGate


def _reference_hyper_connection(gate, streams):
    width = streams.size(-1)
    normed = F.rms_norm(streams.float(), (width,), eps=1e-6)
    normed = (normed * gate.scale).to(streams.dtype)
    flat = normed.flatten(-2)
    weights = torch.sigmoid(gate.up(F.silu(gate.down(flat) / 4)))
    mixed = (weights.reshape_as(streams) * normed).mean(-2)
    if gate.inject is None:
        return mixed
    injection = 2 * torch.sigmoid(gate.inject(flat) / 4)
    return mixed, injection.unsqueeze(-1)


def test_qwen4_hyper_connection_forward_and_gradient():
    torch.manual_seed(17)
    gate = StreamGate(32)
    gate.reset_parameters()
    streams = torch.randn(2, 3, 4, 32, requires_grad=True)
    actual_read, actual_gain = gate(streams)
    expected_read, expected_gain = _reference_hyper_connection(gate, streams)
    torch.testing.assert_close(actual_read, expected_read, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(actual_gain, expected_gain, atol=1e-7, rtol=1e-7)
    parameters = (streams, *gate.parameters())
    actual_grads = torch.autograd.grad(actual_read.square().sum() + actual_gain.square().sum(), parameters,
                                       retain_graph=True)
    expected_grads = torch.autograd.grad(expected_read.square().sum() + expected_gain.square().sum(), parameters)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)


def test_qwen4_text_trunk_starts_from_raw_embedding_and_skips_native_extras():
    torch.manual_seed(23)
    config = GPTConfig(n_layer=4, n_head=4, n_kv_head=2, n_embd=32, vocab_size=64,
                       sequence_len=16, compute_dtype="float32", text_profile="qwen4", attention_layout="grouped-qsa",
                       qwen_gated_streams=True, qsa_budget=8, ffn_activation="swiglu")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    model.eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    first_input = []
    final_streams = []
    hook = model.transformer.h[0].register_forward_pre_hook(
        lambda _module, args: first_input.append(args[0].detach().clone()))
    readout_hook = model.stream_readout.register_forward_pre_hook(
        lambda _module, args: final_streams.append(args[0].detach().clone()))
    with torch.no_grad():
        reference = model(ids)
        hidden = model(ids, logits_mode="hidden")
        for parameter in (model.resid_lambdas, model.x0_lambdas,
                          model.smear_lambda, model.backout_lambda):
            parameter.fill_(20)
        after = model(ids)
    hook.remove()
    readout_hook.remove()
    raw = model.transformer.wte(ids).unsqueeze(-2).expand(-1, -1, 4, -1)
    torch.testing.assert_close(first_input[0], raw, atol=0, rtol=0)
    torch.testing.assert_close(hidden, model.stream_readout(final_streams[1]), atol=0, rtol=0)
    torch.testing.assert_close(reference, after, atol=0, rtol=0)
    assert not any(p.requires_grad for p in (model.resid_lambdas, model.x0_lambdas,
                                             model.smear_lambda, model.backout_lambda,
                                             model.smear_gate.weight))
    states = torch.randn(2, 3, config.n_embd)
    torch.testing.assert_close(model._project_logits(states), model.lm_head(states)[..., :config.vocab_size],
                               atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_qwen4_loss_and_gradient_use_raw_logits(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(29)
    config = GPTConfig(n_layer=4, n_head=4, n_kv_head=2, n_embd=32, vocab_size=64,
                       sequence_len=16, compute_dtype="float32", text_profile="qwen4", attention_layout="grouped-qsa",
                       qwen_gated_streams=True, qsa_budget=8, qsa_reference_graph=True,
                       ffn_activation="swiglu")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    model.train()
    assert not model.fused_softcap_ce
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device=device)
    inputs, targets = ids[:, :-1], ids[:, 1:]
    logits = model(inputs)
    expected = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    actual = model(inputs, targets=targets)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    parameters = (model.transformer.wte.weight, model.transformer.h[0].attn.qkv.weight,
                  model.transformer.h[-1].attn.c_q.weight, model.lm_head.weight)
    got = torch.autograd.grad(actual, parameters, retain_graph=True)
    want = torch.autograd.grad(expected, parameters)
    for result, reference in zip(got, want):
        torch.testing.assert_close(result, reference, atol=1e-6, rtol=1e-6)
