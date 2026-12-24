"""Half-precision projection must not force token loss or reduction into half precision."""
import math

import pytest
import torch

from eval.core_eval import forward_model
from eval.loss_eval import evaluate_sft_metrics
from nanochat.gpt import GPT, GPTConfig, _supervised_cross_entropy
from nanochat.training_routes.chunked_loss import projected_loss


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_raw_loss_uses_float_reduction(dtype, reduction):
    scores = torch.zeros((16384, 128), dtype=dtype, requires_grad=True)
    targets = torch.zeros(16384, dtype=torch.long)
    actual = _supervised_cross_entropy(scores, targets, reduction)
    gold = scores.detach().float().requires_grad_()
    expected = torch.nn.functional.cross_entropy(gold, targets, reduction=reduction)
    assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(scores.grad, gold.grad.to(dtype), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_qwen4_projection_stays_raw_but_loss_paths_are_float(dtype):
    config = GPTConfig(n_layer=4, n_head=4, n_kv_head=2, n_embd=32, vocab_size=67,
                       sequence_len=16, compute_dtype="float32", text_profile="qwen4",
                       qsa_budget=8, ffn_activation="swiglu")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    states = torch.randn(2, 7, 32).to(dtype).requires_grad_()
    y = torch.full((2, 7), -1, dtype=torch.long)
    y[:, 1:3] = torch.tensor([2, 66])
    raw = model._project_logits(states)
    assert raw.dtype == dtype
    torch.testing.assert_close(raw, model.lm_head(states)[..., :67], rtol=0, atol=0)
    for ignore in (False, True):
        if ignore:
            y.fill_(-1)
        ref = torch.nn.functional.cross_entropy(raw.float().reshape(-1, 67), y.flatten(),
                                                ignore_index=-1, reduction="sum") / (y != -1).sum().clamp_min(1)
        for loss in (model._training_loss(states, y, "mean"),
                     model._sparse_supervised_loss(states, y, "mean", 5),
                     projected_loss(model._project_logits, states, y, 4, "mean", loss_fn=model._training_loss)):
            torch.testing.assert_close(loss, ref, atol=1e-6, rtol=1e-6)
            grad, = torch.autograd.grad(loss, states)
            assert torch.isfinite(grad).all()
            assert bool(grad.abs().sum()) == (not ignore)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_evaluation_scores_raw_logits_in_float(dtype):
    class Uniform:
        def get_device(self):
            return torch.device("cpu")

        def __call__(self, tokens):
            return torch.zeros((*tokens.shape, 128), dtype=dtype)

    model = Uniform()
    x = torch.tensor([[0, 1]])
    losses, pred = forward_model(model, x)
    assert losses.dtype == torch.float32
    assert losses[0, 0].item() == pytest.approx(math.log(128), abs=1e-6)
    assert torch.isnan(losses[0, -1]) and not pred.any()
    batch = [(x, torch.tensor([[1, 2]]), (0,), None)]
    stats = evaluate_sft_metrics(model, batch, 1, torch.ones(128, dtype=torch.long), 2)
    assert stats["target_ce"] == pytest.approx(math.log(128), abs=1e-6)
