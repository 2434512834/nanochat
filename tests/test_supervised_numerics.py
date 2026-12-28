"""Nonfinite ignored rows and finite means whose unnormalized sums overflow."""
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.chunked_loss import projected_loss


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def _raw_model(device, dtype):
    torch.manual_seed(74)
    config = GPTConfig(n_layer=4, n_head=4, n_kv_head=2, n_embd=32, vocab_size=67,
                       sequence_len=16, text_profile="qwen4", attention_layout="grouped-qsa", qsa_budget=8,
                       ffn_activation="swiglu", compute_dtype=dtype)
    model = GPT(config).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    return model


def test_mean_stays_finite_across_and_within_chunks(device):
    model = _raw_model(device, "float32")
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[0, 0] = 2e38
    states = torch.zeros(1, 3, 32, device=device)
    states[:, :, 0] = 1
    states.requires_grad_()
    labels = torch.tensor([[1, 1, -1]], device=device)
    per_token = model._training_loss(states, labels, "none")
    assert per_token.isfinite().all() and per_token.sum().isinf()
    expected = per_token.double().sum().div(2).float()
    for size in (0, 1, 2, 3):
        if size:
            loss = projected_loss(model._project_logits, states, labels, size, "mean",
                                  loss_fn=model._training_loss)
        else:
            loss = model._training_loss(states, labels, "mean")
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        dx, dw = torch.autograd.grad(loss, (states, model.lm_head.weight))
        assert dx.isfinite().all() and dw.isfinite().all()
        assert dx[0, 2].count_nonzero() == 0 and dx[0, 0, 0] == expected / 2
        assert dw[0, 0] == 1 and dw[1, 0] == -1
