"""A decreasing GPT loss can hide a frozen low-precision token embedding."""
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from test_base_four_step_resume import _exact


def _model(device):
    model = GPT(GPTConfig(
        n_layer=2, n_embd=128, n_head=4, n_kv_head=2, vocab_size=256,
        sequence_len=32, compute_dtype="bfloat16", embedding_precision="A",
    )).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    opt = model.setup_optimizer(
        matrix_lr=.001, embedding_lr=1e-6, scalar_lr=.001, unembedding_lr=.001,
    )
    return model, opt


def _update(model, opt, x, y):
    weight = model.transformer.wte.weight
    assert weight.dtype == torch.bfloat16
    slot = opt.state.get(weight, {})
    before = slot.get("master_weight", weight.detach())[17].float().clone()
    opt.zero_grad(set_to_none=True)
    loss = model(x, y)
    loss.backward()
    grad = weight.grad[17].detach().clone()
    assert torch.isfinite(grad).all() and grad.count_nonzero()
    opt.step()
    slot = opt.state[weight]
    assert "master_weight" in slot, "BF16 embedding loses sub-ULP updates without an accumulator"
    master = slot["master_weight"]
    assert master.dtype == torch.float32 and torch.isfinite(master).all()
    assert not torch.equal(master[17], before)
    _exact(weight.detach(), master.bfloat16())
    return loss.detach(), grad


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gpt_embedding_accumulates_and_restarts(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16")
    with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        torch.random.default_generator.manual_seed(70)
        if device == "cuda":
            torch.cuda.manual_seed(70)
        model, opt = _model(device)
        x = torch.full((2, 32), 17, dtype=torch.long, device=device)
        y = torch.full_like(x, 48)
        losses = []
        for step in range(1, 21):
            output = _update(model, opt, x, y)
            losses.append(output[0])
            if step == 2:
                w = model.transformer.wte.weight
                # Prove that restoring only the rounded model would lose information.
                assert not torch.equal(opt.state[w]["master_weight"][17], w[17].float())
                path = tmp_path / "step2.pt"
                torch.save((model.state_dict(), opt.state_dict()), path)
                weights, state = torch.load(path, map_location="cpu", weights_only=True)
                resumed, other = _model(device)
                resumed.load_state_dict(weights)
                other.load_state_dict(state, require_initialized=True)
            elif step > 2:
                _exact(output, _update(resumed, other, x, y))
            if step >= 2:
                _exact(model.state_dict(), resumed.state_dict())
                _exact(opt.state_dict(), other.state_dict())
        assert losses[-1] < losses[0]
