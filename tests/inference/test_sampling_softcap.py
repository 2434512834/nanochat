import pytest
import torch

from chat.engine import apply_logits_softcap, sample_next_token


DEVICES = ("cpu", pytest.param("cuda", marks=(
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sampling_softcap_keeps_hard_vocabulary_masks(device, dtype):
    logits = torch.tensor([[float("-inf"), -100.0, float("-inf")]], device=device, dtype=dtype)
    assert sample_next_token(logits, None, temperature=0, logits_softcap=2).item() == 1
    row_batch = logits.expand(64, -1)
    for options in ({}, {"top_k": 1}, {"top_p": 0.2}):
        tokens, logprobs = sample_next_token(
            row_batch, torch.Generator(device=device).manual_seed(42),
            logits_softcap=2, return_logprobs=True, **options,
        )
        assert tokens.eq(1).all()
        assert logprobs.eq(0).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sampling_softcap_preserves_score_order_at_saturation(device, dtype):
    logits = torch.tensor([[100.0, 101.0, -100.0]], device=device, dtype=dtype)
    assert sample_next_token(logits, None, temperature=0, logits_softcap=2).item() == 1
    token, logprob = sample_next_token(
        logits, torch.Generator(device=device).manual_seed(42),
        top_k=1, logits_softcap=2, return_logprobs=True,
    )
    assert token.item() == 1
    assert logprob.item() == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("dtype", "cap"), [
    (torch.float16, 1e-8),
    (torch.float16, 2e-6),
    (torch.bfloat16, 1e-40),
    (torch.float32, 1e-40),
    (torch.float32, 1e-50),
])
def test_sampling_softcap_handles_tiny_positive_caps(device, dtype, cap):
    logits = torch.tensor([[0.0, 1.0, -1.0], [cap, -cap, 0.0]], device=device, dtype=dtype)
    expected = (cap * (logits.double() / cap).tanh()).to(dtype)
    torch.testing.assert_close(apply_logits_softcap(logits, cap), expected, rtol=0, atol=0)
    _, logprobs = sample_next_token(
        logits, torch.Generator(device=device).manual_seed(42),
        logits_softcap=cap, return_logprobs=True,
    )
    assert torch.isfinite(logprobs).all()
