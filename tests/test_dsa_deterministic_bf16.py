"""Exercise deterministic CUDA DSA via the public model/optimizer boundary."""
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="Requires CUDA BF16")
def test_dsa_deterministic_muon_and_full_attention(monkeypatch):
    old = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    original = torch.nn.functional.scaled_dot_product_attention
    called = []

    def observe(q, k, v, **kwargs):
        called.append((q.dtype, k.dtype, v.dtype, kwargs["attn_mask"].dtype))
        return original(q, k, v, **kwargs)

    def optimizer(sparse):
        cfg = GPTConfig(n_layer=2, n_head=4, n_kv_head=4, n_embd=128, vocab_size=512,
                        sequence_len=128, dsa_top_k=16 if sparse else None,
                        compute_dtype="bfloat16", window_pattern="L")
        model = GPT(cfg).cuda()
        model.init_weights()
        model.configure_attention_backend("cuda", "sdpa")
        groups = [g["use_bf16"] for g in model.setup_optimizer().param_groups if g["kind"] == "muon"]
        assert groups
        return model, set(groups)

    try:
        torch.use_deterministic_algorithms(False)
        assert optimizer(True)[1] == {True}
        torch.use_deterministic_algorithms(True)
        assert optimizer(False)[1] == {True}
        model, policy = optimizer(True)
        assert policy == {False}
        for block in model.transformer.h:
            block.attn.full_sequence_backend = "torch"
        monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", observe)
        tokens = torch.arange(128, device="cuda").view(2, 64)
        result = model(tokens)
        assert torch.isfinite(result).all()
        assert called == [(torch.float32,) * 4] * len(model.transformer.h)
    finally:
        torch.use_deterministic_algorithms(old, warn_only=warn)
