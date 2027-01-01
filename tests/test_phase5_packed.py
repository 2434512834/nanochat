"""A packed prefix must keep per-request smear and bigram state aligned."""

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.quantization.cache import PackedCache


@pytest.mark.parametrize("fault", ["prev_embedding", "prev_token", "allocation"])
@torch.inference_mode()
def test_packed_prefix_copy_is_atomic_and_does_not_broadcast_damaged_rows(monkeypatch, fault):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(191)
        model = GPT(GPTConfig(sequence_len=16, vocab_size=64, n_layer=1, n_head=2, n_kv_head=1,
                              n_embd=32, ngram_buckets=37, compute_dtype="float32", smear=True)).eval()
        model.init_weights()
        model.configure_attention_backend("cpu", "sdpa")
        model.smear_lambda.fill_(0.5)
        model.get_parameter("ngram.weight").normal_()
    ids = torch.arange(12).reshape(2, 6)
    src, dst = [PackedCache(model, 2, 8, "int4") for _ in range(2)]
    model(ids[:, :5], kv_cache=src)
    with monkeypatch.context() as patch:
        if fault == "allocation":
            clone = torch.Tensor.clone

            def injected(tensor, *args, **kwargs):
                if tensor.dtype == torch.long and tensor.shape == (2, 1):
                    raise torch.OutOfMemoryError("injected token allocation error")
                return clone(tensor, *args, **kwargs)

            patch.setattr(torch.Tensor, "clone", injected)
            with pytest.raises(torch.OutOfMemoryError, match="injected"):
                dst.prefill(src)
        else:
            patch.setattr(src, fault, getattr(src, fault)[:1])
            with pytest.raises(ValueError, match=fault):
                dst.prefill(src)
    assert dst.get_pos() == 0 and dst.state_owner is None
    assert dst.prev_token is None and dst.prev_embedding is None
    assert not dst.k_cache.any() and not dst.v_cache.any()
    assert (dst.ks == 1).all() and (dst.vs == 1).all()
    dst.prefill(src)
    torch.testing.assert_close(model(ids[:, 5:], kv_cache=dst), model(ids[:, 5:], kv_cache=src),
                               rtol=0, atol=0)
