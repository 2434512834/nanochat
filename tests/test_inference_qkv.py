"""Dense generation-only QKV packing must not change the training checkpoint."""
from dataclasses import asdict

import pytest
import torch

from nanochat import checkpoint_manager as checkpoints
from nanochat.gpt import GPT, GPTConfig
from nanochat.inference import load_inference_model
from test_checkpoint_manager import make_tokenizer
from test_kv_cache_gpt import make_cache


@pytest.mark.parametrize("kv", [1, 2, 4])
def test_prepack_load_project_and_cache(tmp_path, monkeypatch, kv):
    monkeypatch.setattr(checkpoints, "get_base_dir", lambda: str(tmp_path))
    monkeypatch.setenv("NANOCHAT_DTYPE", "float32")
    torch.manual_seed(42)
    tok = make_tokenizer()
    config = GPTConfig(n_layer=2, n_head=4, n_kv_head=kv, n_embd=128, sequence_len=16,
                       vocab_size=tok.get_vocab_size(), compute_dtype="float32")
    m = GPT(config)
    m.init_weights()
    for b in m.transformer.h:
        torch.nn.init.normal_(b.attn.c_proj.weight, std=.02)
    directory = tmp_path / checkpoints.CHECKPOINT_FAMILIES["base"] / "tiny"
    directory.mkdir(parents=True)
    checkpoints.save_checkpoint(directory, 1, m.state_dict(), None, {"model_config": asdict(config)},
                                tokenizer=tok)
    args = dict(model_tag="tiny", step=1, attention_backend="sdpa", diagnostic_checkpoint=True)
    device = torch.device("cpu")
    ref, _, _ = load_inference_model("base", device, **args)
    fused, _, meta = load_inference_model("base", device, prepack_qkv=True, **args)
    assert meta["inference_weights"]["prepacked_qkv_bytes"] == 2 * (4 + 2*kv) * 32 * 128 * 4
    assert not hasattr(ref.transformer.h[0].attn, "_packed_qkv")
    assert list(fused.state_dict()) == list(m.state_dict())
    for name, value in fused.state_dict().items():
        assert torch.equal(value, m.state_dict()[name])
    with pytest.raises(ValueError, match="resident"):
        load_inference_model("base", device, prepack_qkv=True, resident_weights=False, **args)
    ids = torch.arange(11)[None]
    calls = []
    for b in fused.transformer.h:
        b.attn.c_q.register_forward_hook(lambda *a: calls.append(1))
    with pytest.raises(RuntimeError, match="gradients disabled"):
        fused(ids)
    with torch.inference_mode():
        expected = ref(ids)
        torch.testing.assert_close(fused(ids), expected, rtol=1e-5, atol=1e-6)
        cache = make_cache(fused)
        actual = torch.cat([fused(x, kv_cache=cache) for x in ids.split([5, 5, 1], dim=1)], dim=1)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        assert not calls
        fused.transformer.h[0].attn.c_k.weight.add_(1)
        with pytest.raises(RuntimeError, match="weights changed"):
            fused(ids)
    m(ids, ids).backward()
    assert m.transformer.h[0].attn.c_k.weight.grad.isfinite().all()


def test_prepack_rejects_non_dense(monkeypatch):
    model = GPT(GPTConfig(n_layer=1, n_head=4, n_kv_head=4, n_embd=128, sequence_len=32,
                          vocab_size=256, dsa_top_k=8, compute_dtype="float32"))
    model.init_weights()
    monkeypatch.setattr(checkpoints, "load_model", lambda *args, **kwargs: (model.eval(), None, {}))
    with pytest.raises(ValueError, match="dense"):
        load_inference_model("base", torch.device("cpu"), prepack_qkv=True)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="CUDA BF16")
def test_resident_bf16_packed_incremental(monkeypatch):
    torch.manual_seed(42)
    cfg = GPTConfig(n_layer=2, n_head=4, n_kv_head=2, n_embd=128, sequence_len=16,
                    vocab_size=256, compute_dtype="bfloat16")
    model = GPT(cfg).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    for b in model.transformer.h:
        torch.nn.init.normal_(b.attn.c_proj.weight, std=.02)
    model.eval()
    ids = torch.arange(11, device="cuda")[None]
    with torch.inference_mode():
        expected = model(ids)
    monkeypatch.setattr(checkpoints, "load_model", lambda *args, **kwargs: (model, None, {}))
    packed, _, meta = load_inference_model("base", torch.device("cuda"), prepack_qkv=True,
                                          inference_dtype="bfloat16")
    assert meta["inference_weights"]["enabled"]
    assert packed.transformer.h[0].attn._packed_qkv.dtype == torch.bfloat16
    with torch.inference_mode():
        cache = make_cache(packed)
        logits = torch.cat([packed(x, kv_cache=cache) for x in ids.split([7, 3, 1], dim=1)], dim=1)
        assert torch.isfinite(logits).all()
        assert (logits - expected).norm() / expected.norm() < 0.01

