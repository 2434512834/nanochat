from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch

from nanochat.attention_common import CausalSelfAttention
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.common import resolve_precision_policy
from nanochat.engine import KVCache
from nanochat.gpt import GPT
from nanochat.model_config import RoPEConfig, bind_model_config, parse_model_config
from test_checkpoint_manager import make_tokenizer, small_config


def _model(position, device="cpu"):
    cfg = replace(small_config(make_tokenizer()), n_embd=128, n_head=2, n_kv_head=1,
                  compute_dtype="float32", position=position)
    model = GPT(cfg).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    return model


@pytest.mark.parametrize(("base", "factor", "width"), [(1_000_000, 0.5, 32), (10_000_000, 0.25, 16)])
def test_hprope_matches_native_frequency_formula_and_leaves_tail(base, factor, width):
    model = _model(RoPEConfig(mode="hprope", base=base, partial_rotary_factor=factor))
    assert model.cos.size(-1) == width // 2
    attention = model.transformer.h[0].attn
    assert isinstance(attention, CausalSelfAttention)
    x = torch.randn(1, 8, 128, requires_grad=True)
    q, k, _ = attention.project(x, (model.cos, model.sin))
    # Project at position zero to get the unrotated, normalized Q/K with the
    # same projection and normalization used at every other position.
    raw_q, raw_k, _ = attention.project(x, (model.cos[:, :1], model.sin[:, :1]))
    angles = torch.outer(torch.arange(8, dtype=torch.float64),
                         base ** (-torch.arange(0, width, 2, dtype=torch.float64) / width))
    phase = torch.polar(torch.ones_like(angles), -angles)[None, :, None, :]
    for raw, rotated in ((raw_q, q), (raw_k, k)):
        first, second = raw[..., :width].double().chunk(2, dim=-1)
        expected = torch.complex(first, second) * phase
        torch.testing.assert_close(rotated[..., :width], torch.cat((expected.real, expected.imag), -1).float())
        # The rotary multiply leaves the tail untouched. The subsequent
        # full-head RMSNorm can still introduce a rounding difference.
        torch.testing.assert_close(raw[..., width:], rotated[..., width:])
    (q.sum() + k.sum()).backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_hprope_gqa_cache_and_checkpoint(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    position = RoPEConfig(mode="hprope", initial_max_position=2, max_position_embeddings=12)
    assert (position.base, position.partial_rotary_factor) == (1_000_000, 0.5)
    model = _model(position, device).eval()
    cfg = model.config
    binding = bind_model_config(cfg)
    assert parse_model_config(binding, require_digest=True).position == position
    tokenizer = make_tokenizer()
    save_checkpoint(tmp_path, 0, model.state_dict(), None, binding, tokenizer=tokenizer)
    precision = resolve_precision_policy(torch.device(device), "float32")
    restored, _, _ = build_model(tmp_path, 0, torch.device(device), "eval", attention_backend="sdpa",
                                 precision_policy=precision)
    cache = KVCache(1, 1, 8, 64, 1, device, restored.compute_dtype, **restored.kv_cache_options())
    tokens = torch.arange(1, 9, device=device)[None]
    with torch.inference_mode():
        actual = torch.cat([restored(part, kv_cache=cache) for part in tokens.split((2, 3, 3), dim=1)], dim=1)
        expected = model(tokens)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
    assert restored.config.position == position


def test_hprope_rejects_unsupported_geometry_and_routes():
    cfg = replace(small_config(make_tokenizer()), position=RoPEConfig(mode="hprope"))
    with pytest.raises(ValueError, match="positive and even"):
        GPT(replace(cfg, position=RoPEConfig(mode="hprope", partial_rotary_factor=0.1)))
    with pytest.raises(ValueError, match="only with existing MHA/GQA"):
        GPT(replace(cfg, use_mla=True))
    with pytest.raises(ValueError, match="base > 100000"):
        GPT(replace(cfg, position=RoPEConfig(mode="hprope", base=100_000)))


def test_hprope_on_modelscope_longbench_contexts():
    dataset = os.environ.get("NANOCHAT_HPROPE_LONGBENCH")
    if not dataset:
        pytest.skip("set NANOCHAT_HPROPE_LONGBENCH to a ModelScope LongBench JSONL file")
    import tiktoken

    encoder = tiktoken.get_encoding("cl100k_base")
    with Path(dataset).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    rows.sort(key=lambda row: len(row["context"]), reverse=True)
    encoded = [encoder.encode_ordinary(row["context"]) for row in rows[:4]]
    longest = max(map(len, encoded))
    assert longest >= 8192, "Use a LongBench shard with a context of at least 8192 tokens"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chunk_size = 2048
    for base, factor in ((1_000_000, 0.5), (10_000_000, 0.25)):
        position = RoPEConfig(mode="hprope", base=base, partial_rotary_factor=factor,
                              initial_max_position=128, max_position_embeddings=longest)
        model = _model(position, device)
        original_cos, original_sin = model.cos.clone(), model.sin.clone()
        full_cos, full_sin = model._precompute_rotary_embeddings(longest, 64)
        attention = model.transformer.h[0].attn
        with torch.inference_mode():
            for ids in encoded:
                for start in range(0, len(ids), chunk_size):
                    stop = min(start + chunk_size, len(ids))
                    model.grow_rotary_cache(stop)
                    token_ids = torch.tensor(ids[start:stop], device=device) % model.config.vocab_size
                    x = model.transformer.wte(token_ids)[None]
                    grown = attention.project(x, (model.cos[:, start:stop], model.sin[:, start:stop]))
                    full = attention.project(x, (full_cos[:, start:stop], full_sin[:, start:stop]))
                    for actual, expected in zip(grown, full, strict=True):
                        assert torch.isfinite(actual).all()
                        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)
        assert model.cos.size(1) == longest
        assert torch.equal(model.cos[:, :128], original_cos)
        assert torch.equal(model.sin[:, :128], original_sin)
    print(f"ModelScope LongBench contexts: {[len(ids) for ids in encoded]} cl100k_base tokens on {device}")
