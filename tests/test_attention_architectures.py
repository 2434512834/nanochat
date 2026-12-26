from dataclasses import asdict, replace

import pytest
import torch

from nanochat import checkpoint_manager
from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.hybrids import GatedMLA, KimiDeltaAttention
from nanochat.attention_common import CausalSelfAttention
from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine, KVCache
from nanochat.experiments.attention_gate import GatedSelfAttention
from nanochat.gpt import GPT
from nanochat.mla import MultiHeadLatentAttention
from nanochat.model_config import bind_model_config, parse_model_config
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser
from tokenizer_test_helpers import make_tokenizer


def _preview(name, vocab_size=32):
    args = base_parser().parse_args([
        "--attention", name, "--depth", "4", "--aspect-ratio", "8", "--head-dim", "8",
        "--max-seq-len", "16", "--short-window", "3",
    ])
    return preview_model(args, vocab_size, "float32")


def _initialized_model(config):
    torch.manual_seed(57)
    model = GPT(config).eval()
    model.init_weights()
    model.configure_attention_backend(torch.device("cpu"), "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.08)
    return model


@pytest.mark.parametrize(("name", "heads", "classes", "windows", "kv_layers", "latent"), [
    ("mqa", 1, (CausalSelfAttention,) * 4, (16,) * 4, (0, 1, 2, 3), False),
    ("swa-gqa", 2, (CausalSelfAttention,) * 4, (3,) * 4, (0, 1, 2, 3), False),
    ("gdn+swa", 4, (GatedDeltaNet,) * 3 + (CausalSelfAttention,), (3,), (3,), False),
    ("gdn+gated-full", 4, (GatedDeltaNet,) * 3 + (GatedSelfAttention,), (16,), (3,), False),
    ("kda+mla", 4, (KimiDeltaAttention,) * 3 + (MultiHeadLatentAttention,), (16,), (3,), True),
    ("kda+gated-mla", 4, (KimiDeltaAttention,) * 3 + (GatedMLA,), (16,), (3,), False),
])
def test_attention_preview_and_cached_decode(name, heads, classes, windows, kv_layers, latent):
    preview = _preview(name)
    bound_config = bind_model_config(preview.config)
    config = parse_model_config(bound_config, require_digest=True)
    assert config == preview.config
    assert config.n_head == 4 and config.n_kv_head == heads
    assert tuple(type(block.attn) for block in preview.transformer.h) == classes
    assert tuple(preview.window_sizes[index][0] for index in kv_layers) == windows

    model = _initialized_model(config)
    layout = model.kv_cache_options()
    assert layout["kv_layers"] == kv_layers and layout["latent"] is latent
    cache = KVCache(1, heads, config.sequence_len, config.attention_head_dim, config.n_layer,
                    model.get_device(), model.compute_dtype, **layout)
    assert cache.k_cache.size(-2) == (1 if latent else heads)
    with torch.inference_mode():
        cache.k_cache.fill_(float("nan"))
        cache.v_cache.fill_(float("inf"))
        tokens = torch.arange(config.sequence_len).unsqueeze(0)
        full = model(tokens)
        chunks = [model(chunk, kv_cache=cache) for chunk in tokens.split((2, 5, 8, 1), dim=1)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, rtol=1e-4, atol=1e-6)
        assert cache.get_pos() == config.sequence_len
        assert set(cache.hybrid) == set(range(config.n_layer)) - set(kv_layers)
        assert not cache.pending_hybrid
        with pytest.raises(ValueError, match="KV cache capacity exceeded"):
            model(tokens[:, :1], kv_cache=cache)
        assert cache.get_pos() == config.sequence_len


def test_swa_variant_rejects_conflicting_window_pattern_and_backend():
    config = _preview("swa-gqa").config
    with pytest.raises(ValueError, match="window_pattern='L'"):
        GPT(replace(config, window_pattern="SL"))
    model = _initialized_model(config)
    with pytest.raises(ValueError, match="requires --attention-backend auto or sdpa"):
        model.configure_attention_backend(model.get_device(), "fa2")
    assert model.attention_backend == "sdpa"


@torch.inference_mode()
def test_swa_final_layer_only_sees_keys_inside_its_window():
    model = _initialized_model(_preview("swa-gqa").config)
    attention = model.transformer.h[-1].attn
    inputs = torch.randn(1, 9, model.config.n_embd)
    rope = model.cos[:, :9], model.sin[:, :9]

    def final_output(states):
        return attention(states, rope, model.window_sizes[-1], None)[:, -1]

    reference = final_output(inputs)
    outside_window = inputs.clone()
    outside_window[:, :5].add_(1.0)
    torch.testing.assert_close(final_output(outside_window), reference, rtol=0, atol=0)
    oldest_visible_key = inputs.clone()
    oldest_visible_key[:, 5].add_(1.0)
    assert not torch.allclose(final_output(oldest_visible_key), reference)


@pytest.mark.parametrize("name", ["swa-gqa", "gdn+swa"])
def test_local_attention_engine_accepts_context_longer_than_window(name):
    tokenizer = make_tokenizer()
    model = _initialized_model(_preview(name, tokenizer.get_vocab_size()).config)
    engine = Engine(model, tokenizer)
    prompt = list(range(10, 23))
    expected = list(model.generate(prompt, max_tokens=3, temperature=0))
    steps = engine.generate_steps(prompt, max_tokens=3, temperature=0, prefill_chunk_size=4,
                                  enable_tools=False, stop_on_terminal=False)
    assert [step.token_ids[0] for step in steps] == expected
    with pytest.raises(ValueError, match="above context limit 16"):
        list(engine.generate_steps(prompt, max_tokens=4, temperature=0, enable_tools=False))


def test_kda_mla_checkpoint_engine_and_continuous_batch(tmp_path):
    tokenizer = make_tokenizer()
    config = _preview("kda+mla", tokenizer.get_vocab_size()).config
    model = _initialized_model(config)
    checkpoint_manager.save_checkpoint(tmp_path, 1, model.state_dict(), None,
                                       {"model_config": asdict(config)}, tokenizer=tokenizer)
    restored, tokenizer, metadata = checkpoint_manager.build_model(
        tmp_path, 1, torch.device("cpu"), "eval", attention_backend="sdpa",
    )
    assert metadata["model_config_verified"] and restored.config == config
    engine = Engine(restored, tokenizer)
    prompt = list(range(10, 23))
    expected = list(model.generate(prompt, max_tokens=3, temperature=0))
    steps = engine.generate_steps(prompt, num_samples=2, max_tokens=3, temperature=0,
                                  prefill_chunk_size=4, enable_tools=False, stop_on_terminal=False)
    assert [step.token_ids for step in steps] == [[token, token] for token in expected]

    queue = ContinuousBatch(engine, 2, prefill_chunk_size=4)
    requests = [queue.submit(tokens, 3, temperature=0) for tokens in (prompt, prompt[:-2])]
    assert queue.tick() == []
    for request in queue.active.values():
        assert request.cache.latent and set(request.cache.hybrid) == {0, 1, 2}
    actual = {request: [] for request in requests}
    for _ in range(6):
        for event in queue.tick():
            actual[event.request_id].append((event.token_id, event.finish_reason))
    assert not queue.active and not queue.pending
    for request, tokens in zip(requests, (prompt, prompt[:-2]), strict=True):
        expected = engine.generate_steps(tokens, max_tokens=3, temperature=0, enable_tools=False)
        assert actual[request] == [(step.token_ids[0], step.finish_reason[0]) for step in expected]
