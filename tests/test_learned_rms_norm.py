from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from nanochat.attention.dense import LearnedRMSNorm, apply_rotary_emb
from nanochat.generation.cache import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config


def _config(**options):
    args = dict(sequence_len=8, vocab_size=128, n_layer=2, n_head=2, n_kv_head=1, n_embd=64,
                ffn_hidden_dim=128, compute_dtype="float32", embedding_precision="C", window_pattern="L")
    return GPTConfig(**(args | options))


def test_learned_rms_norm_config_is_opt_in_and_used_by_base_preview():
    from scripts.model_scale import preview_model
    from scripts.training_cli import base_parser

    dimensions = ["--depth=2", "--aspect-ratio=32", "--head-dim=32", "--attention=mha", "--max-seq-len=8"]
    parser = base_parser()
    old = preview_model(parser.parse_args(dimensions), 128, "float32")
    new = preview_model(parser.parse_args([*dimensions, "--learned-rms-norm", "--rms-norm-eps=2e-5"]),
                        128, "float32")
    legacy = bind_model_config(old.config)
    assert {"learned_rms_norm", "learned_qk_norm", "rms_norm_eps"}.isdisjoint(legacy["model_config"])
    assert not parse_model_config(legacy).learned_rms_norm
    assert old.final_norm is None
    assert all(block.attn.q_norm is None for block in old.transformer.h)
    binding = bind_model_config(new.config)
    assert bind_model_config(parse_model_config(binding)) == binding
    assert new.final_norm.eps == 2e-5
    assert new.num_scaling_params()["total"] - old.num_scaling_params()["total"] == 5 * 64 + 4 * 32


@pytest.mark.parametrize("flags, block_norms, qk_norms", [
    (["--learned-qk-norm"], False, True),
    (["--learned-rms-norm", "--no-learned-qk-norm"], True, False),
])
def test_learned_qk_norm_cli_override_round_trips(flags, block_norms, qk_norms):
    from scripts.model_scale import preview_model
    from scripts.training_cli import base_parser

    dimensions = ["--depth=2", "--aspect-ratio=32", "--head-dim=32", "--attention=mha", "--max-seq-len=8"]
    args = base_parser().parse_args([*dimensions, *flags, "--rms-norm-eps=2e-5"])
    model = preview_model(args, 128, "float32")
    binding = bind_model_config(model.config)
    assert binding["model_config"]["learned_qk_norm"] is qk_norms
    loaded = GPT(parse_model_config(binding))
    assert (loaded.final_norm is not None) is block_norms
    assert all((block.attn.q_norm is not None) is qk_norms for block in loaded.transformer.h)
    loaded.load_state_dict(model.state_dict(), assign=True)


@pytest.mark.parametrize("eps", [0.0, -1e-6, float("nan"), float("inf"), 1e-300])
def test_learned_rms_norm_rejects_invalid_epsilon(eps):
    with pytest.raises(ValueError, match="rms_norm_eps"):
        GPT(_config(learned_rms_norm=True, rms_norm_eps=eps))


def test_learned_qk_scales_are_applied_before_rotary():
    config = _config(learned_rms_norm=True, rms_norm_eps=3e-4)
    model = GPT(config)
    model.init_weights()
    attn = model.transformer.h[0].attn
    x = torch.randn(1, 4, config.n_embd) * .03
    with torch.no_grad():
        attn.q_norm.weight.copy_(torch.linspace(.5, 1.5, attn.head_dim))
        attn.k_norm.weight.copy_(torch.linspace(1.5, .5, attn.head_dim))
    cos, sin = model.cos[:, :4], model.sin[:, :4]

    def expected(projection, scale, heads):
        projected = F.linear(x, projection.weight).unflatten(-1, (heads, attn.head_dim))
        normalized = projected * (projected.square().mean(dim=-1, keepdim=True) + config.rms_norm_eps).rsqrt()
        return apply_rotary_emb(normalized * scale, cos, sin) * 1.2

    q, k, _ = attn.project(x, (cos, sin))
    torch.testing.assert_close(q, expected(attn.c_q, attn.q_norm.weight, attn.n_head))
    torch.testing.assert_close(k, expected(attn.c_k, attn.k_norm.weight, attn.n_kv_head))


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("block_norms", [False, True])
def test_learned_norms_initialize_update_and_decode(device_type, block_norms):
    if device_type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("CUDA BF16 unavailable")
    device = torch.device(device_type)
    dtype_name = "bfloat16" if device_type == "cuda" else "float32"
    config = _config(learned_rms_norm=block_norms, learned_qk_norm=None if block_norms else True,
                     rms_norm_eps=2e-5, compute_dtype=dtype_name)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa-math")
    assert model.cos.dtype == model.compute_dtype
    norms = [module for module in model.modules() if isinstance(module, LearnedRMSNorm)]
    assert len(norms) == (9 if block_norms else 4)
    for module in norms:
        torch.testing.assert_close(module.weight, torch.ones_like(module.weight), rtol=0, atol=0)

    optimizer = model.setup_optimizer(matrix_optimizer="adamw")
    weights = set(module.weight for module in norms)
    group, = [group for group in optimizer.param_groups if weights.intersection(group["params"])]
    assert group["kind"] == "adamw" and group["weight_decay"] == 0 and set(group["params"]) == weights
    ids = torch.arange(8, device=device)[None, :]
    targets = ids.roll(-1, dims=-1)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        model(ids, targets).backward()
        assert all(weight.grad is not None and weight.grad.isfinite().all() for weight in weights)
        optimizer.step()
    assert all((weight != 1).any() for weight in weights)

    model.eval()
    cache = KVCache(1, config.n_kv_head, config.sequence_len, config.attention_head_dim, config.n_layer,
                    device, model.compute_dtype)
    with torch.inference_mode():
        model(ids[:, :-1], kv_cache=cache, logits_mode="none")
        cached = model(ids[:, -1:], kv_cache=cache)
        full = model(ids)[:, -1:]
    torch.testing.assert_close(cached, full, rtol=.025, atol=.002)


def test_specialized_qk_projection_does_not_get_unused_scale_parameters():
    config = replace(_config(learned_rms_norm=True), n_kv_head=2, dsa_top_k=4)
    model = GPT(config)
    model.init_weights()
    assert all(block.attn.q_norm is None for block in model.transformer.h)
    assert sum(isinstance(module, LearnedRMSNorm) for module in model.modules()) == 5
