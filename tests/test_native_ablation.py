"""One-factor BASE ablations and isolation of research-only gates."""
from dataclasses import replace
import subprocess
import sys

import pytest
import torch

from nanochat.experiments.native_ablation import freeze_component
from nanochat.generation.cache import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config


def config():
    return GPTConfig(n_layer=2, n_embd=64, n_head=4, n_kv_head=2, vocab_size=128,
                     sequence_len=16, compute_dtype="float32", ffn_activation="swiglu",
                     smear=True, backout=True, residual_lambda=True)


def test_backout_comparison_requires_an_active_layer():
    with pytest.raises(ValueError, match="no Backout layer"):
        freeze_component(GPT(replace(config(), n_layer=1)), "backout", resuming=False)


def test_default_profiles_do_not_load_experiments():
    subprocess.run([sys.executable, "-c", """
import sys, torch
from nanochat.gpt import GPT, GPTConfig
from nanochat.update_diagnostics import capture_update_probe, summarize_update_probe
for profile in ("native", "plain"):
    model = GPT(GPTConfig(n_layer=2, n_embd=64, n_head=4, n_kv_head=2, vocab_size=128,
                          text_profile=profile, sequence_len=16, compute_dtype="float32"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    model(torch.ones(1, 4, dtype=torch.long))
    assert model.residual_path is None
    assert model.num_matmul_params() > 0
assert not any(m.startswith("nanochat.experiments") for m in sys.modules)
"""], check=True, timeout=90)


@pytest.mark.parametrize("component,key,neutral", [
    ("smear", "smear_lambda", 0.), ("resid", "resid_lambdas", 1.),
    ("x0", "x0_lambdas", 0.), ("backout", "backout_lambda", 0.),
])
def test_only_one_component_is_frozen(component, key, neutral):
    model = GPT(config())
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    initial = {k:p.detach().clone() for k,p in model.named_parameters()}
    freeze_component(model, component, resuming=False)
    omitted = {key, "smear_gate.weight"} if component == "smear" else {key}
    opt = model.setup_optimizer()
    params = {id(p) for group in opt.param_groups for p in group["params"]}
    for k, p in model.named_parameters():
        assert p.requires_grad == (id(p) in params) == (k not in omitted)
        expected = torch.full_like(p, neutral) if k == key else initial[k]
        assert torch.equal(expected, p)
    x = torch.randint(0, 128, (2, 16))
    model(x, x.roll(-1, 1)).backward()
    opt.step()
    assert not torch.equal(model.lm_head.weight, initial["lm_head.weight"])
    freeze_component(model, component, resuming=True)
    with torch.no_grad():
        getattr(model, key).add_(1.)
    with pytest.raises(ValueError, match="non-neutral"):
        freeze_component(model, component, resuming=True)
    with pytest.raises(ValueError, match="native profile"):
        freeze_component(GPT(replace(config(), text_profile="plain", smear=False, backout=False,
                                     residual_lambda=False)), component, resuming=False)


@pytest.mark.parametrize("flag,trainable", [
    (None, set()),
    ("smear", {"smear_gate.weight", "smear_lambda"}),
    ("backout", {"backout_lambda"}),
    ("residual-lambda", {"resid_lambdas", "x0_lambdas"}),
])
def test_base_mixing_switches_control_graph_optimizer_and_cache(flag, trainable):
    from scripts.model_scale import preview_model
    from scripts.training_cli import base_parser

    options = ["--depth=2", "--aspect-ratio=32", "--head-dim=32", "--attention=mha", "--max-seq-len=8"]
    if flag is not None:
        options.append("--" + flag)
    preview = preview_model(base_parser().parse_args(options), 128, "float32")
    cfg = parse_model_config(bind_model_config(preview.config), require_digest=True)
    assert cfg == preview.config

    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    optimizer = model.setup_optimizer()
    optimized = {p for group in optimizer.param_groups for p in group["params"]}
    tokens = torch.tensor([[1, 2, 3, 4]])
    model(tokens, tokens).backward()
    for name in ("smear_gate.weight", "smear_lambda", "backout_lambda", "resid_lambdas", "x0_lambdas"):
        param = model.get_parameter(name)
        assert param.requires_grad == (param in optimized) == (param.grad is not None) == (name in trainable)

    model.eval()
    cache = KVCache(batch_size=1, num_heads=cfg.n_kv_head, seq_len=8, head_dim=cfg.attention_head_dim,
                    num_layers=cfg.n_layer, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        expected = model(tokens)
        for name, param in model.named_parameters():
            if not param.requires_grad:
                param.fill_(float("nan"))
        torch.testing.assert_close(model(tokens), expected, rtol=0, atol=0)
        model(tokens[:, :2], kv_cache=cache)
        actual = model(tokens[:, 2:], kv_cache=cache)
    assert (cache.prev_embedding is not None) == cfg.smear
    torch.testing.assert_close(actual, expected[:, 2:])


def test_legacy_native_binding_restores_enabled_mixing():
    binding = bind_model_config(config())
    assert {"smear", "backout", "residual_lambda"}.isdisjoint(binding["model_config"])
    assert parse_model_config(binding, require_digest=True) == config()
