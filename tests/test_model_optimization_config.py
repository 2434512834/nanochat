"""Shape, precision, and serialization contracts for the five local optimizations."""

from dataclasses import asdict

import pytest
import torch

import nanochat.gpt as gpt_module
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT, GPTConfig
from nanochat.fp8 import Float8Linear, convert_to_float8_training
from test_checkpoint_manager import make_tokenizer


@pytest.mark.parametrize("activation", ["relu2", "swiglu"])
def test_meta_single_init_overwrites_every_storage(activation):
    with torch.device("meta"):
        model = GPT(GPTConfig(sequence_len=32, vocab_size=128, n_layer=2, n_embd=48,
                              n_head=8, n_kv_head=2, ffn_hidden_dim=192,
                              ffn_activation=activation, compute_dtype="float32"))
    assert all(p.is_meta for p in model.parameters())
    model.to_empty(device="cpu")
    with torch.no_grad():
        for tensor in (*model.parameters(), *model.buffers()):
            if tensor.is_floating_point():
                tensor.fill_(float("nan"))
    model.init_weights()
    for name, value in (*model.named_parameters(), *model.named_buffers()):
        assert torch.isfinite(value).all(), name


def test_legacy_b_roundtrip_preserves_fp32_moments():
    from nanochat.model_config import parse_model_config, bind_model_config
    cfg = GPTConfig(sequence_len=8, vocab_size=64, n_layer=2, n_head=1, n_kv_head=1,
                    n_embd=32, embedding_precision="B", compute_dtype="bfloat16")
    old = parse_model_config({"model_config": asdict(cfg)})
    document = bind_model_config(old)
    restored = parse_model_config(document, require_digest=True)
    assert bind_model_config(restored) == document
    model = GPT(restored)
    model.init_weights()
    weight = model.transformer.wte.weight
    assert weight.dtype == torch.bfloat16
    opt = model.setup_optimizer()
    assert opt.param_groups[1]["state_dtype"] == "float32"
    opt.state[weight].update(step=1, exp_avg=torch.ones_like(weight, dtype=torch.float32),
                             exp_avg_sq=torch.ones_like(weight, dtype=torch.float32))
    resumed = model.setup_optimizer()
    resumed.load_state_dict(opt.state_dict())
    assert resumed.state[weight]["exp_avg"].dtype == torch.float32


def test_embedding_precision_defaults_to_a_and_rejects_b():
    assert GPTConfig().embedding_precision == "A"
    with pytest.raises(ValueError, match="embedding_precision"):
        GPT(GPTConfig(embedding_precision="B"))


@pytest.mark.parametrize("precision,expected_dtype,expected_state", [
    ("A", torch.bfloat16, "param"),
    ("C", torch.float32, "param"),
])
def test_embedding_precision_controls_wte_and_moments(monkeypatch, precision, expected_dtype, expected_state):
    monkeypatch.setattr(gpt_module, "COMPUTE_DTYPE", torch.bfloat16)
    model = GPT(GPTConfig(
        sequence_len=8, vocab_size=64, n_layer=2, n_head=1, n_kv_head=1,
        n_embd=32, window_pattern="SL", embedding_precision=precision,
    ))
    model.init_weights()
    assert model.transformer.wte.weight.dtype == expected_dtype
    assert [m for m in model.modules() if isinstance(m, torch.nn.Embedding)] == [model.transformer.wte]
    optimizer = model.setup_optimizer()
    assert optimizer.param_groups[1]["state_dtype"] == expected_state


def test_flops_estimate_is_stable_after_fp8_linear_conversion():
    model = GPT(GPTConfig(
        sequence_len=8, vocab_size=64, n_layer=2, n_head=1,
        n_kv_head=1, n_embd=32, window_pattern="L", compute_dtype="float32",
    ))
    baseline_params = model.num_matmul_params()
    baseline_flops = model.estimate_flops()
    assert baseline_params > 0

    convert_to_float8_training(model)

    assert any(isinstance(layer, Float8Linear) for layer in model.modules())
    assert model.num_matmul_params() == baseline_params
    assert model.estimate_flops() == baseline_flops


@pytest.mark.parametrize("mode,layer", [("legacy", 1), ("midpoint", 0)])
def test_two_layer_backout_uses_the_configured_block_output(mode, layer):
    torch.manual_seed(811)
    model = GPT(GPTConfig(sequence_len=8, vocab_size=64, n_layer=2, n_head=1,
                          n_kv_head=1, n_embd=32, window_pattern="L",
                          compute_dtype="float32", backout_mode=mode))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    outputs = []
    hooks = [block.register_forward_hook(lambda _, args, output: outputs.append(output))
             for block in model.transformer.h]
    try:
        with torch.no_grad():
            model.transformer.h[-1].attn.c_proj.weight.normal_(std=0.05)
            logits = model(torch.tensor([[1, 2, 3, 4]]))
            expected = model._project_logits(gpt_module.norm(outputs[-1] - model.backout_lambda * outputs[layer]))
            other = model._project_logits(gpt_module.norm(outputs[-1] - model.backout_lambda * outputs[1 - layer]))
    finally:
        for hook in hooks:
            hook.remove()
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)
    assert not torch.allclose(logits, other)


def test_single_layer_disables_backout_and_zero_adamw_decay_is_explicit():
    model = GPT(GPTConfig(sequence_len=8, vocab_size=64, n_layer=1, n_head=1,
                          n_kv_head=1, n_embd=32, window_pattern="L"))
    assert model.backout_layer is None
    assert not model.backout_lambda.requires_grad
    defaults = model.setup_optimizer()
    assert defaults.param_groups[0]["weight_decay"] > 0
    optimizer = model.setup_optimizer(weight_decay=0.1, adamw_weight_decay=0.0)
    for group in optimizer.param_groups:
        assert all(parameter is not model.backout_lambda for parameter in group["params"])
        assert group["weight_decay"] == (0.0 if group["kind"] == "adamw" else 0.1)


@pytest.mark.parametrize("activation", ["legacy-relu2", "swiglu"])
def test_ffn_window_and_precision_roundtrip_across_stages(tmp_path, monkeypatch, activation):
    monkeypatch.setattr(gpt_module, "COMPUTE_DTYPE", torch.float32)
    tokenizer = make_tokenizer()
    config = GPTConfig(
        sequence_len=8, vocab_size=tokenizer.get_vocab_size(), n_layer=2,
        n_head=1, n_kv_head=1, n_embd=32, window_pattern="SL",
        ffn_hidden_dim=96, long_window=16, short_window=4,
        embedding_precision="C", ffn_activation="swiglu" if activation == "swiglu" else "relu2",
    )
    torch.manual_seed(1234)
    model = GPT(config)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    model.eval()
    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        reference = model(tokens)
    for stage in ("base", "sft", "rl"):
        directory = tmp_path / stage
        model_config = asdict(model.config)
        if activation == "legacy-relu2":
            del model_config["ffn_activation"]
        save_checkpoint(directory, 1, model.state_dict(), None, {
            "model_config": model_config,
            "context_policy": {"train_context_len": 8, "validated_context_len": None},
        }, tokenizer=tokenizer)
        model, _, metadata = build_model(directory, 1, torch.device("cpu"), "eval", attention_backend="sdpa")
        assert asdict(model.config) == asdict(config)
        assert model.transformer.h[0].mlp.c_fc.weight.shape == (96, 32)
        assert (model.transformer.h[0].mlp.c_gate is not None) == (activation == "swiglu")
        assert model.window_sizes == [(4, 0), (16, 0)]
        assert model.context_policy.runtime_max_len == 8
        assert metadata["context_policy"]["validated_context_len"] is None
        with torch.no_grad():
            torch.testing.assert_close(model(tokens), reference, atol=0, rtol=0)
