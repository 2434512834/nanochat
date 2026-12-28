"""FFN registration, projection layout and numerical compatibility."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from nanochat.ffn import FFN_REGISTRY
from nanochat.gpt import GPT, GPTConfig, MLP
from nanochat.model_config import FFN_ACTIVATIONS, bind_model_config, parse_model_config
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser


@pytest.mark.parametrize("activation", FFN_ACTIVATIONS)
def test_registered_ffn_from_cli_to_checkpoint(activation):
    args = base_parser().parse_args([
        "--depth=2", "--aspect-ratio=32", "--head-dim=16", "--attention=gqa-2",
        f"--ffn-activation={activation}", "--ffn-hidden-dim=128",
    ])
    model = preview_model(args, 64, "float32")
    assert model.config.ffn_activation == activation
    assert parse_model_config(bind_model_config(model.config), require_digest=True) == model.config
    mlp = model.transformer.h[0].mlp
    assert mlp.activation == activation
    assert (mlp.c_gate is not None) == FFN_REGISTRY[activation].gated
    assert mlp.c_fc.weight.shape == (128, 64)


def test_invalid_ffn_rejected_by_all_entrypoints():
    with pytest.raises(SystemExit):
        base_parser().parse_args(["--ffn-activation=unregistered"])
    for name in ("unregistered", None, ["relu2"]):
        config = GPTConfig(ffn_activation=name, ffn_hidden_dim=64)
        with pytest.raises(ValueError, match="Unsupported FFN activation"):
            bind_model_config(config)
        with pytest.raises(ValueError, match="Unsupported FFN activation"):
            MLP(config)


@pytest.mark.parametrize("activation", ["relu2", "swiglu", "situ", "gelu", "geglu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ffn_layout_math_and_all_gradients(activation, dtype):
    torch.manual_seed(42)
    layer = MLP(GPTConfig(n_embd=32, ffn_hidden_dim=64, ffn_activation=activation))
    keys = ["c_fc.weight", "c_proj.weight"]
    if activation not in ("relu2", "gelu"):
        keys.insert(1, "c_gate.weight")
    assert list(layer.state_dict()) == keys
    x = torch.randn(2, 3, 64, dtype=dtype)[..., ::2].requires_grad_()

    value = F.linear(x, layer.c_fc.weight.to(dtype))
    if activation == "relu2":
        hidden = F.relu(value).square()
    elif activation == "gelu":
        hidden = F.gelu(value)
    else:
        gate = F.linear(x, layer.c_gate.weight.to(dtype))
        if activation == "swiglu":
            hidden = F.silu(gate) * value
        elif activation == "situ":
            hidden = (4 * (gate / 4).tanh() * gate.sigmoid()) * (25 * (value / 25).tanh())
        else:
            hidden = F.gelu(gate) * value
    expected = F.linear(hidden, layer.c_proj.weight.to(dtype))
    actual = layer(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    inputs = (x, *layer.parameters())
    upstream = torch.randn_like(expected)
    gradients = torch.autograd.grad(actual, inputs, upstream)
    reference = torch.autograd.grad(expected, inputs, upstream)
    for grad, ref in zip(gradients, reference, strict=True):
        assert torch.isfinite(grad).all() and grad.count_nonzero()
        torch.testing.assert_close(grad, ref, atol=0, rtol=0)


def test_geglu_preserves_swiglu_initialization_and_moe_budget():
    config = GPTConfig(n_layer=2, n_embd=32, n_head=4, n_kv_head=2, vocab_size=64,
                       sequence_len=8, compute_dtype="float32", ffn_activation="swiglu",
                       experts=4, expert_top_k=2, first_dense_layers=1, shared_expert=True)

    def initialized(cfg):
        torch.manual_seed(17)
        model = GPT(cfg)
        model.init_weights()
        return model

    original = initialized(config)
    candidate = initialized(replace(config, ffn_activation="geglu"))
    assert original.num_scaling_params() == candidate.num_scaling_params()
    assert original.estimate_flops() == candidate.estimate_flops()
    torch.testing.assert_close(original.state_dict(), candidate.state_dict(), atol=0, rtol=0)
    routed = candidate.transformer.h[1].mlp
    for expert in (*routed.experts, routed.shared):
        assert expert.activate is FFN_REGISTRY["geglu"].apply


def test_geglu_base_updates_roundtrip_and_cached_decode(tmp_path):
    import test_base_signal_resume as base
    from nanochat.checkpoint_manager import build_model, load_checkpoint_with_tokenizer
    from nanochat.engine import KVCache

    base_dir = tmp_path / "base"
    data = tmp_path / "data"
    base._make_tokenizer(base_dir / "tokenizer")
    base._write_shard(data / "train" / "sample.parquet", offset=0)
    base._write_shard(data / "val" / "sample.parquet", offset=100)
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=1", "--aspect-ratio=64",
        "--head-dim=16", "--attention=gqa-2", "--window-pattern=L", "--max-seq-len=8",
        "--ffn-activation=geglu", "--ffn-align=64", "--embedding-precision=C",
        "--device-batch-size=1", "--total-batch-size=16", "--num-iterations=2",
        "--packing-buffer-size=4", "--weight-decay=0",
        "--core-metric-every=-1", "--sample-every=-1", "--save-every=1",
        "--eval-every=2", "--eval-tokens=16", "--model-tag=geglu", f"--dataset-path={data}",
    ]
    result = base._run_training(args, base_dir=base_dir, send_signal=False)
    assert result.returncode == 0, result.stdout[-1200:] + result.stderr[-1800:]
    directory = base_dir / "base_checkpoints" / "geglu"
    device = torch.device("cpu")
    first, _, _, _ = load_checkpoint_with_tokenizer(directory, 1, device)
    model, _, _ = build_model(directory, 2, device, "eval", attention_backend="sdpa")
    assert model.config.ffn_activation == "geglu"
    gate = model.transformer.h[0].mlp.c_gate.weight
    assert torch.isfinite(gate).all()
    assert not torch.equal(gate, first["transformer.h.0.mlp.c_gate.weight"])
    with torch.no_grad():
        tokens = torch.arange(1, 9).unsqueeze(0)
        cache = KVCache(1, 2, 8, 16, 1, "cpu", torch.float32)
        chunks = [model(part, kv_cache=cache) for part in tokens.split((3, 4, 1), dim=1)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), model(tokens), atol=2e-6, rtol=1e-4)
