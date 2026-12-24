"""Position geometry, independent frequency references and context migration."""
from dataclasses import asdict, replace
import hashlib
import json
import math

import pytest
import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.common import resolve_precision_policy
from nanochat.context_policy import resolve_context_policy
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import RoPEConfig, bind_model_config, parse_model_config
from nanochat.training_routes.context_extension import apply_extension, extension_config
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser
from test_checkpoint_manager import make_tokenizer


@pytest.fixture(autouse=True)
def _strict_fp32():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _config(**options):
    return replace(GPTConfig(sequence_len=12, vocab_size=64, n_layer=2, n_head=4,
                             n_kv_head=2, n_embd=64, compute_dtype="float32"), **options)


def _model(config, device="cpu"):
    torch.manual_seed(113)
    model = GPT(config).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    # At initialization zero output projections would hide errors in attention.
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.04)
    return model.eval()


def test_pre_position_binding_and_legacy_table_capacity():
    old = dict(sequence_len=12, vocab_size=64, n_layer=2, n_head=4, n_kv_head=2,
               n_embd=64, window_pattern="L", ffn_hidden_dim=None, ffn_activation="relu2",
               long_window=None, short_window=None, embedding_precision="A",
               compute_dtype="float32", backout_mode="midpoint")
    document = dict(model_config_schema_version=1, architecture="nanochat_dense_gpt", model_config=old)
    payload = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    document["model_config_sha256"] = hashlib.sha256(payload).hexdigest()
    config = parse_model_config(document, require_digest=True)
    assert config.position is None and bind_model_config(config) == document
    model = _model(config)
    assert model.cos.shape == model.sin.shape == (1, 120, 1, 8)
    assert not {"cos", "sin"}.intersection(model.state_dict())


def test_position_cli_and_config_digest():
    args = base_parser().parse_args([
        "--depth=2", "--aspect-ratio=32", "--head-dim=16", "--attention=gqa-2",
        '--position={"base":1000000,"partial_rotary_factor":0.5}',
        "--rope-mode=yarn", "--rope-factor=2",
    ])
    expected = RoPEConfig(base=1_000_000, partial_rotary_factor=.5)
    assert args.position == asdict(expected)
    config = preview_model(args, 64, "float32").config
    assert config.position == expected
    assert (config.rope_mode, config.rope_factor) == ("yarn", 2)
    document = bind_model_config(config)
    assert parse_model_config(document, require_digest=True) == config
    document["model_config"]["position"]["base"] += 1
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        parse_model_config(document, require_digest=True)
    for invalid in ("[]", '{"base":2,"base":3}', '{"base":NaN}'):
        with pytest.raises(SystemExit):
            base_parser().parse_args([f"--position={invalid}"])


@pytest.mark.parametrize("mode", ["native", "linear", "ntk", "yarn"])
def test_partial_rotation_matches_fp64_complex_reference(mode):
    # These dimensions put both YaRN transition boundaries inside the rotated prefix.
    factor = 1 if mode == "native" else 2
    position = RoPEConfig(mode="hprope", initial_max_position=12)
    assert (position.base, position.partial_rotary_factor) == (1_000_000, .5)
    config = _config(n_embd=128, n_head=2, n_kv_head=1, sequence_len=4096,
                     position=position, rope_mode=mode, rope_factor=factor)
    model = _model(config)
    attention = model.transformer.h[0].attn
    width = 32
    pairs = torch.arange(width // 2, dtype=torch.float64)
    frequencies = 1_000_000 ** (-2 * pairs / width)
    gain = 1.2
    if mode == "linear":
        frequencies /= factor
    elif mode == "ntk":
        adjusted_base = 1_000_000 * factor ** (width / (width - 2))
        frequencies = adjusted_base ** (-2 * pairs / width)
    elif mode == "yarn":
        # Find the boundaries by counting complete rotations at the original
        # length, independently of production's logarithmic inverse formula.
        rotations = frequencies * 2048 / (2 * math.pi)
        fast = pairs[rotations >= 32].max()
        slow = pairs[rotations <= 1].min()
        mix = ((pairs - fast) / (slow - fast)).clamp(0, 1)
        frequencies *= 1 - mix + mix / factor
        gain *= 1 + .1 * math.log(factor)
    angles = torch.outer(torch.arange(12, dtype=torch.float64), frequencies)
    phase = torch.polar(torch.ones_like(angles), -angles)[None, :, None, :]
    assert model.cos.shape == model.sin.shape == phase.shape
    torch.testing.assert_close(model.cos, phase.real.float())
    torch.testing.assert_close(model.sin, -phase.imag.float())

    x = torch.randn(2, 12, 128, requires_grad=True)
    q, k, v = attention.project(x, (model.cos, model.sin))
    for actual, projection in ((q, attention.c_q), (k, attention.c_k)):
        raw = F.linear(x.double(), projection.weight.double()).view_as(actual)
        first, second = raw[..., :width].chunk(2, dim=-1)
        prefix = torch.complex(first, second) * phase
        rotated = torch.cat([prefix.real, prefix.imag, raw[..., width:]], dim=-1)
        rms = (rotated.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps).sqrt()
        expected = gain * rotated / rms
        torch.testing.assert_close(actual, expected.float(), atol=3e-6, rtol=5e-6)
    torch.testing.assert_close(v, attention.c_v(x).view_as(v), atol=0, rtol=0)
    (q.sum() + k.sum()).backward()
    assert torch.isfinite(x.grad).all() and x.grad.count_nonzero()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dynamic_growth_chunked_decode_and_training(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    position = RoPEConfig(mode="hprope", initial_max_position=2, max_position_embeddings=12)
    config = _config(position=position, rope_mode="yarn", rope_factor=2)
    model = _model(config, device)
    prefix = model.cos.clone(), model.sin.clone()
    policy = resolve_context_policy(config)
    policy.check_sequence_len(12, model=model)
    assert model.cos.size(1) == 2
    with pytest.raises(ValueError, match="context limit"):
        policy.check_sequence_len(13, model=model)
    tokens = torch.arange(1, 25, device=device).view(2, 12)
    cache = KVCache(2, 2, 12, 16, 2, device, torch.float32)
    with torch.inference_mode():
        parts = tokens.split((1, 4, 6, 1), dim=1)
        decoded = torch.cat([model(part, kv_cache=cache) for part in parts], dim=1)
        torch.testing.assert_close(decoded, model(tokens), atol=2e-5, rtol=1e-4)
        docs = torch.arange(12, device=device).div(6, rounding_mode="floor").expand_as(tokens)
        packed = model(tokens, document_ids=docs, reset_document_positions=True)
        separate = torch.cat([model(part) for part in tokens.split(6, dim=1)], dim=1)
        torch.testing.assert_close(packed, separate, atol=2e-5, rtol=1e-4)
        with pytest.raises(ValueError, match="configured limit 12"):
            model(torch.ones((1, 13), dtype=torch.long, device=device))
    for table, old in zip((model.cos, model.sin), prefix, strict=True):
        assert table.size(1) == 12 and not table.is_inference()
        assert torch.equal(table[:, :2], old)
    model.train()
    loss = model(tokens[:, :-1], targets=tokens[:, 1:])
    assert torch.isfinite(loss)
    loss.backward()
    grad = model.transformer.h[0].attn.c_q.weight.grad
    assert torch.isfinite(grad).all() and grad.count_nonzero()


@pytest.mark.parametrize("position", [
    None,
    RoPEConfig(mode="hprope", dynamic_cache=False, max_position_embeddings=8),
    RoPEConfig(dynamic_cache=False, initial_max_position=8),
    RoPEConfig(initial_max_position=2, max_position_embeddings=8),
])
def test_cpt_yarn_updates_existing_layers_and_reloads(tmp_path, position):
    tokenizer = make_tokenizer()
    source = _config(sequence_len=8, long_window=8, position=position,
                     n_kv_head=4, vocab_size=tokenizer.get_vocab_size())
    model = _model(source)
    original = bind_model_config(source)
    intermediate = extension_config(source, 16, "yarn")
    extended = extension_config(intermediate, 32, "auto")
    assert extended.rope_mode == "yarn" and extended.rope_factor == 4
    assert extended.long_window == 32 and bind_model_config(source) == original
    with pytest.raises(ValueError, match="scaling family"):
        extension_config(intermediate, 32, "ntk")
    apply_extension(model, intermediate)
    apply_extension(model, extended)
    assert model.context_policy.runtime_max_len == 32
    if position is not None:
        assert model.rotary_capacity == 32
        assert model.cos.size(1) == (2 if position.dynamic_cache else 32)
    tokens = torch.arange(1, 33).unsqueeze(0)
    with torch.no_grad():
        expected = model(tokens)
    save_checkpoint(tmp_path, 0, model.state_dict(), None, bind_model_config(extended), tokenizer=tokenizer)
    restored, _, _ = build_model(tmp_path, 0, torch.device("cpu"), "eval", attention_backend="sdpa",
                                 precision_policy=resolve_precision_policy("cpu", "float32"))
    assert restored.config == extended
    if position is not None and position.dynamic_cache:
        assert restored.cos.size(1) == 2
    with torch.no_grad():
        torch.testing.assert_close(restored(tokens), expected, atol=0, rtol=0)


@pytest.mark.parametrize("options", [
    {"position": {"unknown": 1}},
    {"position": {"mode": "yarn"}},
    {"position": {"mode": "hprope", "base": 100_000}},
    {"position": {"mode": "hprope", "partial_rotary_factor": 1}},
    {"position": {"partial_rotary_factor": 3 / 16}},
    {"position": {"initial_max_position": True}},
    {"position": {"max_position_embeddings": 11}},
    {"position": {"initial_max_position": 3, "dynamic_cache": False}},
    {"position": {"base": True}},
    {"position": {"partial_rotary_factor": .125}, "rope_mode": "yarn", "rope_factor": 2},
    {"rope_mode": "yarn", "rope_factor": 1},
    {"rope_mode": "yarn", "rope_factor": float("inf")},
    {"rope_mode": "yarn", "rope_factor": 13},
    {"rope_mode": "yarn", "rope_factor": 2, "mtp_attention": True},
    {"position": {"mode": "hprope"}, "n_kv_head": 4, "use_mla": True},
])
def test_invalid_position_combinations_rejected(options):
    with pytest.raises(ValueError):
        bind_model_config(_config(**options))
