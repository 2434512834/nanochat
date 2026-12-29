import json
from dataclasses import asdict

import pytest
import torch

from nanochat import checkpoint_manager
from nanochat.common import resolve_precision_policy
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import MODEL_CONFIG_BINDING_FIELDS, bind_model_config, parse_model_config
from scripts.export_model_config import main as export_model_config
from scripts.fp8_numerics import load_model_config as load_fp8_config
from test_checkpoint_manager import make_tokenizer


def _config(tokenizer, **overrides):
    settings = {"sequence_len": 16, "vocab_size": tokenizer.get_vocab_size(),
                "n_layer": 2, "n_head": 2, "n_kv_head": 1, "n_embd": 32,
                "window_pattern": "L", "compute_dtype": "float32"}
    return GPTConfig(**(settings | overrides))


def _save(directory, *, optimizer=None):
    tokenizer = make_tokenizer()
    config = _config(tokenizer)
    model = GPT(config)
    model.init_weights()
    checkpoint_manager.save_checkpoint(
        directory, 1, model.state_dict(), optimizer,
        {"model_config": asdict(config)}, tokenizer=tokenizer,
    )
    return config, tokenizer


def test_legacy_config_rejection_is_nonmutating():
    metadata = {"model_config": {
        "sequence_len": 16, "vocab_size": 13000, "n_layer": 2, "n_head": 2, "n_embd": 32,
    }}
    before = json.dumps(metadata)
    with pytest.raises(ValueError, match="requires explicit attention layout and schedule"):
        checkpoint_manager.model_config_from_checkpoint(metadata)
    assert json.dumps(metadata) == before


def test_legacy_float16_checkpoint_config_is_read_only():
    config = _config(make_tokenizer(), compute_dtype="float16")
    with pytest.raises(ValueError, match="Unknown compute dtype"):
        bind_model_config(config)
    binding = bind_model_config(config, allow_legacy_float16=True)
    with pytest.raises(ValueError, match="Unknown compute dtype"):
        parse_model_config(binding, require_digest=True)
    loaded = checkpoint_manager.model_config_from_checkpoint(binding)
    assert loaded.compute_dtype == "float16"
    assert bind_model_config(loaded, allow_legacy_float16=True) == binding


def test_text_config_accepts_legacy_inactive_visual_defaults():
    config = _config(make_tokenizer())
    binding = bind_model_config(config)
    legacy = binding | {
        "model_config": binding["model_config"] | {"vision_image_size": 0, "vision_patch_size": 16},
    }
    assert parse_model_config(legacy, require_digest=True) == config
    legacy["model_config"]["vision_image_size"] = 32
    with pytest.raises(ValueError, match="removed visual model"):
        parse_model_config(legacy, require_digest=True)


def test_legacy_float16_weights_load_for_evaluation(monkeypatch, tmp_path):

    tokenizer = make_tokenizer()
    source = GPT(_config(tokenizer))
    source.init_weights()
    weights = {key: value.half() if value.is_floating_point() else value.clone()
               for key, value in source.state_dict().items()}
    metadata = bind_model_config(_config(tokenizer, compute_dtype="float16"), allow_legacy_float16=True)
    metadata["precision_policy"] = {"compute_dtype": "float16", "strict_fp32": False,
                                    "tf32_enabled": False, "device": "cpu"}
    monkeypatch.setattr(checkpoint_manager, "load_checkpoint_with_tokenizer",
                        lambda *args, **kwargs: (weights, None, metadata.copy(), tokenizer))
    loaded, _, record = checkpoint_manager.build_model(tmp_path, 1, "cpu", "eval", attention_backend="sdpa")
    assert loaded.compute_dtype == torch.float32
    assert record["precision_conversion"] == {
        "checkpoint_compute_dtype": "float16", "effective_compute_dtype": "float32"}
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match="read-only"):
        checkpoint_manager.build_model(tmp_path, 1, "cpu", "train", attention_backend="sdpa")


@pytest.mark.parametrize(("field", "value", "error"), [
    ("n_layer", True, "n_layer must be a positive integer"),
    ("n_embd", 31, "even rotary head dimension"),
    ("n_kv_head", 3, "divisible by KV heads"),
    ("window_pattern", "LS?", "Invalid window_pattern"),
    ("long_window", 15, "window sizes must satisfy"),
    ("ffn_activation", "unsupported_for_test", "Unsupported FFN activation"),
    ("compute_dtype", "auto", "Unknown compute dtype"),
])
def test_invalid_model_config_is_rejected_before_construction(field, value, error):
    config = _config(make_tokenizer())
    setattr(config, field, value)
    with pytest.raises(ValueError, match=error):
        parse_model_config({"model_config": asdict(config)})
    with pytest.raises(ValueError, match=error):
        GPT(config)


def test_canonical_config_and_fp8_export_round_trip(tmp_path):
    config, tokenizer = _save(tmp_path)
    meta_path = tmp_path / "meta_000001.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    envelope = torch.load(tmp_path / "model_000001.pt", map_location="cpu", weights_only=True)
    digest = bind_model_config(config)["model_config_sha256"]
    assert envelope["model_config_sha256"] == metadata["model_config_sha256"] == digest
    assert bind_model_config(_config(tokenizer, window_pattern="l"))["model_config_sha256"] == digest
    assert "model_config_sha256" not in metadata["model_config"]
    _, _, loaded, loaded_tokenizer = checkpoint_manager.load_checkpoint_with_tokenizer(tmp_path, 1, "cpu")
    assert loaded["model_config_verified"] and loaded["tokenizer_verified"]
    assert checkpoint_manager.tokenizer_sha256(tokenizer) == checkpoint_manager.tokenizer_sha256(loaded_tokenizer)
    exported = tmp_path / "model_config.json"
    export_model_config(["--checkpoint-dir", str(tmp_path), "--step", "1", "--output", str(exported)])
    assert load_fp8_config(exported) == config
    assert json.loads(exported.read_text(encoding="utf-8"))["source_model_config_verified"] is True


@pytest.mark.parametrize(("field", "value", "error"), [
    ("window_pattern", "S", "model config SHA-256 mismatch"),
    ("ffn_activation", "gelu", "model config SHA-256 mismatch"),
    ("rope_theta", 500000, "unknown GPTConfig fields"),
])
def test_config_tampering_is_detected_before_weight_load(tmp_path, monkeypatch, field, value, error):
    _save(tmp_path)
    path = tmp_path / "meta_000001.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["model_config"][field] = value
    path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(checkpoint_manager, "_read_torch", lambda *args, **kwargs: pytest.fail("loaded weights"))
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match=error):
        checkpoint_manager.load_checkpoint_with_tokenizer(tmp_path, 1, "cpu")


@pytest.mark.parametrize("tamper", ["rewritten_metadata_digest", "no_metadata_binding", "no_weight_binding"])
def test_envelope_detects_mismatches_during_selection_and_restore(tmp_path, tamper):
    config, _ = _save(tmp_path, optimizer={"state": {}})
    meta_path = tmp_path / "meta_000001.json"
    model_path = tmp_path / "model_000001.pt"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if tamper == "rewritten_metadata_digest":
        config.window_pattern = "S"
        metadata.update(bind_model_config(config))
    elif tamper == "no_metadata_binding":
        for field in MODEL_CONFIG_BINDING_FIELDS:
            del metadata[field]
    else:
        envelope = torch.load(model_path, map_location="cpu", weights_only=True)
        del envelope["model_config_sha256"]
        torch.save(envelope, model_path)
        metadata["checkpoint_manifest"]["files"][0] = checkpoint_manager._file_record(model_path)
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    reason = "incomplete model config binding" if tamper == "no_metadata_binding" else "binding differs"
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match=reason):
        checkpoint_manager.find_last_step(tmp_path)
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match=reason):
        checkpoint_manager.load_checkpoint_with_tokenizer(tmp_path, 1, "cpu")
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match=reason):
        checkpoint_manager.load_optimizer_checkpoint(tmp_path, 1, "cpu")


def test_current_logits_roundtrip_and_unbound_v2_rejection(tmp_path):
    tokenizer = make_tokenizer()
    config = _config(tokenizer, n_kv_head=2, backout_mode="legacy")
    reference = GPT(config).eval()
    checkpoint_manager.save_checkpoint(
        tmp_path, 1, reference.state_dict(), None, {"model_config": asdict(config)}, tokenizer=tokenizer,
    )
    loaded, _, loaded_meta = checkpoint_manager.build_model(
        tmp_path, 1, torch.device("cpu"), phase="eval", attention_backend="sdpa",
        precision_policy=resolve_precision_policy("cpu", "float32"),
    )
    assert loaded_meta["model_config_verified"]
    assert loaded.config == reference.config
    reference.configure_attention_backend(torch.device("cpu"), "sdpa")
    inputs = torch.tensor([[1, 3, 7, 12]])
    torch.testing.assert_close(loaded(inputs), reference(inputs), rtol=0, atol=0)
    meta_path = tmp_path / "meta_000001.json"
    model_path = tmp_path / "model_000001.pt"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in MODEL_CONFIG_BINDING_FIELDS:
        del metadata[key]
    for key in ("window_pattern", "n_kv_head", "ffn_activation", "backout_mode"):
        del metadata["model_config"][key]
    envelope = torch.load(model_path, map_location="cpu", weights_only=True)
    del envelope["model_config_sha256"]
    torch.save(envelope, model_path)
    metadata["checkpoint_manifest"]["files"][0] = checkpoint_manager._file_record(model_path)
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(checkpoint_manager.CheckpointCompatibilityError, match="incomplete model config binding"):
        checkpoint_manager.build_model(tmp_path, 1, torch.device("cpu"), phase="eval")


def test_new_config_requires_all_fields_and_duplicate_json_keys_are_rejected(tmp_path):
    binding = bind_model_config(_config(make_tokenizer()))
    del binding["model_config"]["window_pattern"]
    with pytest.raises(ValueError, match="missing GPTConfig fields.*window_pattern"):
        parse_model_config(binding, require_digest=True)
    path = tmp_path / "config.json"
    path.write_text('{"model_config":{"n_head":1,"n_head":2}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate model config key: n_head"):
        load_fp8_config(path)


@pytest.mark.parametrize("short_window", [1, 2, 7])
@pytest.mark.parametrize("num_tokens", [1, 2, 8])
def test_window_cost_estimates_match_visible_attention_keys(short_window, num_tokens):
    config = GPTConfig(
        sequence_len=8, vocab_size=32, n_layer=2, n_head=2, n_kv_head=1,
        n_embd=32, window_pattern="SL", short_window=short_window,
        compute_dtype="float32",
    )
    model = GPT(config)
    # Count the actual causal pairs from the public left-window semantics,
    # including q == k. The final full-attention layer remains unrestricted.
    pairs = sum(
        1 for left, _ in model.window_sizes
        for q in range(num_tokens) for k in range(num_tokens)
        if k <= q and q - k <= left
    )
    decode_keys = sum(
        1 for left, _ in model.window_sizes for k in range(num_tokens)
        if num_tokens - 1 - k <= left
    )
    training_keys = sum(
        1 for left, _ in model.window_sizes for k in range(config.sequence_len)
        if config.sequence_len - 1 - k <= left
    )
    head_dim = config.n_embd // config.n_head
    matmul_params = model.num_matmul_params()
    assert model.estimate_decode_flops(num_tokens) == (
        2 * matmul_params + 4 * config.n_head * head_dim * decode_keys
    )
    assert model.estimate_prefill_flops(num_tokens) == (
        2 * matmul_params * num_tokens + 4 * config.n_head * head_dim * pairs
    )
    assert model.kv_read_bytes(num_tokens) == (
        2 * config.n_kv_head * head_dim * model.compute_dtype.itemsize * decode_keys
    )
    # Training retains its existing full-row approximation, with consistent
    # left-window capacity rather than changing the full-attention convention.
    assert model.estimate_flops() == (
        6 * matmul_params + 12 * config.n_head * head_dim * training_keys
    )


def test_full_attention_training_estimate_keeps_existing_formula():
    config = GPTConfig(sequence_len=8, vocab_size=32, n_layer=2, n_head=2,
                       n_kv_head=1, n_embd=32, window_pattern="L")
    model = GPT(config)
    assert model.estimate_flops() == (
        6 * model.num_matmul_params() + 12 * config.n_embd * config.sequence_len * config.n_layer
    )


def test_learned_residual_projection_cost_and_neutral_gate():
    settings = dict(sequence_len=8, vocab_size=32, n_layer=2, n_head=2, n_kv_head=1,
                    n_embd=32, window_pattern="L", compute_dtype="float32")
    standard = GPT(GPTConfig(**settings))
    learned = GPT(GPTConfig(**settings, residual_mode="learned"))
    extra = settings["n_layer"] * settings["n_embd"] ** 2
    assert learned.num_scaling_params()["total"] - standard.num_scaling_params()["total"] == extra
    assert learned.num_matmul_params() - standard.num_matmul_params() == extra
    assert learned.estimate_flops() - standard.estimate_flops() == 6 * extra
    assert learned.estimate_decode_flops(4) - standard.estimate_decode_flops(4) == 2 * extra
    for mode in ("all", "last"):
        assert learned.estimate_prefill_flops(5, mode) - standard.estimate_prefill_flops(5, mode) == 10 * extra

    standard.init_weights()
    learned.init_weights()
    # Nonzero block outputs make the neutral-gate check meaningful at initialization.
    for name, parameter in standard.named_parameters():
        if name.endswith("c_proj.weight"):
            torch.nn.init.normal_(parameter, std=.05)
    state = standard.state_dict()
    for index, block in enumerate(learned.transformer.h):
        state[f"transformer.h.{index}.mixer.gate"] = torch.zeros_like(block.mixer.gate)
    learned.load_state_dict(state)
    for model in (standard, learned):
        model.configure_attention_backend("cpu", "sdpa")
        model.eval()
    tokens = torch.arange(8).unsqueeze(0)
    with torch.no_grad():
        torch.testing.assert_close(learned(tokens), standard(tokens))
