import json
import subprocess
import sys
from dataclasses import asdict

import pytest
import tiktoken
import torch

from chat.engine import KVCache
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.runtime.checkpoint_storage import stable_file_sha256
from nanochat.tokenizer.tokenizer import (
    SPLIT_PATTERN,
    TOKENIZER_ADDED_TOKENS,
    RustBPETokenizer,
    load_tokenizer_from_dir,
)
from nanochat.tokenizer.word_tokenizer import WordTokenizer
from quantization.deployment import (
    REPORT,
    WEIGHTS,
    _input,
    export_int8,
    inspect_package,
    load_quantized_deployment,
    resolve_explicit_device,
)
from scripts.tokenizer.tok_train import build_token_bytes, write_tokenizer_artifacts


@pytest.fixture
def checkpoint(tmp_path, request):
    heads, fused, tied, tokenizer_type, context = getattr(
        request, "param", (4, True, True, WordTokenizer, 32)
    )
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    if tokenizer_type is RustBPETokenizer:
        ranks = {bytes([index]): index for index in range(256)}
        ranks[b"ab"] = len(ranks)
        tokenizer = RustBPETokenizer(tiktoken.Encoding(
            name="quantization-test", pat_str=SPLIT_PATTERN, mergeable_ranks=ranks,
            special_tokens={name: len(ranks) + index for index, name in enumerate(TOKENIZER_ADDED_TOKENS)},
        ))
    else:
        tokenizer = tokenizer_type.train_from_iterator(["你好 NanoChat", "Hello world"], 288)
    write_tokenizer_artifacts(tokenizer, build_token_bytes(tokenizer), inbox / "tokenizer", {})
    tokenizer, _ = load_tokenizer_from_dir(inbox / "tokenizer")
    config = GPTConfig(
        n_layer=1, sequence_len=context, vocab_size=tokenizer.get_vocab_size(),
        n_embd=512, n_head=heads, n_kv_head=2, qkv_fusion=fused, tie_embedding=tied,
    )
    model = GPT(config)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model.init_weights()
    model_path = inbox / "model_000001.pt"
    torch.save(model.state_dict(), model_path)
    digest, _ = stable_file_sha256(model_path)
    metadata_path = inbox / "meta_000001.json"
    metadata_path.write_text(json.dumps({
        "step": 1, "model_config": asdict(config),
        "checkpoint_sha256": digest, "tokenizer_fingerprint": tokenizer.semantic_fingerprint,
    }), encoding="utf-8")
    return inbox, model_path, metadata_path, digest


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA")
@pytest.mark.parametrize(
    "checkpoint",
    [(4, True, True, RustBPETokenizer, 32), (8, False, False, WordTokenizer, 32)],
    indirect=True,
    ids=["gqa4-fused-tied-bpe", "gqa8-unfused-untied-word"],
)
def test_export_and_explicit_cuda_load(checkpoint, tmp_path, record_property):
    inbox, model_path, _, digest = checkpoint
    device = resolve_explicit_device("cuda")
    assert device.index == torch.cuda.current_device()
    output = tmp_path / "package"
    subprocess.run(
        [sys.executable, "-m", "quantization", "--input-dir", str(inbox), "--output-dir", str(output)],
        check=True,
    )
    assert stable_file_sha256(model_path)[0] == digest
    manifest, _ = inspect_package(output)
    assert not manifest["source_checkpoint"]["legacy"]
    config = GPTConfig(**manifest["model_config"])
    expected = {"c_qkv"} if config.qkv_fusion else {"c_q", "c_k", "c_v"}
    assert {
        name.rsplit(".", 1)[-1] for name in manifest["modules"]
        if ".attn." in name and not name.endswith(".c_proj")
    } == expected
    assert "lm_head" not in manifest["modules"]
    model, tokenizer, metadata = load_quantized_deployment(output, "cuda")
    assert model.get_device() == device
    assert (model.lm_head.weight is model.transformer.wte.weight) == config.tie_embedding
    for name in expected:
        assert getattr(model.transformer.h[0].attn, name).weight.qdata.dtype == torch.int8
    report = json.loads((output / REPORT).read_text(encoding="utf-8"))
    stats = report["model"]
    reference, _, _ = _input(inbox, device)
    assert stats["total_parameters"] == sum(parameter.numel() for parameter in reference.parameters())
    assert stats["bf16_parameter_bytes"] == stats["total_parameters"] * 2
    assert stats["quantized_parameter_bytes_including_scales"] == (
        stats["bf16_parameter_bytes"] - report["selected_before_bytes"] + report["selected_after_bytes"]
    )
    assert stats["lm_head_unique_weight_bytes"] == (
        0 if config.tie_embedding else reference.lm_head.weight.numel() * 2
    )
    inspection = subprocess.check_output(
        [sys.executable, "-m", "quantization", "--inspect-package", str(output)], text=True
    )
    assert json.loads(inspection)["package_size_bytes"] == sum(
        path.stat().st_size for path in output.rglob("*") if path.is_file()
    )
    tokens = torch.tensor([[1, 2, 3, 4, 5]], device=device)
    cache = KVCache(
        1, config.n_kv_head, tokens.shape[1], config.n_embd // config.n_head,
        config.n_layer, device, torch.bfloat16,
    )
    with torch.inference_mode():
        bf16_logits = reference(tokens).float()
        int8_logits = model(tokens).float()
        prefill = model(tokens[:, :-1], kv_cache=cache).float()
        decode = model(tokens[:, -1:], kv_cache=cache).float()
    assert cache.get_pos() == tokens.shape[1]
    assert bool(bf16_logits.isfinite().all() & int8_logits.isfinite().all())
    record_property(
        "synthetic_bf16_int8_relative_logit_error",
        ((int8_logits - bf16_logits).norm() / bf16_logits.norm()).item(),
    )
    for name in manifest["modules"]:
        original = reference.get_submodule(name).weight.float()
        weight = model.get_submodule(name).weight
        scale = weight.scale.float()
        dequantized = weight.qdata.float() * scale
        # Nearest INT8 values differ by at most half a quantization step,
        # allowing for BF16 rounding and saturation at the positive endpoint.
        assert bool(((original - dequantized).abs() <= scale * 1.25).all())
    torch.testing.assert_close(prefill, int8_logits[:, :-1], atol=0.04, rtol=0.03)
    torch.testing.assert_close(decode, int8_logits[:, -1:], atol=0.04, rtol=0.03)
    assert tokenizer.semantic_fingerprint == metadata["tokenizer_fingerprint"]
    with pytest.raises(FileExistsError):
        export_int8(inbox, output)
    with (output / WEIGHTS).open("ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(ValueError, match="integrity mismatch"):
        inspect_package(output)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA")
@pytest.mark.parametrize(
    "checkpoint", [(4, True, True, RustBPETokenizer, 1)], indirect=True
)
def test_export_validates_a_single_position_context(checkpoint, tmp_path):
    inbox, _, _, _ = checkpoint
    output = tmp_path / "single-position-package"
    export_int8(inbox, output)
    manifest, _ = inspect_package(output)
    assert manifest["model_config"]["sequence_len"] == 1


@pytest.mark.parametrize(
    ("key", "replacement", "message"),
    [
        ("step", 2, "Metadata step"),
        ("checkpoint_sha256", "sha256:" + "0" * 64, "SHA256"),
        ("tokenizer_fingerprint", "sha256:" + "0" * 64, "Tokenizer semantic fingerprint"),
    ],
)
def test_manual_input_rejects_mismatched_metadata(checkpoint, key, replacement, message):
    inbox, _, metadata, _ = checkpoint
    contents = json.loads(metadata.read_text(encoding="utf-8"))
    contents[key] = replacement
    metadata.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _input(inbox, torch.device("cpu"))
