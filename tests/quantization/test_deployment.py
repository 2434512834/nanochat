import json
import subprocess
import sys
from dataclasses import asdict

import pytest
import torch

from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.runtime.checkpoint_storage import stable_file_sha256
from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir
from nanochat.tokenizer.word_tokenizer import WordTokenizer
from quantization.deployment import (
    WEIGHTS,
    export_int8,
    inspect_package,
    load_quantized_deployment,
    resolve_explicit_device,
)
from scripts.tokenizer.tok_train import build_token_bytes, write_tokenizer_artifacts


@pytest.fixture
def checkpoint(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    tokenizer = WordTokenizer.train_from_iterator(["你好 NanoChat", "Hello world"], 512)
    write_tokenizer_artifacts(tokenizer, build_token_bytes(tokenizer), inbox / "tokenizer", {})
    tokenizer, _ = load_tokenizer_from_dir(inbox / "tokenizer")
    config = GPTConfig(
        n_layer=1, sequence_len=32, vocab_size=tokenizer.get_vocab_size(),
        qkv_fusion=True, tie_embedding=True,
    )
    model = GPT(config)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA")
def test_export_and_explicit_cuda_load(checkpoint, tmp_path):
    pytest.importorskip("torchao")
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
    assert "transformer.h.0.attn.c_qkv" in manifest["modules"]
    assert "lm_head" not in manifest["modules"]
    model, tokenizer, metadata = load_quantized_deployment(output, "cuda")
    assert model.get_device() == device
    assert model.lm_head.weight is model.transformer.wte.weight
    assert model.transformer.h[0].attn.c_qkv.weight.qdata.dtype == torch.int8
    assert tokenizer.semantic_fingerprint == metadata["tokenizer_fingerprint"]
    with pytest.raises(FileExistsError):
        export_int8(inbox, output)
    with (output / WEIGHTS).open("ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(ValueError, match="integrity mismatch"):
        inspect_package(output)

@pytest.mark.parametrize(
    ("key", "replacement", "message"),
    [
        ("step", 2, "Metadata step"),
        ("checkpoint_sha256", "sha256:" + "0" * 64, "SHA256"),
        ("tokenizer_fingerprint", "sha256:" + "0" * 64, "Tokenizer semantic fingerprint"),
    ],
)
def test_manual_input_rejects_mismatched_metadata(checkpoint, key, replacement, message):
    from quantization.deployment import _input

    inbox, _, metadata, _ = checkpoint
    contents = json.loads(metadata.read_text(encoding="utf-8"))
    contents[key] = replacement
    metadata.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _input(inbox, torch.device("cpu"))
