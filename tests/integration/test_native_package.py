"""Offline native deployment through the public CLI."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.runtime.checkpoint_manager import checkpoint_family_directory, save_checkpoint
from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir
from nanochat.tokenizer.word_tokenizer import WordTokenizer
from scripts.tokenizer.tok_train import build_token_bytes, write_tokenizer_artifacts


def test_word_package_validates_under_training_environment(tmp_path):
    base_dir = tmp_path / "base"
    tokenizer_dir = base_dir / "tokenizer_word"
    original = WordTokenizer.train_from_iterator(["old corpus"], 288)
    write_tokenizer_artifacts(original, build_token_bytes(original), tokenizer_dir, {})
    original, _ = load_tokenizer_from_dir(tokenizer_dir)
    tokenizer = WordTokenizer.train_from_iterator(["你好 NanoChat", "Hello world"], 288)
    write_tokenizer_artifacts(tokenizer, build_token_bytes(tokenizer), tokenizer_dir, {})
    tokenizer, _ = load_tokenizer_from_dir(tokenizer_dir)
    assert tokenizer.semantic_fingerprint != original.semantic_fingerprint

    config = GPTConfig(
        n_layer=1, sequence_len=64, vocab_size=tokenizer.get_vocab_size(),
        n_embd=64, n_head=2, n_kv_head=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = GPT(config)
        model.init_weights()
    tag = "fixture"
    checkpoint_dir = Path(checkpoint_family_directory("base", tag, base_dir=base_dir))
    checkpoint_dir.mkdir(parents=True)
    save_checkpoint(checkpoint_dir, 1, model.state_dict(), None, {
        "step": 1, "model_config": asdict(config),
        "tokenizer_fingerprint": tokenizer.semantic_fingerprint,
        "parent_checkpoint": None, "conversion_method": "train_from_scratch",
    })

    package = tmp_path / "package"
    env = dict(os.environ, NANOCHAT_TOKENIZER_TYPE="word", CUDA_VISIBLE_DEVICES="")
    command = [sys.executable, "-m", "scripts.checkpoint.native_package"]
    subprocess.run(
        [*command, "export", "--base-dir", str(base_dir), "--source", "base",
         "--model-tag", tag, "--step", "1", "--package", str(package)],
        env=env, check=True,
    )
    inspected = subprocess.run(
        [*command, "inspect", "--package", str(package)], env=env, check=True, capture_output=True,
    )
    manifest = json.loads(inspected.stdout)
    assert manifest["tokenizer_fingerprint"] == tokenizer.semantic_fingerprint
    assert (package / "tokenizer").is_dir()

    report = tmp_path / "validation.json"
    subprocess.run(
        [*command, "validate", "--package", str(package), "--device-type", "cpu", "--report", str(report)],
        env=env, check=True,
    )
    validated = json.loads(report.read_bytes())
    assert validated["package_fingerprint"] == manifest["fingerprint"]
    assert validated["prefill"] == validated["cached_decode"] == validated["generation_smoke"] == "passed"
