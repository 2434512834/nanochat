"""Training CLI boundaries must be safe for discovery, resume and offline tools."""

import argparse
import ast
import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts.training_cli import training_attention


@pytest.mark.parametrize("name", ["base_train", "chat_sft", "chat_rl"])
def test_import_does_not_start_training(monkeypatch, name):
    monkeypatch.setattr(sys, "argv", [name, "--invalid-training-argument"])
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "max_split_size_mb:64")
    monkeypatch.setenv("NANOCHAT_STRICT_REPLAY", "1")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    module = importlib.import_module(f"scripts.{name}")
    assert callable(module.main)
    assert os.environ["PYTORCH_ALLOC_CONF"] == "max_split_size_mb:64"
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_checkpoint_runtime_is_independent_of_training_scripts():
    root = Path(__file__).resolve().parents[1] / "nanochat"
    paths = [*root.glob("checkpoint*.py"), *root.glob("training/*.py"), root / "base_rng.py", root / "campaign.py"]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "scripts", path
            elif isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "scripts" for alias in node.names), path


def test_training_attention_priority_and_device_validation(monkeypatch):
    parser = argparse.ArgumentParser()
    monkeypatch.setenv("NANOCHAT_TRAIN_ATTENTION_BACKEND", "fa3")
    args = SimpleNamespace(attention_backend="sdpa")
    assert training_attention(args, parser, "cpu") == "sdpa"
    args.attention_backend = None
    assert training_attention(args, parser, "cuda") == "fa3"
    with pytest.raises(SystemExit) as exc:
        training_attention(args, parser, "cpu")
    assert exc.value.code == 2


def test_legacy_training_imports_refer_to_runtime_implementations():
    from nanochat.training import budget, rl_validation, rng, sft_validation
    from scripts import chat_rl_state, chat_sft_core, optimization_profile, sft_admission

    assert chat_sft_core.capture_training_rng is chat_rl_state.capture_training_rng is rng.capture_training_rng
    assert chat_sft_core.restore_training_rng is chat_rl_state.restore_training_rng is rng.restore_training_rng
    assert chat_sft_core.validate_sft_final_eval_report is sft_validation.validate_sft_final_eval_report
    assert sft_admission.validate_data_budget_policy is sft_validation.validate_data_budget_policy
    assert chat_rl_state.validate_resume_state is rl_validation.validate_resume_state
    assert optimization_profile.BudgetGuard is budget.BudgetGuard


def test_file_digest_aliases_match_multiblock_inputs(tmp_path):
    import hashlib

    from nanochat.quantization.artifact import sha
    from nanochat.task_cache_integrity import file_sha256
    from scripts.accept_4060ti_dense import digest
    from scripts.dense_campaign import file_digest
    from scripts.prepare_modelscope_lccc_acceptance import sha256_file
    from scripts.sft_admission import _sha256_file
    from scripts.validation.reports import sha256

    path = tmp_path / "shard"
    for reader in (sha, digest, file_digest, sha256_file, _sha256_file, sha256):
        assert reader is file_sha256
    with pytest.raises(FileNotFoundError):
        file_sha256(path)
    for content in (b"", b"abcd" * 262144 + b"tail"):
        path.write_bytes(content)
        assert file_sha256(path) == hashlib.sha256(content).hexdigest()
