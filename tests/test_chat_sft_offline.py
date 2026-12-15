import hashlib
import json
import os
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.chat_sft_offline import require_sft_offline_resources, sft_offline_issues


def options(base, **overrides):
    values = dict(
        base_dir=base, source="base", model_tag="d1", step=1,
        load_optimizer=False, world_size=1, dataset_path=base / "dialogues",
        need_test_split=False, mmlu_epochs=0, gsm8k_epochs=0,
        chatcore_enabled=False, attention_backend="sdpa",
    )
    values.update(overrides)
    return values


def test_sft_offline_preflight_is_inert_online(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "0")
    assert sft_offline_issues(**options(tmp_path)) == []


def test_sft_offline_preflight_aggregates_model_and_data_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    issues = sft_offline_issues(**options(tmp_path))
    assert any("meta_000001.json" in issue for issue in issues)
    assert any("model_000001.pt" in issue for issue in issues)
    assert any("dialogues" in issue for issue in issues)


def test_sft_offline_preflight_checks_bound_tokenizer_and_active_eval_tasks(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    checkpoint = tmp_path / "base_checkpoints" / "d1"
    checkpoint.mkdir(parents=True)
    digest = hashlib.sha256(b"expected tokenizer").hexdigest()
    (checkpoint / "meta_000001.json").write_text(json.dumps({
        "checkpoint_format_version": 1,
        "checkpoint_id": "0" * 32,
        "step": 1,
        "optimizer_ranks": [],
        "tokenizer": {"sha256": digest, "versions": {}},
    }), encoding="utf-8")
    (checkpoint / "model_000001.pt").write_bytes(b"model exists")
    snapshot = checkpoint / "tokenizers" / f"{digest}.json"
    snapshot.parent.mkdir()
    snapshot.write_bytes(b"wrong tokenizer")
    issues = sft_offline_issues(**options(
        tmp_path, dataset_path=None, chatcore_enabled=True,
    ))
    assert any("tokenizer binding" in issue and "SHA-256 mismatch" in issue for issue in issues)
    assert any("smol-smoltalk/default/train" in issue for issue in issues)
    assert any("cais--mmlu/all/validation" in issue for issue in issues)
    assert any("openai--gsm8k/main/train" in issue for issue in issues)
    assert any("ai2_arc/ARC-Easy/test" in issue for issue in issues)
    assert any("openai_humaneval/openai_humaneval/test" in issue for issue in issues)
    assert not any("auxiliary_train" in issue for issue in issues)


def test_builtin_sft_dev_preflight_does_not_require_public_test_data(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    issues = sft_offline_issues(**options(tmp_path, dataset_path=None))
    assert any("cais--mmlu/all/validation" in issue for issue in issues)
    assert any("openai--gsm8k/main/train" in issue for issue in issues)
    assert not any(issue.startswith("task ") and "/test:" in issue for issue in issues)


def test_sft_offline_requires_warm_start_shards_only_at_matching_world_size(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    checkpoint = tmp_path / "base_checkpoints" / "d1"
    checkpoint.mkdir(parents=True)
    (checkpoint / "meta_000001.json").write_text(json.dumps({
        "checkpoint_format_version": 1,
        "checkpoint_id": "0" * 32,
        "step": 1,
        "optimizer_ranks": [0, 1],
    }), encoding="utf-8")
    (checkpoint / "model_000001.pt").write_bytes(b"model exists")
    changed = sft_offline_issues(**options(tmp_path, world_size=1, load_optimizer=True))
    matching = sft_offline_issues(**options(tmp_path, world_size=2, load_optimizer=True))
    assert not any("optim_000001_rank" in issue for issue in changed)
    assert any("optim_000001_rank0.pt" in issue for issue in matching)
    assert any("optim_000001_rank1.pt" in issue for issue in matching)


def _gloo_sft_offline_worker(rank, init_file, result_dir):
    os.environ["NANOCHAT_OFFLINE"] = "1"
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        kwargs = options(Path(result_dir))
        kwargs.pop("world_size")
        try:
            require_sft_offline_resources(
                rank=rank, world_size=2, ddp=True,
                **kwargs,
            )
        except FileNotFoundError as error:
            message = str(error)
        else:
            message = ""
        (Path(result_dir) / f"offline_rank{rank}.txt").write_text(message, encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.name == "nt", reason="CPU Gloo worker test runs under Linux/WSL")
def test_sft_offline_failure_is_identical_on_all_ranks(tmp_path):
    mp.start_processes(
        _gloo_sft_offline_worker,
        args=(str(tmp_path / "offline_init"), str(tmp_path)),
        nprocs=2, start_method="spawn",
    )
    messages = [(tmp_path / f"offline_rank{rank}.txt").read_text(encoding="utf-8")
                for rank in range(2)]
    assert messages[0] == messages[1]
    assert "meta_000001.json" in messages[0]
    assert "dialogues" in messages[0]
