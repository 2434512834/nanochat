from test_checkpoint_manager import make_tokenizer, optimizer_fixture, save
from test_checkpoint_selection import publish_base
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
    save(checkpoint, 1, make_tokenizer())
    snapshot, = (checkpoint / "tokenizers").glob("*.json")
    snapshot.write_bytes(b"wrong tokenizer")
    issues = sft_offline_issues(**options(
        tmp_path, dataset_path=None, chatcore_enabled=True, purpose="diagnostic",
    ))
    assert any("source checkpoint" in issue and "SHA-256 mismatch" in issue for issue in issues)
    assert any("smol-smoltalk/default/train" in issue for issue in issues)
    assert any("cais--mmlu/all/validation" in issue for issue in issues)
    assert any("openai--gsm8k/main/train" in issue for issue in issues)
    assert any("ai2_arc/ARC-Easy/test" in issue for issue in issues)
    assert any("openai_humaneval/openai_humaneval/test" in issue for issue in issues)
    assert not any("auxiliary_train" in issue for issue in issues)


def test_builtin_sft_preflight_requires_own_test_sources_for_isolation(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    issues = sft_offline_issues(**options(tmp_path, dataset_path=None))
    assert any("cais--mmlu/all/validation" in issue for issue in issues)
    assert any("openai--gsm8k/main/train" in issue for issue in issues)
    assert any("smol-smoltalk/default/test" in issue for issue in issues)
    assert any("cais--mmlu/all/test" in issue for issue in issues)
    assert any("openai--gsm8k/main/test" in issue for issue in issues)
    assert not any("ai2_arc/" in issue or "openai_humaneval/" in issue for issue in issues)


def test_sft_offline_rejects_warm_start_with_mismatched_world_size_or_corrupt_shard(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    checkpoint = tmp_path / "base_checkpoints" / "d1"
    publish_base(checkpoint, step=1, optimizer=optimizer_fixture())
    changed = sft_offline_issues(**options(tmp_path, world_size=2, load_optimizer=True))
    assert any("optimizer state does not match" in issue for issue in changed)
    (checkpoint / "optim_000001_rank0.pt").write_bytes(b"corrupt")
    matching = sft_offline_issues(**options(tmp_path, world_size=1, load_optimizer=True))
    assert any("optim_000001_rank0.pt" in issue for issue in matching)
    weights_only = sft_offline_issues(**options(tmp_path, world_size=1, load_optimizer=False))
    assert not any("source checkpoint" in issue for issue in weights_only)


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
