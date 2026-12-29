"""Failure contracts from the A800 rehearsal. All dependencies are local to each case."""
from contextlib import nullcontext
from functools import cache
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat import checkpoint_manager as checkpoints, flash_attention
from nanochat.agent import sandbox
from eval.fixed_scoring import score_case
from test_checkpoint_manager import make_tokenizer, save


@pytest.mark.parametrize("failure", [FileNotFoundError, PermissionError])
def test_code_reward_loses_sandbox_after_successful_probe(monkeypatch, failure):
    """An infrastructure failure is neither a wrong answer nor a literal match."""
    answer = "def inc(x): return x + 1"
    case = dict(metric="code", answer=answer, environment={
        "function": "inc", "tests": [{"args": [2], "expected": 3}],
    })
    calls = []

    def interrupted(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[0] == "/usr/bin/bwrap"
        if len(calls) == 1:
            assert cmd == sandbox.COMMAND + ["print(1)"]
            assert kwargs["check"] and "input" not in kwargs
            return subprocess.CompletedProcess(cmd, 0)
        assert cmd == sandbox.COMMAND + [sandbox.RUNNER]
        assert json.loads(kwargs["input"]) == [answer, "inc", [2]]
        raise failure(cmd[0])

    # Give the probe its own cache so no synthetic success escapes this test.
    monkeypatch.setattr(sandbox, "check_runtime", cache(sandbox.check_runtime.__wrapped__))
    monkeypatch.setattr(subprocess, "run", interrupted)
    with pytest.raises(failure, match="/usr/bin/bwrap"):
        score_case(case, answer)
    assert len(calls) == 2


@pytest.mark.parametrize("requested", ["auto", "fa3"])
@pytest.mark.parametrize("missing", ["client", "cache"])
def test_offline_fa3_load_failure_then_local_repair(monkeypatch, requested, missing):
    """Exercise the real loader and dispatch, never contact the Hub or launch CUDA."""
    monkeypatch.setenv("NANOCHAT_OFFLINE", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    loader = cache(flash_attention._load_flash_attention_3.__wrapped__)
    monkeypatch.setattr(flash_attention, "_load_flash_attention_3", loader)
    repo = "kernels-community/flash-attn3"
    interface = SimpleNamespace(flash_attn_func=object, flash_attn_with_kvcache=object)
    fallback = SimpleNamespace(flash_attn_func=object, flash_attn_with_kvcache=object)
    calls, fallback_calls = [], []
    repaired = False

    def load_fa2():
        fallback_calls.append(True)
        return fallback

    monkeypatch.setattr(flash_attention, "_load_flash_attention_2", load_fa2)

    def get_kernel(name, *, revision):
        calls.append((name, revision))
        if not repaired:
            raise FileNotFoundError("missing local kernel")
        return SimpleNamespace(flash_attn_interface=interface)

    client = SimpleNamespace(
        install_kernel=lambda name, *, revision: pytest.fail("unexpected install"),
        has_kernel=lambda *a, **kw: pytest.fail("unexpected Hub probe"),
        get_kernel=get_kernel,
    )
    monkeypatch.setitem(sys.modules, "kernels", None if missing == "client" else client)
    report = {}
    resolve = flash_attention.resolve_attention_backend
    if requested == "fa3":
        with pytest.raises(RuntimeError, match="fa3") as error:
            resolve("cuda:0", torch.bfloat16, 128, requested, report=report)
        cause = ModuleNotFoundError if missing == "client" else FileNotFoundError
        assert isinstance(error.value.__cause__, cause)
        assert report["candidate"] == "fa3" and report["fallback_count"] == 0
        assert not fallback_calls
    else:
        backend = resolve("cuda:0", torch.bfloat16, 128, requested, report=report)
        assert backend.name == "fa2" and backend.implementation is fallback
        assert report["candidate"] == "fa2" and report["fallback_count"] == 1
        assert report["fallbacks"][0]["candidate"] == "fa3"
        assert len(fallback_calls) == 1
    assert "kernel_repo" not in report
    assert loader.cache_info().currsize == 0
    assert calls == ([] if missing == "client" else [(repo, "main")])

    repaired = True
    monkeypatch.setitem(sys.modules, "kernels", client)
    backend = resolve("cuda:0", torch.bfloat16, 128, requested, report=report)
    assert backend.name == "fa3" and backend.implementation is interface
    assert report["kernel_repo"] == repo and report["fallback_count"] == 0
    assert len(fallback_calls) == int(requested == "auto")
    assert calls == [(repo, "main")] * (1 if missing == "client" else 2)


@pytest.mark.parametrize("filename,reason", [
    ("model_000002.pt", "model weights do not match the checkpoint metadata"),
    ("optim_000002_rank0.pt", "optimizer shard for rank 0 does not match the checkpoint"),
])
def test_same_step_foreign_payload_with_matching_manifest(tmp_path, filename, reason):
    """Copy the donor's valid manifest entry too, so only identity detects the mix."""
    tokenizer = make_tokenizer()
    active, donor = tmp_path / "active", tmp_path / "donor"
    save(active, 1, tokenizer, optimizer={"update": 1})
    save(active, 2, tokenizer, optimizer={"update": 2})
    save(donor, 2, tokenizer, optimizer={"update": 22})
    meta = active / "meta_000002.json"
    target = json.loads(meta.read_bytes())
    source = json.loads((donor / meta.name).read_bytes())
    assert source["checkpoint_id"] != target["checkpoint_id"]
    assert checkpoints.load_optimizer_checkpoint(active, 2, "cpu") == {"update": 2}
    assert checkpoints.load_optimizer_checkpoint(donor, 2, "cpu") == {"update": 22}
    shutil.copyfile(donor / filename, active / filename)
    record = next(r for r in source["checkpoint_manifest"]["files"] if r["path"] == filename)
    next(r for r in target["checkpoint_manifest"]["files"] if r["path"] == filename).update(record)
    meta.write_text(json.dumps(target), encoding="utf-8")

    with pytest.raises(checkpoints.CheckpointError, match=reason):
        checkpoints.load_checkpoint(active, 2, "cpu", load_optimizer=True)
    with pytest.raises(checkpoints.CheckpointError, match=reason):
        checkpoints.load_optimizer_checkpoint(active, 2, "cpu")
    assert checkpoints.load_optimizer_checkpoint(active, 1, "cpu") == {"update": 1}
    assert checkpoints.load_optimizer_checkpoint(donor, 2, "cpu") == {"update": 22}
