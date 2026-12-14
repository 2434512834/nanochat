"""CUDA Attention probes run in disposable processes before GPT binds a backend."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

import nanochat.flash_attention as attention
from nanochat.gpt import GPT, GPTConfig


@pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
def test_sigint_reaps_real_isolated_worker(tmp_path):
    pid_path = tmp_path / "worker.pid"
    interrupted_path = tmp_path / "interrupted"
    parent_code = """
import os
from pathlib import Path
import subprocess
import sys
import nanochat.flash_attention as attention

worker_code = "import os, sys, time; from pathlib import Path; Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)"
original_popen = subprocess.Popen
def spawn_worker(_command, **kwargs):
    return original_popen([sys.executable, "-c", worker_code, sys.argv[1]], **kwargs)
attention.subprocess.Popen = spawn_worker
try:
    attention._run_isolated_attention_probe({"backend": "sdpa"}, timeout_seconds=60)
except KeyboardInterrupt:
    Path(sys.argv[2]).write_text("interrupted")
"""
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code, str(pid_path), str(interrupted_path)],
        cwd=Path(attention.__file__).resolve().parents[1],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    worker_pid = None
    try:
        deadline = time.monotonic() + 30
        while not pid_path.exists() and time.monotonic() < deadline:
            if parent.poll() is not None:
                break
            time.sleep(0.05)
        assert pid_path.exists(), parent.communicate(timeout=5)[1]
        worker_pid = int(pid_path.read_text())
        os.kill(parent.pid, signal.SIGINT)
        _stdout, stderr = parent.communicate(timeout=10)
        assert parent.returncode == 0, stderr
        assert interrupted_path.exists(), stderr
        with pytest.raises(ProcessLookupError):
            os.kill(worker_pid, 0)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.communicate(timeout=5)
        if worker_pid is not None:
            try:
                os.killpg(worker_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_auto_failed_candidates_use_distinct_real_worker_pids():
    # FA3 and FA2 cannot load on CPU, which gives two deterministic failures
    # without requiring a FlashAttention installation or risking the test GPU.
    backend, report = attention._resolve_isolated_attention_backend(
        "cpu", torch.float32, 64, 1, 1, [(-1, 0)], "auto",
    )
    assert backend.name == "sdpa"
    attempts = report["attempts"]
    assert [entry["backend"] for entry in attempts] == ["fa3", "fa2", "sdpa"]
    assert [entry["stage"] for entry in attempts] == [
        "isolated_probe", "isolated_probe", "passed",
    ]
    pids = [entry["pid"] for entry in attempts]
    assert len(set(pids)) == 3
    assert os.getpid() not in pids
    assert all(entry["rank_reports"][0]["pid"] == entry["pid"] for entry in attempts)


def test_cuda_parent_only_loads_backend_after_child_passes(monkeypatch):
    calls = []

    def child(spec, **_kwargs):
        calls.append(("worker", spec["backend"]))
        assert spec["sequence_len"] == 512
        return {"status": "ok", "pid": 123, "checked_windows": [[8, 0]]}

    def load(_device, _dtype, _head_dim, requested):
        calls.append(("safe_load", requested))
        return attention.AttentionBackend(requested)

    monkeypatch.setattr(attention, "_run_isolated_attention_probe", child)
    monkeypatch.setattr(attention, "resolve_attention_backend", load)
    monkeypatch.setattr(attention, "preflight_attention_backend",
                        lambda *_args: pytest.fail("parent ran an Attention kernel probe"))
    backend, report = attention.resolve_isolated_attention_backend(
        "cuda:0", torch.bfloat16, 64, 2, 2, [(8, 0)], requested="sdpa",
        sequence_len=512,
    )
    assert backend.name == "sdpa"
    assert report["isolated"] is True
    assert calls == [("worker", "sdpa"), ("safe_load", "sdpa")]


def test_explicit_backend_failure_does_not_try_another_candidate(monkeypatch):
    calls = []

    def child(spec, **_kwargs):
        calls.append(spec["backend"])
        return {"status": "error", "pid": 101, "stage": "probe",
                "error": "device-side assert"}

    monkeypatch.setattr(attention, "_run_isolated_attention_probe", child)
    with pytest.raises(RuntimeError, match="fa3 isolated probe failed"):
        attention.resolve_isolated_attention_backend(
            "cuda:0", torch.bfloat16, 64, 2, 2, [(8, 0)], requested="fa3",
        )
    assert calls == ["fa3"]


def test_all_ranks_must_pass_same_candidate_before_parent_load(monkeypatch):
    calls = []

    def child(spec, **_kwargs):
        calls.append(spec["backend"])
        return {"status": "ok", "pid": 100 + len(calls),
                "checked_windows": [[8, 0]]}

    def gather(local):
        if "status" not in local:
            return [local, local]
        if calls[-1] == "fa3":
            return [local, {"status": "error", "pid": 202,
                            "stage": "probe", "error": "rank 1 kernel failure"}]
        return [local, {**local, "pid": 203}]

    monkeypatch.setattr(attention, "_run_isolated_attention_probe", child)
    monkeypatch.setattr(attention, "_gather_attention_reports", gather)
    monkeypatch.setattr(attention, "resolve_attention_backend",
                        lambda _device, _dtype, _head_dim, requested:
                        attention.AttentionBackend(requested))
    backend, report = attention.resolve_isolated_attention_backend(
        "cuda:0", torch.bfloat16, 64, 2, 2, [(8, 0)], requested="auto",
    )
    assert backend.name == "fa2"
    assert calls == ["fa3", "fa2"]
    assert "rank 1" in report["attempts"][0]["error"]


def test_worker_cleanup_failure_aborts_all_ranks_without_fallback(monkeypatch):
    calls = []

    def child(spec, **_kwargs):
        calls.append(spec["backend"])
        return {"status": "ok", "pid": 101, "checked_windows": [[8, 0]]}

    def gather(local):
        if "status" not in local:
            return [local, local]
        return [local, {"status": "error", "pid": 202, "stage": "cleanup",
                        "error": "reap timed out", "cleanup_failed": True}]

    monkeypatch.setattr(attention, "_run_isolated_attention_probe", child)
    monkeypatch.setattr(attention, "_gather_attention_reports", gather)
    monkeypatch.setattr(attention, "resolve_attention_backend",
                        lambda *_args, **_kwargs: pytest.fail("parent loaded a backend"))
    with pytest.raises(RuntimeError, match="worker cleanup failed"):
        attention._resolve_isolated_attention_backend(
            "cpu", torch.float32, 64, 1, 1, [(-1, 0)], "auto",
        )
    assert calls == ["fa3"]


def test_mismatched_rank_configuration_fails_before_workers_start(monkeypatch):
    monkeypatch.setattr(attention, "_gather_attention_reports",
                        lambda local: [local, {**local, "n_kv_head": 4}])
    monkeypatch.setattr(attention, "_run_isolated_attention_probe",
                        lambda *_args: pytest.fail("worker started despite rank mismatch"))
    with pytest.raises(RuntimeError, match="differs across ranks"):
        attention.resolve_isolated_attention_backend(
            "cuda:0", torch.bfloat16, 64, 4, 2, [(8, 0)], requested="auto",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU unavailable")
def test_gpt_configures_sdpa_from_a_real_isolated_cuda_probe():
    config = GPTConfig(
        sequence_len=8, vocab_size=128, n_layer=1, n_head=2,
        n_kv_head=2, n_embd=128, window_pattern="L",
        compute_dtype="bfloat16",
    )
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda:0")
    model.init_weights()
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state("cuda:0").clone()
    assert model.configure_attention_backend("cuda:0", "sdpa") == "sdpa"
    assert model.attention_preflight["isolated"] is True
    assert model.attention_preflight["attempts"][0]["pid"] != os.getpid()
    assert model.attention_preflight["windows"] == [[8, 0]]
    assert model.attention_preflight["sequence_len"] == 8
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert torch.equal(torch.cuda.get_rng_state("cuda:0"), cuda_rng)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("backend", ["fa2-torch", "auto"])
def test_full_context_uses_bounded_real_cuda_probe(backend):
    native_fa2_supported = torch.cuda.get_device_capability(0)[0] in (8, 9)
    if backend == "fa2-torch" and (
        not native_fa2_supported or not torch.backends.cuda.is_flash_attention_available()
    ):
        pytest.skip("fa2-torch is unavailable on this CUDA architecture")
    if backend == "auto" and native_fa2_supported:
        pytest.skip("SDPA fallback test requires a CUDA architecture outside the FA2 allowlist")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 unavailable")
    config = GPTConfig(
        sequence_len=512, vocab_size=128, n_layer=1, n_head=4,
        n_kv_head=2, n_embd=256, window_pattern="L",
        compute_dtype="bfloat16",
    )
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda:0")
    model.init_weights()
    expected = "sdpa" if backend == "auto" else "fa2-torch"
    assert model.configure_attention_backend("cuda:0", backend) == expected
    assert model.attention_preflight["n_head"] == 4
    assert model.attention_preflight["n_kv_head"] == 2
    assert model.attention_preflight["sequence_len"] == 512
    assert model.attention_preflight["windows"] == [[512, 0]]
    selected = model.attention_preflight["attempts"][-1]
    assert selected["backend"] == expected and selected["pid"] != os.getpid()
