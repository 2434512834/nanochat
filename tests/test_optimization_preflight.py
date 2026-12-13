"""Isolation, fallback, and least-free-rank admission for GPU probes."""

import json
import inspect
import subprocess
from types import SimpleNamespace

import torch

from scripts.optimization_experiments import (
    assess_memory_margin, preflight_command, preflight_with_auto_fallback,
    recommended_preflight_trial, run_isolated_preflight,
)
from scripts.optimization_experiments import main as experiments_main
from scripts.optimization_preflight_worker import classify_error
from scripts.optimization_preflight_worker import _bind_attention_in_disposable_worker
from nanochat.flash_attention import ATTENTION_PREFLIGHT_TIMEOUT_SECONDS, AttentionBackend
import nanochat.flash_attention as attention_module


def success(rank, *, total=16000, peak=1000, free=13000):
    return {"status": "ok", "rank": rank, "resolved_backend": "sdpa",
            "total_memory_mib": total, "peak_reserved_mib": peak,
            "min_observed_free_mib": free}


def test_tightest_rank_controls_batch_admission():
    attempt = {"status": "ok", "rank_reports": [success(0, free=5000),
                                               success(1, free=1100)]}
    result = assess_memory_margin(attempt, reserve_mib=1200, reserve_fraction=0.05)
    assert not result["admitted"]
    assert result["tightest_rank"] == 1
    assert result["slack_mib"] == 1100
    assert result["required_reserve_mib"] == 1200


def test_auto_runtime_failure_retries_sdpa_in_a_new_launch():
    launched = []

    def runner(spec, *, world_size, timeout_seconds):
        launched.append((spec["attention_backend"], len(launched) + 100))
        if spec["attention_backend"] == "auto":
            return {"status": "error", "kind": "cuda_runtime", "process_pid": launched[-1][1],
                    "rank_reports": [{"status": "error", "rank": 0,
                                      "stage": "warmup_update", "resolved_backend": "fa3"}]}
        return {"status": "ok", "kind": None, "process_pid": launched[-1][1],
                "rank_reports": [success(0)]}

    report = preflight_with_auto_fallback(
        {"attention_backend": "auto", "batch_size": 2},
        world_size=1, timeout_seconds=10, reserve_mib=100, reserve_fraction=0.1,
        runner=runner,
    )
    assert launched == [("auto", 100), ("sdpa", 101)]
    assert report["status"] == "ok" and report["memory_margin"]["admitted"]
    assert report["selected_backend"] == "sdpa"


def test_explicit_backend_and_oom_never_retry_in_same_process():
    calls = []

    def runner(spec, *, world_size, timeout_seconds):
        calls.append(spec["attention_backend"])
        return {"status": "error", "kind": "oom", "process_pid": len(calls),
                "rank_reports": [{"status": "error", "rank": 0,
                                  "stage": "warmup_update", "resolved_backend": "fa3"}]}

    for backend in ("auto", "fa3"):
        report = preflight_with_auto_fallback(
            {"attention_backend": backend, "batch_size": 8}, world_size=1,
            timeout_seconds=10, reserve_mib=100, reserve_fraction=0.1,
            runner=runner,
        )
        assert len(report["attempts"]) == 1
    assert calls == ["auto", "fa3"]


def test_attention_probe_oom_retries_sdpa_only_in_new_worker():
    launches = []

    def runner(spec, *, world_size, timeout_seconds):
        launches.append(spec["attention_backend"])
        if len(launches) == 1:
            return {"status": "error", "kind": "oom", "process_pid": 101,
                    "rank_reports": [{"status": "error", "rank": 0,
                                      "stage": "attention_resolve", "resolved_backend": None}]}
        return {"status": "ok", "kind": None, "process_pid": 102,
                "rank_reports": [success(0)]}

    report = preflight_with_auto_fallback(
        {"attention_backend": "auto", "batch_size": 1}, world_size=1,
        timeout_seconds=10, reserve_mib=100, reserve_fraction=0.1,
        runner=runner,
    )
    assert launches == ["auto", "sdpa"]
    assert [attempt["process_pid"] for attempt in report["attempts"]] == [101, 102]
    assert report["selected_backend"] == "sdpa"


def test_mixed_rank_backends_are_not_admitted():
    def runner(spec, *, world_size, timeout_seconds):
        rank0 = success(0)
        rank1 = {**success(1), "resolved_backend": "fa2"}
        return {"status": "ok", "kind": None, "rank_reports": [rank0, rank1]}

    report = preflight_with_auto_fallback(
        {"attention_backend": "sdpa", "batch_size": 2}, world_size=2,
        timeout_seconds=10, reserve_mib=100, reserve_fraction=0.1, runner=runner,
    )
    assert report["status"] == "error"
    assert report["failure_kind"] == "backend_mismatch"
    assert not report["memory_margin"]["admitted"]


def test_independent_documents_report_effective_segmented_sdpa():
    def runner(spec, *, world_size, timeout_seconds):
        rank = {**success(0), "resolved_backend": "fa3",
                "effective_training_backend": "segmented_sdpa"}
        return {"status": "ok", "kind": None, "rank_reports": [rank]}

    report = preflight_with_auto_fallback(
        {"attention_backend": "auto", "batch_size": 1,
         "independent_documents": True}, world_size=1,
        timeout_seconds=10, reserve_mib=100, reserve_fraction=0.1,
        runner=runner,
    )
    assert report["selected_backend"] == "fa3"
    assert report["effective_training_backend"] == "segmented_sdpa"


def test_isolated_launch_collects_each_rank_and_uses_torchrun_for_multigpu():
    seen = []

    class Process:
        def __init__(self, command, **_kwargs):
            self.pid = 1234 + len(seen)
            self.returncode = None
            self.command = command
            seen.append(self.pid)

        def communicate(self, timeout):
            prefix = self.command[self.command.index("--result-prefix") + 1]
            for rank in range(2):
                with open(f"{prefix}.rank{rank}.json", "w", encoding="utf-8") as stream:
                    json.dump(success(rank), stream)
            self.returncode = 0

    for _ in range(2):
        report = run_isolated_preflight(
            {"batch_size": 2, "attention_backend": "sdpa"},
            world_size=2, timeout_seconds=5, process_factory=Process,
        )
        assert report["status"] == "ok"
        assert len(report["rank_reports"]) == 2
    assert seen == [1234, 1235]
    command = preflight_command("spec.json", "result", 2)
    assert "torch.distributed.run" in command
    assert "--nproc_per_node=2" in command


def test_timeout_kills_process_group(monkeypatch):
    killed = []

    class HungProcess:
        pid = 9999
        returncode = None

        def __init__(self, command, **_kwargs):
            self.command = command

        def communicate(self, timeout):
            raise subprocess.TimeoutExpired(self.command, timeout)

        def wait(self, timeout):
            self.returncode = -15

    monkeypatch.setattr("scripts.optimization_experiments.os.killpg",
                        lambda pid, number: killed.append((pid, number)))
    report = run_isolated_preflight(
        {"batch_size": 1}, world_size=1, timeout_seconds=0.01,
        process_factory=HungProcess,
    )
    assert killed and killed[0][0] == 9999
    assert report["status"] == "error" and report["kind"] == "timeout"


def test_cuda_faults_are_reported_without_reusing_the_worker():
    assert classify_error(torch.cuda.OutOfMemoryError("CUDA out of memory")) == "oom"
    assert classify_error(RuntimeError("CUDA error: device-side assert triggered")) == "cuda_runtime"
    assert classify_error(RuntimeError("an illegal memory access was encountered")) == "cuda_runtime"


def test_inner_attention_timeout_leaves_margin_for_nccl_collective():
    assert ATTENTION_PREFLIGHT_TIMEOUT_SECONDS == 480
    assert ATTENTION_PREFLIGHT_TIMEOUT_SECONDS < 600
    assert (inspect.signature(attention_module._run_isolated_attention_probe)
            .parameters["timeout_seconds"].default == ATTENTION_PREFLIGHT_TIMEOUT_SECONDS)


def test_disposable_gpu_worker_probes_directly_without_nested_process(monkeypatch):
    calls = []
    report = {"selected": "sdpa", "windows": [[8, 0]]}
    model = SimpleNamespace(
        config=SimpleNamespace(n_embd=128, n_head=2, n_kv_head=2, sequence_len=8),
        cos=SimpleNamespace(dtype=torch.bfloat16), window_sizes=[(8, 0)],
        _attention_backend=None, attention_preflight=None,
        configure_attention_backend=lambda *_args: (_ for _ in ()).throw(
            AssertionError("nested GPT.configure spawned a worker")),
    )

    def direct_resolver(device, dtype, head_dim, n_head, n_kv_head, windows,
                        requested, sequence_len):
        calls.append((device, dtype, head_dim, n_head, n_kv_head,
                      windows, requested, sequence_len))
        return AttentionBackend("sdpa"), report

    monkeypatch.setattr("scripts.optimization_preflight_worker.resolve_preflighted_attention_backend",
                        direct_resolver)
    monkeypatch.setattr(attention_module, "_run_isolated_attention_probe",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(
                            AssertionError("disposable worker spawned an inner process")))
    assert _bind_attention_in_disposable_worker(model, torch.device("cuda:0"), "sdpa") == "sdpa"
    assert model._attention_backend.name == "sdpa"
    assert model.attention_preflight is report
    assert calls == [(torch.device("cuda:0"), torch.bfloat16, 64, 2, 2,
                      [(8, 0)], "sdpa", 8)]


def test_recommendation_binds_batch_and_backend_from_same_trial(tmp_path, monkeypatch):
    def fake_probe(_config, *, batch_size, **_kwargs):
        backend = {8: "fa3", 4: "sdpa", 2: "fa2"}[batch_size]
        return {"status": "ok", "batch_size": batch_size,
                "selected_backend": backend,
                "effective_training_backend": backend,
                "configuration": {"grad_accum_steps": 1, "compile_model": True},
                "memory_margin": {"admitted": batch_size != 8}}

    monkeypatch.setattr("scripts.optimization_experiments.gpu_preflight", fake_probe)
    monkeypatch.setattr("scripts.optimization_experiments.torch.cuda.device_count", lambda: 1)
    # The probe is synthetic; allow precision policy resolution when the CPU
    # acceptance runner deliberately hides every real CUDA device.
    monkeypatch.setattr("scripts.optimization_experiments.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("scripts.optimization_experiments.torch.cuda.get_device_capability",
                        lambda _device=None: (8, 9))
    monkeypatch.setenv("NANOCHAT_DTYPE", "bfloat16")
    output = tmp_path / "report.json"
    assert experiments_main([
        "--depth", "1", "--aspect-ratio", "128", "--head-dim", "64",
        "--vocab-size", "128", "--sequence-len", "8", "--attention", "mha",
        "--window-pattern", "L", "--gpu-preflight", "--device-batch-size", "2",
        "--batch-candidate", "4", "--batch-candidate", "8", "--output", str(output),
    ]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))[0]["gpu_preflight"]
    assert report["recommended_device_batch_size"] == 4
    assert report["recommended_attention_backend"] == "sdpa"
    assert report["recommended_effective_training_backend"] == "sdpa"
    recommendation = report["recommendation"]
    assert recommendation["trial_index"] == 1  # requested Batch sizes are 8, 4, 2
    assert recommendation["device_batch_size"] == report["trials"][1]["batch_size"]
    assert recommendation["attention_backend"] == report["trials"][1]["selected_backend"]
    assert recommendation["effective_training_backend"] == report["trials"][1]["effective_training_backend"]
    assert "--device-batch-size=4" in recommendation["base_cli_args"]
    assert "--attention-backend=sdpa" in recommendation["base_cli_args"]
    assert "--total-batch-size=32" in recommendation["base_cli_args"]
    assert "--data-shuffle-seed=42" in recommendation["base_cli_args"]
    assert recommended_preflight_trial([report["trials"][0]]) is None
    uncompiled = {**report["trials"][1],
                  "configuration": {"grad_accum_steps": 1, "compile_model": False}}
    assert recommended_preflight_trial([uncompiled]) is None
