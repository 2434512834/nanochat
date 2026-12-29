"""Offline contracts for isolated Ampere trials and packed attention."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat.attention.fa2_train import packed_fa2
from nanochat.runtime_consistency import (
    RuntimeSignatureError,
    validate_runtime_signature,
)
from scripts.ampere_bench import check_execution, command, rank_candidates, summarize
from scripts.launch_text import main as launch
from scripts.training_cli import base_parser


def test_packed_backward_flag_reaches_extension(monkeypatch):
    captures = []

    def varlen(q, k, v, starts, ends, *args, **kwargs):
        captures.append((starts.tolist(), ends.tolist(), kwargs))
        return q

    monkeypatch.setitem(
        sys.modules, "flash_attn", SimpleNamespace(flash_attn_varlen_func=varlen)
    )
    x = torch.randn(1, 4, 2, 16)
    offsets = torch.tensor([0, 1, 4])
    packed_fa2(x, x, x, offsets, (-1, 0), deterministic=True)
    assert captures[0][0] == captures[0][1] == [0, 1, 4]
    assert captures[0][2]["deterministic"] and captures[0][2]["causal"]
    sig = {
        "compute_dtype": "bfloat16",
        "strict_fp32": False,
        "tf32_enabled": False,
        "fp8_recipe": None,
        "attention_backend": "fa2",
        "full_sequence_backend": None,
        "fa2_deterministic": True,
    }
    assert validate_runtime_signature(sig, world_size=1, label="BASE") == sig
    legacy = dict(sig, fa2_mode="chunked", fa2_chunk_size=64)
    with pytest.raises(RuntimeSignatureError, match="fa2_mode"):
        validate_runtime_signature(legacy, world_size=1, label="BASE")
    with pytest.raises(RuntimeSignatureError, match="bool"):
        validate_runtime_signature(
            dict(sig, fa2_deterministic="off"), world_size=1, label="BASE"
        )


def test_budget_and_architecture():
    opts = SimpleNamespace(
        tokens=8192,
        gpu="a800",
        backbone="dsa",
        backend="sdpa",
        prefetch=True,
        muon_chunk=0,
        data="data",
        warmup=5,
    )
    with pytest.raises(ValueError, match="divide"):
        command(opts, 32, 1024, 3, "ce", 20)
    with pytest.raises(ValueError, match="DSA"):
        command(opts, 32, 1024, 2, "graph", 20)
    with pytest.raises(ValueError, match="Unsupported optimization"):
        command(opts, 32, 1024, 2, "joint", 20)
    for batch in (1, 2, 4, 8):
        args = base_parser().parse_args(command(opts, 32, 1024, batch, "ce", 20)[4:])
        assert args.fim_rate == 0.1
        assert args.total_batch_size == 8192 and args.device_batch_size == batch
        assert args.attention == "dsa" and args.dsa_top_k == 128
        assert args.full_sequence_backend == "torch"
        assert args.fused_ce == "on" and args.cuda_graph == "off"


@pytest.mark.parametrize("gpu", ["a100", "a800"])
@pytest.mark.parametrize("backend", [None, "standard"])
def test_dsa_plan_matches_ampere_command(tmp_path, capsys, gpu, backend):
    flags = [] if backend is None else [f"--full-sequence-backend={backend}"]
    launch([gpu, "--plan", "--no-teacher", "--run-dir", str(tmp_path), "--base-microbatch=2", *flags])
    stages = json.loads(capsys.readouterr().out)["stages"]
    base = next(s for s in stages if s["mode"] == "base")
    assert base["args"].count(f"--full-sequence-backend={backend or 'torch'}") == 1
    assert not any(arg.startswith("--full-sequence-backend") for s in stages if s != base
                   for arg in s.get("args", []))
    options = SimpleNamespace(tokens=262144, gpu=gpu, backbone="dsa", backend="sdpa", prefetch=True,
                              muon_chunk=0, data="data", warmup=5, full_sequence_backend=backend)
    plan = base_parser().parse_args(base["args"])
    bench = base_parser().parse_args(command(options, 32, 2048, 2, "baseline", 20)[4:])
    for key in ("attention", "attention_backend", "full_sequence_backend", "dsa_top_k", "dsa_score_gap",
                "max_seq_len", "device_batch_size", "total_batch_size", "compute_dtype", "embedding_precision",
                "fim_rate", "ffn_activation", "cuda_graph", "fused_ce"):
        assert getattr(plan, key) == getattr(bench, key), key


def test_dsa_pair_changes_only_the_execution_policy():
    opts = SimpleNamespace(tokens=262144, gpu="a100", backbone="dsa", backend="sdpa", prefetch=True,
                           muon_chunk=0, data="data", warmup=5, case="dsa-full")
    baseline, full = [command(opts, 32, 2048, 2, case, 20) for case in ("baseline", "dsa-full")]
    assert "--full-sequence-backend=standard" in baseline
    baseline[baseline.index("--full-sequence-backend=standard")] = "--full-sequence-backend=torch"
    assert baseline == full
    report = dict(graph=False, fused_ce=False, compile_projection=False, compile_rmsnorm=False,
                  attention="sdpa", full_sequence_backend="torch", dsa_full_at_max_len=False)
    with pytest.raises(RuntimeError, match="limits"):
        check_execution(report, "dsa-full", "dsa", "sdpa", [])
    with pytest.raises(RuntimeError, match="policy"):
        check_execution(report, "baseline", "dsa", "sdpa", [], expected_dsa="standard")
    opts.full_sequence_backend = "standard"
    with pytest.raises(ValueError, match="owns both"):
        command(opts, 32, 2048, 2, "dsa-full", 20)


def test_effective_throughput_does_not_average_rates():
    events = [
        {
            "step_seconds": seconds,
            "valid_targets": valid,
            "nominal_tokens": 120,
            "loss_nats_sum": 123.0,
            "cuda_ms": 5.0,
            "fetch_ns": 10,
            "compile_s": 0.0,
            "graph_replays": 1,
            "graph_captures": 1,
            "graph_fallbacks": 0,
        }
        for seconds, valid in [(10, 10), (1, 100), (3, 60)]
    ]
    assert summarize(events, 1)["effective_tps"] == 40
    events[2]["graph_fallbacks"] = 1
    with pytest.raises(ValueError, match="fallback"):
        summarize(events, 1)


def test_autotune_rejects_oom_unstable_and_partial_candidates():
    row = {
        "safe": True,
        "length": 1024,
        "accumulation": 2,
        "cv": 1.0,
        "batch": 2,
        "effective_tps": 100,
    }
    bad = [
        dict(row, batch=4, cv=4.0),
        dict(row, batch=8, safe=False),
        dict(row, batch=1),
    ]
    assert rank_candidates(bad, [1024], 2) == {"1024": None}
    assert rank_candidates(bad + [row, row], [1024], 2)["1024"]["batch"] == 2
    assert (
        rank_candidates([row, dict(row, effective_tps=200)], [1024], 2)["1024"] is None
    )


def test_silent_fallback_is_rejected():
    report = {
        "graph": False,
        "fused_ce": False,
        "attention": "sdpa",
        "compile_projection": False,
        "compile_rmsnorm": False,
    }
    with pytest.raises(RuntimeError, match="fused_ce"):
        check_execution(report, "ce", "dsa", "sdpa", [])
    with pytest.raises(RuntimeError, match="Attention"):
        check_execution(report, "baseline", "gqa-4", "fa2", [])
