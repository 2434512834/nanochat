"""Offline contracts for isolated Ampere trials and packed attention."""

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
        "fa2_mode": "full",
        "fa2_chunk_size": 256,
        "full_sequence_backend": None,
        "fa2_deterministic": True,
    }
    assert validate_runtime_signature(sig, world_size=1, label="BASE") == sig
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
        assert args.independent_documents and args.fim_rate == 0.1
        assert args.total_batch_size == 8192 and args.device_batch_size == batch
        assert args.attention == "dsa" and args.dsa_top_k == 128
        assert args.fused_ce == "on" and args.cuda_graph == "off"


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
