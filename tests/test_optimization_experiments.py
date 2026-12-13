"""Candidate construction must record the exact shape trained and saved."""

from fractions import Fraction

import pytest
import torch

from scripts.optimization_experiments import (
    MAX_CANDIDATES, build_candidate, main, optimizer_storage_report,
    parse_candidate,
)


def candidate(**overrides):
    options = dict(depth=4, aspect_ratio=64, head_dim=64, vocab_size=256,
                   sequence_len=128, attention="gqa-2", window_pattern="SL",
                   ffn_ratio=Fraction(3, 1), ffn_align=128)
    options.update(overrides)
    return build_candidate(**options)


def test_candidate_records_actual_width_ffn_and_lr_multipliers():
    config, report = candidate(aspect_ratio=82, ffn_ratio=Fraction(5, 2))
    assert config.n_embd == 384  # requested 328, rounded to head_dim
    assert config.n_head == 6
    assert config.n_kv_head == 2
    assert config.ffn_hidden_dim == 1024
    assert report["model_config"]["ffn_hidden_dim"] == 1024
    assert report["parameters"]["total"] > 0
    assert report["kv_bytes_per_token"] > 0
    assert "1024x384" in report["optimizer_lr_multipliers"]["muon_by_matrix_shape"]
    assert "D_REF / target_tokens" in report["optimizer_schedule_manifest"]["base_weight_decay_rule"]
    assert "model seed and exact training data order" in report["optimizer_schedule_manifest"]["required_for_fair_comparison"]


def test_gqa_rejects_nondivisible_query_heads():
    with pytest.raises(ValueError, match="KV heads to divide"):
        candidate(aspect_ratio=70, attention="gqa-2")


def test_candidate_input_and_rope_head_validation():
    assert parse_candidate("4:64:128") == (4, 64, 128)
    with pytest.raises(ValueError, match="positive"):
        parse_candidate("4:0:128")
    with pytest.raises(ValueError, match="even"):
        candidate(head_dim=63)


def test_candidate_count_is_bounded_before_model_construction(tmp_path, capsys):
    args = ["--depth", "4", "--aspect-ratio", "64", "--head-dim", "64",
            "--vocab-size", "256", "--sequence-len", "128",
            "--output", str(tmp_path / "report.json")]
    args += [item for _ in range(MAX_CANDIDATES) for item in ("--candidate", "4:64:64")]
    with pytest.raises(SystemExit):
        main(args)
    assert "at most" in capsys.readouterr().err
    assert not (tmp_path / "report.json").exists()


def test_optimizer_storage_reports_initialized_state_dtype():
    parameter = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    optimizer = torch.optim.Adam([parameter], lr=0.01)
    parameter.sum().backward()
    optimizer.step()
    report = optimizer_storage_report(optimizer)
    assert report["parameter_bytes"] == 8
    assert report["optimizer_state_bytes"] >= 16
    assert report["groups"][0]["state_dtype_bytes"]["torch.float32"] >= 16

