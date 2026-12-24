"""Deterministic controls and reporting gates for FP8 numerical validation."""

import json

import pytest
import torch

from nanochat.fp8 import tensorwise_scale_diagnostics
from nanochat.gpt import GPTConfig
from scripts.fp8_numerics import (
    eligible_shapes, error_stats, judge_case, load_thresholds, main, make_case,
)


def small_config() -> GPTConfig:
    return GPTConfig(
        sequence_len=16, vocab_size=128, n_layer=1, n_head=2,
        n_kv_head=2, n_embd=128, window_pattern="L", ffn_hidden_dim=256,
    )


def test_shape_inventory_uses_actual_model_modules_and_base_filter():
    shapes = eligible_shapes(small_config())
    names = {name for shape in shapes for name in shape["modules"]}
    assert "lm_head" in names
    assert "transformer.h.0.attn.c_q" in names
    assert "transformer.h.0.mlp.c_fc" in names
    assert "smear_gate" not in names
    assert all(shape["in_features"] % 16 == 0
               and shape["out_features"] % 16 == 0
               and min(shape["in_features"], shape["out_features"]) >= 128
               for shape in shapes)


def test_paired_cases_are_reproducible_and_cover_extremes():
    args = (16, 128, 128)
    for scenario in ("normal", "zero", "extreme", "outlier"):
        left = make_case(*args, scenario, seed=17, device=torch.device("cpu"))
        right = make_case(*args, scenario, seed=17, device=torch.device("cpu"))
        assert all(torch.equal(a, b) for a, b in zip(left, right))
        assert all(torch.isfinite(a).all() for a in left)
    assert torch.count_nonzero(make_case(*args, "zero", seed=17,
                                        device=torch.device("cpu"))[0]) == 0


def test_scale_diagnostics_does_not_mutate_input_or_training_graph():
    operand = torch.tensor([[0.0, 0.25], [1.0, -2.0]], requires_grad=True)
    before = operand.detach().clone()
    report = tensorwise_scale_diagnostics(operand, torch.float8_e4m3fn)
    assert torch.equal(operand.detach(), before)
    assert operand.grad is None
    assert report["elements"] == 4
    assert report["zero_count"] == 1
    assert report["input_nonfinite"] == 0
    assert report["scale_finite_positive"]
    invalid = tensorwise_scale_diagnostics(
        torch.tensor([float("nan")]), torch.float8_e4m3fn)
    assert invalid["input_nonfinite"] == 1
    assert invalid["scale"] is None


def test_error_stats_zero_reference_and_nonfinite_are_explicit():
    zero = torch.zeros(32)
    exact = error_stats(zero, zero)
    assert exact["nonfinite"] == 0
    assert exact["rms_relative"] == 0
    assert exact["cosine"] == 1
    invalid = error_stats(torch.tensor([float("nan")]), torch.tensor([0.0]))
    assert invalid["nonfinite"] == 1
    assert invalid["rms_relative"] is None


def test_thresholds_are_explicit_and_all_three_outputs_required(tmp_path):
    path = tmp_path / "limits.json"
    path.write_text(json.dumps({"version": 1, "max_rms_relative": {"forward": 0.1},
                                "min_cosine": {"forward": 0.99}}), encoding="utf-8")
    with pytest.raises(ValueError, match="forward, grad_input"):
        load_thresholds(path)
    limits = {"version": 1,
              "max_rms_relative": {name: 0.1 for name in
                                   ("forward", "grad_input", "grad_weight")},
              "min_cosine": {name: 0.9 for name in
                             ("forward", "grad_input", "grad_weight")}}
    path.write_text(json.dumps(limits), encoding="utf-8")
    assert load_thresholds(path) == limits


def test_judge_rejects_bad_fp8_even_when_only_one_output_exceeds_limit():
    good = {"nonfinite": 0, "rms_relative": 0.02, "cosine": 0.99}
    bad = {"nonfinite": 0, "rms_relative": 0.3, "cosine": 0.99}
    case = {"comparisons": {"fp8_eager": {
        "forward": good, "grad_input": bad, "grad_weight": good}},
        "scale_diagnostics": {}}
    limits = {"max_rms_relative": {name: 0.1 for name in
                                   ("forward", "grad_input", "grad_weight")},
              "min_cosine": {name: 0.9 for name in
                             ("forward", "grad_input", "grad_weight")}}
    assert any("grad_input" in failure for failure in judge_case(case, limits))


def test_cpu_control_report_cannot_claim_fp8_acceptance(tmp_path):
    model_path = tmp_path / "model.json"
    output_path = tmp_path / "report.json"
    model_path.write_text(json.dumps({"model_config": vars(small_config())}),
                          encoding="utf-8")
    assert main([
        "--model-config", str(model_path), "--output", str(output_path),
        "--device", "cpu", "--control-only", "--max-shapes", "1",
        "--scenarios", "normal,zero",
    ]) == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["status"] == "control_only"
    assert report["environment"]["fp32_matmul_precision"] == "highest"
    assert report["shape_count_measured"] == 1
    assert len(report["cases"]) == 2
    assert all("bf16" in case["comparisons"] for case in report["cases"])
    assert all("fp8_eager" not in case["comparisons"] for case in report["cases"])


@pytest.mark.parametrize("width,height,expected", [
    (128, 128, True), (144, 256, True), (112, 128, False),
    (128, 112, False), (129, 128, False), (128, 129, False),
])
def test_base_fp8_filter_boundaries(width, height, expected):
    from nanochat.gpu_profiles.fp8 import eligible_linear

    layer = torch.nn.Linear(width, height, device="meta")
    assert eligible_linear(layer, "lm_head") is expected
