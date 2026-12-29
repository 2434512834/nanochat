"""Acceptance evidence must reject incomplete and corrupt model or optimizer state."""

import pytest
import torch

from scripts.accept_lccc_resume import compare_state, compare_values
from scripts.accept_lccc_resume_43m import _read_trace


def test_report_has_exact_paths_for_missing_shape_and_dtype():
    left = {"weights": torch.ones(2), "optimizer": {"muon": {"momentum": torch.zeros(1)},
                                                   "adam": {"variance": torch.zeros(1)}}}
    right = {"weights": torch.ones(3), "optimizer": {"muon": {"momentum": torch.zeros(1).half()},
                                                    "other": torch.zeros(1)}}
    report = compare_state(left, right)
    assert not report["bitwise_equal"]
    assert report["finite"]
    assert report["relative_l2_error"] is None and report["max_abs_error"] is None
    assert {item["path"] for item in report["mismatches"]} == {
        "weights", "optimizer.muon.momentum", "optimizer.adam", "optimizer.other",
    }


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_tensor_and_scalar_fail_even_when_both_sides_match(value):
    tree = {"tensor": torch.tensor([value]), "number": value}
    report = compare_state(tree, tree)
    assert not report["bitwise_equal"] and not report["finite"]
    assert {item["path"] for item in report["mismatches"]} == {"tensor", "number"}
    assert report["relative_l2_error"] is None and report["max_abs_error"] is None
    assert compare_values(tree, tree)[2] == 1


def test_zero_reference_never_hides_a_nonzero_candidate():
    result = compare_state(torch.zeros(2, dtype=torch.bfloat16), torch.ones(2, dtype=torch.bfloat16))
    assert not result["bitwise_equal"]
    assert result["relative_l2_error"] is None and result["max_abs_error"] == 1
    exact = compare_state(torch.zeros(2, dtype=torch.bfloat16), torch.zeros(2, dtype=torch.bfloat16))
    assert exact["bitwise_equal"] and exact["relative_l2_error"] == 0


def test_same_numeric_value_different_tensor_bits_are_not_exact():
    assert not compare_state(torch.tensor(-0.0), torch.tensor(0.0))["bitwise_equal"]
    assert not compare_state({"counter": torch.tensor([2**62])},
                             {"counter": torch.tensor([2**62 + 1])})["bitwise_equal"]


def test_trace_rejects_missing_repeated_update_and_missing_runtime(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"event": "runtime"}\n{"event": "update", "step": 2}\n'
                     '{"event": "update", "step": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing, repeated or unordered"):
        _read_trace(trace, range(2, 4))
    trace.write_text('{"event": "update", "step": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Interpreter verification"):
        _read_trace(trace, range(2, 3))
