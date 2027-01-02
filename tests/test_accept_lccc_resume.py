"""Exact state comparison for the real-data resume acceptance runner."""

import json

import pytest
import torch

from scripts.accept_lccc_resume import compare_state, compare_values
from scripts.accept_lccc_resume_43m import _read_trace, _replay_training_policy


def test_resume_comparator_reports_tensor_difference_and_nested_path():
    left = {"model": [torch.tensor([1.0, 2.0])], "step": 4}
    right = {"model": [torch.tensor([1.0, 3.0])], "step": 4}
    paths, maximum, tensors = compare_values(left, right)
    assert paths == [".model[0]"]
    assert maximum == 1.0
    assert tensors == 1
    assert compare_values(left, left) == ([], 0.0, 1)


# Resume comparison and replay contracts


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


@pytest.mark.parametrize(("left", "right", "path"), [
    ({"rng": [0, 1]}, {"rng": [1, 0]}, "rng[0]"),
    ({"packed": ["first", "second"]}, {"packed": ["second", "first"]}, "packed[0]"),
    ({"optimizer": {"muon": torch.zeros(1)}}, {"optimizer": {"muon": torch.ones(1)}}, "optimizer.muon"),
    ({"weight": torch.zeros(1)}, {"weight": torch.ones(1)}, "weight"),
    ({}, {"extra": True}, "extra"),
])
def test_compare_rejects_changes_to_trajectory_fields(left, right, path):
    result = compare_state(left, right)
    assert not result["bitwise_equal"]
    assert path in {row["path"] for row in result["mismatches"]}


@pytest.mark.parametrize("mutation", ["missing_mask", "wrong_lr", "nonfinite_norm", "invalid_target_count"])
def test_trace_validates_live_batch_and_optimizer_observations(tmp_path, mutation):
    trace = tmp_path / "trace.jsonl"
    row = {"event": "update", "step": 1, "nominal_tokens": 4096, "valid_targets": 100,
           "loss_nats_sum": 400.0, "loss_per_target": 4.0, "lr_multiplier": .1, "learning_rates": [.01, .002],
           "batch": {key: "a" * 64 for key in ("input_sha256", "target_sha256", "document_id_sha256", "target_mask_sha256")},
           "packed_references_sha256": "b" * 64,
           "optimizer": {"statistics": {"clipped": True, "global_grad_norm": 1.1, "clip_coefficient": .9},
                         "groups": [{"kind": "adamw", "lr": .01}, {"kind": "muon", "lr": .002}]}}

    def write():
        trace.write_text('{"event": "runtime", "pid": 42}\n' + json.dumps(row) + "\n", encoding="utf-8")

    write()
    assert _read_trace(trace, range(1, 2))[2] == [row]
    if mutation == "missing_mask":
        del row["batch"]["target_mask_sha256"]
    elif mutation == "wrong_lr":
        row["learning_rates"][0] = .019
    elif mutation == "nonfinite_norm":
        row["optimizer"]["statistics"]["global_grad_norm"] = float("inf")
    else:
        row["valid_targets"] = 4097
    write()
    with pytest.raises(ValueError, match="Malformed committed update"):
        _read_trace(trace, range(1, 2))


def test_resume_policy_preserves_preflight_decisions_and_ignores_report_location():
    original = {"attention_backend": "sdpa", "attention_preflight": {
        "timestamp": "2026-12-29T12:00:00Z", "file": "rank0-original.json", "resolved_backend": "sdpa", "fallback_count": 0,
    }}
    restored = {**original, "attention_preflight": {**original["attention_preflight"],
                                                   "timestamp": "2026-12-29T12:05:00Z", "file": "rank0-restore.json"}}
    assert compare_state(_replay_training_policy(original), _replay_training_policy(restored))["bitwise_equal"]
    for key, value in (("resolved_backend", "fa2"), ("fallback_count", 1)):
        changed = {**restored, "attention_preflight": {**restored["attention_preflight"], key: value}}
        assert not compare_state(_replay_training_policy(original), _replay_training_policy(changed))["bitwise_equal"]
