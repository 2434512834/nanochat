import pytest

from nanochat.common import resolve_precision_policy
from nanochat.training_ops.precision_report import training_precision_report, validate_precision_report
from test_precision_policy import tiny_model


def test_training_precision_report_records_actual_cpu_policy():
    model = tiny_model()
    optimizer = model.setup_optimizer()
    policy = resolve_precision_policy("cpu", "float32")
    report = training_precision_report(policy, model, optimizer)
    assert report["precision_policy_version"] == 2
    assert report["compute_dtype"] == "float32"
    assert report["fp32_matmul_mode"] == "strict"
    assert report["fp8_enabled"] is False
    assert report["actual_linear_fp8_count"] == 0
    assert report["hardware_capability"] is None
    assert report["embedding_precision"] == model.config.embedding_precision
    validate_precision_report(report, report)
    with pytest.raises(ValueError, match="differs"):
        validate_precision_report({**report, "fp32_matmul_mode": "tf32"}, report)
