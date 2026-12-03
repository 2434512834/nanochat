import json

import pytest

from nanochat.eval_artifacts import (
    checkpoint_report_filename,
    create_report_attestation,
    report_identity_fields,
    verify_report_attestation,
)


def test_evaluation_attestation_rejects_changed_report(tmp_path):
    reference = {"source": "sft", "model_tag": "acceptance", "step": 5}
    report = report_identity_fields(
        {"resolved_checkpoint": reference},
        seed=42,
        suite_config={"tasks": ["GSM8K"]},
        inference_config={"temperature": 0.0},
    )
    assert checkpoint_report_filename("chat_eval", reference) == "chat_eval_sft_acceptance_5.json"
    report_path = tmp_path / "evaluation.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    attestation = create_report_attestation(report_path)
    assert attestation["resolved_checkpoint"] == reference
    verify_report_attestation(report_path, attestation)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="attestation mismatch"):
        verify_report_attestation(report_path, attestation)
