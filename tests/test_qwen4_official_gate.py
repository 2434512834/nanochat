"""Official parity aggregation must never promote absent evidence to PASS."""

import json

from scripts.qwen4_official_parity_gate import assess_gate


def test_missing_official_evidence_is_unverified(tmp_path):
    result = assess_gate("qwen4_logits_parity_gate", tmp_path / "logits_parity.json")
    assert result["status"] == "UNVERIFIED"


def test_claimed_pass_without_same_weight_proof_is_unverified(tmp_path):
    path = tmp_path / "logits_parity.json"
    path.write_text(json.dumps({"gate": "qwen4_logits_parity_gate", "status": "PASS"}),
                    encoding="utf-8")
    result = assess_gate("qwen4_logits_parity_gate", path)
    assert result["status"] == "UNVERIFIED"


def test_claimed_pass_cannot_use_unverified_checkpoint_digest(tmp_path):
    path = tmp_path / "logits_parity.json"
    path.write_text(json.dumps({
        "gate": "qwen4_logits_parity_gate", "status": "PASS",
        "official_same_weight_proof": {
            "checkpoint_revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
            "checkpoint_sha256": "a" * 64,
            "transformers_commit": "29794f6f32e02c53c7ef47e0435fe51e5dd569cb",
            "compared_tensor_count": 1,
            "all_required_checks_passed": True,
        },
    }), encoding="utf-8")
    assert assess_gate("qwen4_logits_parity_gate", path)["status"] == "UNVERIFIED"

