"""Aggregate Qwen4 official same-weight numerical parity evidence.

Run in WSL with Python >=3.11 and a Qwen4-capable Transformers build.
This command does not perform the numerical comparisons. Missing evidence stays
UNVERIFIED, and a PASS report must include official same-weight provenance.
"""
from __future__ import annotations

import importlib
import json
import sys
import argparse
import hashlib
import re
from pathlib import Path

REFERENCE = {
    "checkpoint_config": "https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json",
    "model_source": "https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py",
    "required_transformers": "5.26.0",
}
CHECKPOINT_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
TRANSFORMERS_COMMIT = "29794f6f32e02c53c7ef47e0435fe51e5dd569cb"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
TOLERANCES_FP32 = {
    "module_hidden_logits": {"atol": 1e-5, "rtol": 1e-4},
    "loss": {"atol": 1e-5, "rtol": 1e-4},
    "gradient": {"atol": 1e-4, "rtol": 1e-3},
    "local_decode": {"atol": 2e-5, "rtol": 2e-4},
}
TOLERANCES_BF16 = {
    "module_hidden_logits": {"atol": 5e-3, "rtol": 1e-2},
    "loss": {"atol": 5e-3, "rtol": 1e-2},
    "gradient": {"atol": 2e-2, "rtol": 5e-2},
}
# An official forward comparison needs an explicit, shape-checked mapping for
# every trainable tensor. The first two are direct; the remaining groups need
# format conversion and/or formula review before weight transfer is valid.
MAPPING_CHECKLIST = {
    "token_embedding": "direct mapping; not yet exercised against official runtime",
    "lm_head": "direct mapping; not yet exercised against official runtime",
    "hyper_connections": "map grouped zero-centered RMSNorm and low-rank read/write gates",
    "gdn": "map fused QKV/Z/B/A projections, convolution and recurrent state",
    "qsa": "map query/key/value, indexer, output gate and normalization",
    "moe": "map packed routed experts, router and shared expert gate",
    "ple": "map hashed n-gram table, stream gates and convolution",
    "mtp": "map auxiliary prediction layer separately from main LM graph",
}
GATE_FILES = {
    "qwen4_weight_mapping_gate": "weight_mapping.json",
    "qwen4_layer_parity_gate": "layer_parity.json",
    "qwen4_logits_parity_gate": "logits_parity.json",
    "qwen4_loss_parity_gate": "loss_parity.json",
    "qwen4_gradient_parity_gate": "gradient_parity.json",
    "qwen4_qsa_training_gate": "qsa_training_report.json",
}
ARTIFACTS = Path(__file__).resolve().parents[1] / "outputs" / "qwen4_official_parity"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assess_gate(name, path, *, expected_checkpoint_sha256=""):
    if not path.is_file():
        return {"status": "UNVERIFIED", "reason": "evidence file missing"}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {"status": "UNVERIFIED", "reason": f"invalid evidence JSON: {error}"}
    if not isinstance(report, dict) or report.get("gate") != name:
        return {"status": "UNVERIFIED", "reason": "gate name or report format mismatch"}
    status = report.get("status")
    if status not in ("PASS", "FAIL", "UNVERIFIED"):
        return {"status": "UNVERIFIED", "reason": "invalid or missing status"}
    if status == "PASS":
        proof = report.get("official_same_weight_proof")
        required = ("checkpoint_revision", "checkpoint_sha256", "transformers_commit",
                    "compared_tensor_count", "all_required_checks_passed")
        if (not isinstance(proof, dict) or any(not proof.get(key) for key in required)
                or proof.get("checkpoint_revision") != CHECKPOINT_REVISION
                or proof.get("transformers_commit") != TRANSFORMERS_COMMIT
                or not SHA256.fullmatch(str(proof.get("checkpoint_sha256", "")))
                or proof.get("checkpoint_sha256") != expected_checkpoint_sha256
                or proof.get("all_required_checks_passed") is not True
                or type(proof.get("compared_tensor_count")) is not int
                or proof["compared_tensor_count"] < 1):
            return {"status": "UNVERIFIED", "reason": "PASS lacks official same-weight proof"}
        if name == "qwen4_weight_mapping_gate":
            checks = report.get("checks", {})
            problems = report.get("problems", {})
            lists = ("missing_sources", "unexpected_sources", "missing_targets",
                     "unexpected_targets", "duplicate_sources", "fanout_errors")
            if (not isinstance(checks, dict) or
                    any(checks.get(key) != "PASS" for key in ("shape", "dtype", "value")) or
                    not isinstance(problems, dict) or
                    any(problems.get(key) != [] for key in lists) or
                    report.get("counts", {}).get("official_text_keys") != 1102 or
                    report.get("counts", {}).get("mapped_target_keys") != 31602):
                return {"status": "UNVERIFIED", "reason": "PASS lacks complete strict mapping checks"}
        elif name == "qwen4_qsa_training_gate":
            if (report.get("official_qwen4_objective_status") != "VERIFIED" or
                    report.get("index_selection_parity") != "PASS" or
                    report.get("training_gradient_parity") != "PASS"):
                return {"status": "UNVERIFIED", "reason": "PASS lacks Qwen4 training objective and gradient evidence"}
        else:
            comparisons = report.get("comparisons")
            required_fields = ("shape", "dtype", "max_abs_error", "mean_abs_error",
                               "max_relative_error", "nan_count", "inf_count", "within_tolerance",
                               "precision")
            if (not isinstance(comparisons, list) or not comparisons or
                    any(not isinstance(row, dict) or any(key not in row for key in required_fields)
                        or row["within_tolerance"] is not True for row in comparisons) or
                    {row["precision"] for row in comparisons} != {"fp32", "bf16"} or
                    any(report.get(precision, {}).get("status") != "PASS"
                        for precision in ("fp32", "bf16"))):
                return {"status": "UNVERIFIED", "reason": "PASS lacks per-tensor numerical comparison evidence"}
    return {"status": status, "reason": report.get("reason") or report.get("blockers"),
            "evidence": path.name, "evidence_sha256": sha256_file(path)}


def inspect_runtime():
    try:
        transformers = importlib.import_module("transformers")
        qwen = importlib.import_module("transformers.models.qwen4_moe.modeling_qwen4_moe")
        config = importlib.import_module("transformers.models.qwen4_moe.configuration_qwen4_moe")
        getattr(qwen, "Qwen4MoeTextModel")
        getattr(config, "Qwen4MoeTextConfig")
    except (ImportError, AttributeError, OSError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return transformers.__version__, None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate official same-weight Qwen4 evidence")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args(argv)
    artifacts = args.artifacts.resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    version, error = inspect_runtime()
    preflight_path = artifacts / "real_weight_preflight.json"
    try:
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
        preflight_checkpoint_sha256 = preflight.get("checkpoint_sha256") or ""
    except (OSError, ValueError):
        preflight = {"status": "UNVERIFIED"}
        preflight_checkpoint_sha256 = ""
    gates = {name: assess_gate(name, artifacts / filename,
                               expected_checkpoint_sha256=preflight_checkpoint_sha256)
             for name, filename in GATE_FILES.items()}
    environment_path = artifacts / "reference_environment.json"
    if environment_path.is_file():
        try:
            reference_environment = json.loads(environment_path.read_text(encoding="utf-8"))
            environment_status = reference_environment.get("status", "UNVERIFIED")
            if environment_status not in ("PASS", "FAIL", "UNVERIFIED"):
                environment_status = "UNVERIFIED"
        except (OSError, ValueError):
            environment_status = "UNVERIFIED"
    else:
        environment_status = "UNVERIFIED"
    if environment_status == "PASS" and all(item["status"] == "PASS" for item in gates.values()):
        overall = "PASS"
    elif environment_status == "FAIL" or any(item["status"] == "FAIL" for item in gates.values()):
        overall = "FAIL"
    else:
        overall = "UNVERIFIED"
    unmet = ([f"reference environment: {environment_status}"] if environment_status != "PASS" else [])
    unmet.extend(f"{name}: {item['status']}" for name, item in gates.items()
                 if item["status"] != "PASS")
    result = {
        "status": overall,
        "reference": REFERENCE,
        "aggregator_runtime": {"python": sys.version.split()[0], "transformers": version, "error": error},
        "predeclared_fp32_tolerances": TOLERANCES_FP32,
        "predeclared_bf16_tolerances": TOLERANCES_BF16,
        "mapping_checklist": MAPPING_CHECKLIST,
        "reference_environment_status": environment_status,
        "real_weight_preflight_status": preflight.get("status", "UNVERIFIED"),
        "verified_checkpoint_sha256": preflight_checkpoint_sha256 or None,
        "gates": gates,
        "unmet": unmet,
        "local_path_gate": "Run: .venv/bin/python -m pytest tests/test_qwen4_local_path_gate.py -q -s",
    }
    output = artifacts / "gate_summary.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if overall == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())


