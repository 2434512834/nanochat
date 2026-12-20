"""Create explicit UNVERIFIED numerical evidence files for unrun Qwen4 gates.

This scaffolds report schemas only. It never executes reference or local models,
never fills comparison errors with zero, and never marks a numerical gate PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
GATES = {
    "layer_parity.json": "qwen4_layer_parity_gate",
    "logits_parity.json": "qwen4_logits_parity_gate",
    "loss_parity.json": "qwen4_loss_parity_gate",
    "gradient_parity.json": "qwen4_gradient_parity_gate",
}
THRESHOLDS = {
    "fp32": {"hidden_and_logits": {"atol": 1e-5, "rtol": 1e-4},
             "loss": {"atol": 1e-5, "rtol": 1e-4},
             "gradient": {"atol": 1e-4, "rtol": 1e-3}},
    "bf16": {"hidden_and_logits": {"atol": 5e-3, "rtol": 1e-2},
             "loss": {"atol": 5e-3, "rtol": 1e-2},
             "gradient": {"atol": 2e-2, "rtol": 5e-2}},
}


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(part)
    return sha.hexdigest()


def write_reports(artifacts: Path) -> list[Path]:
    artifacts.mkdir(parents=True, exist_ok=True)
    preflight = artifacts / "real_weight_preflight.json"
    try:
        ready = json.loads(preflight.read_text(encoding="utf-8")) if preflight.is_file() else {}
    except ValueError:
        ready = {}
    blockers = []
    if ready.get("status") != "PASS":
        blockers.append("complete pinned official checkpoint SHA256 and resource preflight did not pass")
    blockers.extend([
        "official and local models have not been loaded from identical mapped real weights",
        "layer/logits/loss/gradient FP32 and BF16 comparisons have not run",
        "prefill, chunked prefill and token decode have not been compared to official same-weight output",
    ])
    outputs = []
    for filename, gate in GATES.items():
        path = artifacts / filename
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("status") != "UNVERIFIED":
                raise ValueError(f"Refusing to overwrite measured evidence: {path}")
        report = {
            "gate": gate, "status": "UNVERIFIED",
            "model": "Qwen/Qwen4-35B-A3B", "revision": REVISION,
            "checkpoint_preflight_sha256": _sha256(preflight),
            "checkpoint_sha256": ready.get("checkpoint_sha256"),
            "mapping_manifest_sha256": _sha256(artifacts / "weight_mapping_manifest.jsonl"),
            "input_ids_sha256": None, "labels_sha256": None,
            "comparison_model": "same genuine official weights required; not yet loaded",
            "predeclared_tolerances": THRESHOLDS,
            "fp32": {"status": "UNVERIFIED", "comparisons": []},
            "bf16": {"status": "UNVERIFIED", "comparisons": []},
            "comparisons": [],
            "first_differing_layer": None,
            "prefill": "UNVERIFIED", "chunked_prefill": "UNVERIFIED",
            "token_decode": "UNVERIFIED",
            "blockers": blockers,
        }
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        outputs.append(path)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path,
                        default=Path("outputs/qwen4_official_parity"))
    args = parser.parse_args()
    outputs = write_reports(args.artifacts)
    print(json.dumps({"status": "UNVERIFIED", "reports": [str(path) for path in outputs]}))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


