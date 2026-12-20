"""Fetch the pinned official checkpoint into a local directory.

This prepares genuine official weights. It does not claim numerical parity.
Run with the isolated reference Python environment from WSL.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from huggingface_hub import snapshot_download


REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "outputs" / "qwen4_official_parity"
DESTINATION = ARTIFACTS / "checkpoint"
INDEX = ARTIFACTS / "reference_metadata" / "model.safetensors.index.json"
EXPECTED = ARTIFACTS / "reference_metadata" / "expected_files.json"


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    if expected.get("revision") != REVISION:
        raise ValueError("Pinned expected-file manifest revision mismatch")
    declared = {entry["name"]: entry for entry in expected["shards"]}
    shard_names = sorted(set(index["weight_map"].values()))
    if set(shard_names) != set(declared):
        raise ValueError("Official index and expected-file manifest disagree")
    expected_data_bytes = int(index["metadata"]["total_size"])
    free_bytes = shutil.disk_usage(DESTINATION.parent).free
    report_path = ARTIFACTS / "checkpoint_download.json"
    report = {
        "repository": REPO,
        "revision": REVISION,
        "expected_shards": len(shard_names),
        "expected_tensor_data_bytes": expected_data_bytes,
        "free_bytes_before_download": free_bytes,
        "status": "UNVERIFIED",
        "shards": [],
        "attempts": [],
    }
    if free_bytes < expected_data_bytes * 2:
        report["reason"] = "Insufficient free disk for checkpoint plus download cache"
    else:
        for attempt in range(1, 6):
            try:
                snapshot_download(
                    repo_id=REPO,
                    revision=REVISION,
                    allow_patterns=["model-*.safetensors", "model.safetensors.index.json", "config.json"],
                    local_dir=DESTINATION,
                    max_workers=8,
                )
                break
            except Exception as exc:
                failure = {"attempt": attempt, "error": f"{type(exc).__name__}: {exc}"}
                report["attempts"].append(failure)
                report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(json.dumps(failure), flush=True)
                if attempt == 5:
                    report["reason"] = failure["error"]
                    break
                time.sleep(min(30 * attempt, 120))
        if "reason" not in report:
            missing = [name for name in shard_names if not (DESTINATION / name).is_file()]
            if missing:
                report["reason"] = f"Missing {len(missing)} official shards: {missing}"
            else:
                report["shards"] = [
                    {"name": name, "size_bytes": (DESTINATION / name).stat().st_size,
                     "sha256": digest_file(DESTINATION / name),
                     "expected_size_bytes": declared[name]["bytes"],
                     "expected_sha256": declared[name]["declared_sha256"]}
                    for name in shard_names
                ]
                if all(row["size_bytes"] == row["expected_size_bytes"] and
                       row["sha256"] == row["expected_sha256"] for row in report["shards"]):
                    report["status"] = "PASS"
                else:
                    report["status"] = "FAIL"
                    report["reason"] = "Official shard size/SHA256 mismatch"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "reason": report.get("reason"),
                      "verified_shards": len(report["shards"]), "report": str(report_path)}))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
