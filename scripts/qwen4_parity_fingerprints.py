"""Write SHA256 fingerprints for the Qwen4 parity evidence and local sources.

The manifest deliberately excludes itself, the reference virtual environment,
and full checkpoint shards. A full checkpoint is hashed by the numerical
runner when supplied; partial shard headers are labelled as partial evidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "qwen4_official_parity"
DYNAMIC_DOWNLOAD_FILES = {"checkpoint_download.json", "checkpoint_download.log",
                          "checkpoint_download_attempt2.log", "checkpoint_range_download.log",
                          "checkpoint_range_download_priority.log", "checkpoint_range_download_priority2.log"}
SOURCE_FILES = (
    "docs/qwen4_text_graph_alignment.md",
    "docs/qwen4_official_numerical_parity.md",
    "docs/qwen4_text_gap_verified.md",
    "docs/qwen4_local_int8_architecture.md",
    "nanochat/gpt.py",
    "nanochat/attention/qsa.py",
    "nanochat/attention/gdn.py",
    "nanochat/residual.py",
    "nanochat/ngram_embedding.py",
    "scripts/qwen4_official_parity_gate.py",
    "scripts/qwen4_weight_mapping_gate.py",
    "scripts/qwen4_qsa_training_audit.py",
    "scripts/qwen4_local_quant_conversion_probe.py",
    "scripts/qwen4_local_quant_streamgate_probe.py",
    "scripts/qwen4_local_int8_architecture_gate.py",
    "scripts/qwen4_official_streamgate_range_probe.py",
    "scripts/qwen4_tokenizer_id_gate.py",
    "scripts/qwen4_download_official_ranges.py",
    "scripts/qwen4_parity_fingerprints.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    candidates = {ROOT / name for name in SOURCE_FILES}
    candidates.update(path for path in OUTPUT.iterdir() if path.is_file()
                      and path.name != "file_fingerprints.json"
                      and path.name not in DYNAMIC_DOWNLOAD_FILES)
    metadata = OUTPUT / "reference_metadata"
    if metadata.is_dir():
        candidates.update(path for path in metadata.rglob("*") if path.is_file())
    files = []
    for path in sorted(candidates):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        files.append({"path": relative, "size_bytes": path.stat().st_size,
                      "sha256": sha256_file(path),
                      "evidence_scope": "partial_shard_header" if path.name.endswith(".header.bin")
                      else "local_or_metadata_artifact"})
    result = {
        "algorithm": "SHA256",
        "note": "No full official checkpoint shard or changing download-progress file is fingerprinted here.",
        "files": files,
    }
    destination = OUTPUT / "file_fingerprints.json"
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(files)} SHA256 fingerprints to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
