"""Preflight genuine pinned Qwen4 shards before any same-weight numerical comparison.

Fetches only config/index and pinned Hugging Face API metadata. It never downloads shards.
A PASS here means provenance and local resource readiness only, never logits or
gradient parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import urllib.request
from pathlib import Path

MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
CHUNK = 8 * 1024 * 1024


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            sha.update(block)
    return sha.hexdigest()


def _read_bytes(name: str) -> bytes:
    with urllib.request.urlopen(BASE + name, timeout=45) as response:
        if response.headers.get("X-Repo-Commit") not in (None, REVISION):
            raise ValueError(f"{name}: unexpected repository revision")
        return response.read(8 * 1024 * 1024 + 1)


def fetch_manifest(output: Path) -> dict:
    config_data = _read_bytes("config.json")
    index_data = _read_bytes("model.safetensors.index.json")
    if len(config_data) > 8 * 1024 * 1024 or len(index_data) > 8 * 1024 * 1024:
        raise ValueError("Metadata exceeds bounded fetch")
    config = json.loads(config_data)
    index = json.loads(index_data)
    if config.get("text_config", {}).get("model_type") != "qwen4_moe_text":
        raise ValueError("Unexpected text model type")
    names = sorted(set(index["weight_map"].values()))
    from huggingface_hub import HfApi
    info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise ValueError("Pinned Hugging Face API revision mismatch")
    siblings = {item.rfilename: item for item in info.siblings}
    shards = []
    for name in names:
        item = siblings.get(name)
        if item is None or item.lfs is None or item.size != item.lfs.size:
            raise ValueError(f"{name}: missing official LFS metadata")
        declared_sha256 = item.lfs.sha256.lower()
        if not SHA256.fullmatch(declared_sha256):
            raise ValueError(f"{name}: invalid official LFS SHA256")
        shards.append({"name": name, "bytes": item.size,
                       "declared_sha256": declared_sha256, "revision": info.sha})
    total = sum(row["bytes"] for row in shards)
    result = {
        "kind": "qwen4_official_expected_files_v1", "model": MODEL, "revision": REVISION,
        "metadata": {
            "config.json": {"bytes": len(config_data), "sha256": hashlib.sha256(config_data).hexdigest()},
            "model.safetensors.index.json": {"bytes": len(index_data),
                                            "sha256": hashlib.sha256(index_data).hexdigest()},
        },
        "shards": shards, "declared_shard_bytes": total,
        "index_total_size": index.get("metadata", {}).get("total_size"),
        "checksum_source": "Pinned Hugging Face API LFS SHA256; local full-file SHA256 checked in preflight",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _header_check(path: Path, keys: set[str]) -> tuple[bool, str]:
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            return False, "truncated header length"
        size = struct.unpack("<Q", prefix)[0]
        if size > 32_000_000:
            return False, "oversized header"
        data = stream.read(size)
        if len(data) != size:
            return False, "truncated header"
    try:
        header = json.loads(data)
    except ValueError:
        return False, "invalid header JSON"
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    if set(tensors) != keys:
        return False, "header/index key mismatch"
    data_size = path.stat().st_size - 8 - size
    ranges = []
    for name, value in tensors.items():
        offsets = value.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                not all(isinstance(x, int) for x in offsets) or
                not 0 <= offsets[0] < offsets[1] <= data_size):
            return False, f"{name}: invalid data offsets"
        ranges.append((offsets[0], offsets[1]))
    ranges.sort()
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
        return False, "overlapping tensor offsets"
    return True, "PASS"


def _mem_available() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def preflight(checkpoint: Path, expected_path: Path, mapping_manifest: Path,
              mapping_report: Path, output: Path) -> dict:
    missing = []
    conflicts = []
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    if (expected.get("kind") != "qwen4_official_expected_files_v1" or
            expected.get("model") != MODEL or expected.get("revision") != REVISION):
        conflicts.append("expected manifest model/revision mismatch")
    config_path = checkpoint / "config.json"
    index_path = checkpoint / "model.safetensors.index.json"
    for name, path in (("config.json", config_path), ("model.safetensors.index.json", index_path)):
        row = expected.get("metadata", {}).get(name, {})
        if not path.is_file():
            missing.append(f"{name}: pinned metadata file missing")
        elif path.stat().st_size != row.get("bytes") or digest(path) != row.get("sha256"):
            conflicts.append(f"{name}: pinned metadata SHA256/size mismatch")
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {"weight_map": {}, "metadata": {}}
    names = sorted(set(index.get("weight_map", {}).values()))
    declared = {row["name"]: row for row in expected.get("shards", [])}
    if index_path.is_file() and (set(names) != set(declared) or len(names) != 33):
        conflicts.append("weight index and expected shard set disagree")
    if index_path.is_file() and index.get("metadata", {}).get("total_size") != expected.get("index_total_size"):
        conflicts.append("index total_size differs from expected manifest")
    shard_results = []
    for name, row in sorted(declared.items()):
        path = checkpoint / name
        record = {"name": name, "expected_bytes": row.get("bytes"), "present": path.is_file()}
        if not path.is_file():
            record["status"] = "MISSING"
            missing.append(f"{name}: full shard missing")
        elif path.stat().st_size != row.get("bytes"):
            record.update(status="INCOMPLETE", actual_bytes=path.stat().st_size)
            missing.append(f"{name}: full shard size incomplete")
        elif not SHA256.fullmatch(str(row.get("declared_sha256", ""))):
            record["status"] = "NO_DECLARED_SHA256"
            conflicts.append(f"{name}: expected SHA256 unavailable")
        else:
            record["actual_sha256"] = digest(path)
            if record["actual_sha256"] != row["declared_sha256"]:
                record["status"] = "FAIL"
                conflicts.append(f"{name}: complete shard SHA256 conflict")
            elif not index_path.is_file():
                record["status"] = "HEADER_UNVERIFIED"
                missing.append(f"{name}: pinned index unavailable for header check")
            else:
                keys = {key for key, shard in index["weight_map"].items() if shard == name}
                header_ok, reason = _header_check(path, keys)
                record["status"] = "PASS" if header_ok else "FAIL"
                record["header"] = reason
                if not header_ok:
                    conflicts.append(f"{name}: complete shard header/index conflict")
        shard_results.append(record)
    mapping = json.loads(mapping_report.read_text(encoding="utf-8")) if mapping_report.is_file() else {}
    if (mapping.get("structural_key_coverage") != "PASS" or
            mapping.get("header_index_check") != "PASS" or
            mapping.get("checks", {}).get("shape") != "PASS" or
            mapping.get("checks", {}).get("dtype") != "PASS" or
            not mapping_manifest.is_file()):
        missing.append("strict mapping manifest/shape/dtype preflight unavailable")
    manifest_sha = digest(mapping_manifest) if mapping_manifest.is_file() else None
    declared_total = expected.get("declared_shard_bytes", 0)
    available_memory = _mem_available()
    # Strict lower bounds, not measured peak use.
    forward_bf16_floor = 2 * declared_total
    backward_bf16_floor = 4 * declared_total
    in_memory = available_memory is not None and available_memory >= forward_bf16_floor
    if not in_memory:
        missing.append("RAM below two-model BF16 lower bound; verified streaming/offload runner required")
    verified_all = len(shard_results) == 33 and all(row["status"] == "PASS" for row in shard_results)
    checkpoint_hash = None
    if verified_all:
        aggregate = hashlib.sha256()
        for row in sorted(shard_results, key=lambda item: item["name"]):
            aggregate.update(row["name"].encode("utf-8") + bytes((0,)) +
                             row["actual_sha256"].encode("ascii") + bytes((10,)))
        checkpoint_hash = aggregate.hexdigest()
    status = "FAIL" if conflicts else ("UNVERIFIED" if missing else "PASS")
    result = {
        "kind": "qwen4_real_weight_preflight_v1", "status": status,
        "model": MODEL, "revision": REVISION,
        "checkpoint_dir": str(checkpoint.resolve()), "expected_manifest_sha256": digest(expected_path),
        "mapping_manifest_sha256": manifest_sha, "checkpoint_sha256": checkpoint_hash,
        "shards": shard_results, "verified_shards": sum(row["status"] == "PASS" for row in shard_results),
        "expected_shards": len(declared), "expected_bytes": declared_total,
        "shard_verification": "PASS" if verified_all else ("FAIL" if conflicts else "UNVERIFIED"),
        "resource_status": "PASS" if in_memory else "UNVERIFIED",
        "checkpoint_sha256_scheme": "SHA256 of sorted shard name + NUL + lowercase full-file SHA256 hex + LF",
        "memory": {"available_bytes": available_memory, "bf16_two_models_floor_bytes": forward_bf16_floor,
                   "bf16_two_models_and_gradients_floor_bytes": backward_bf16_floor,
                   "in_memory_forward_possible": in_memory,
                   "note": "These are strict lower bounds, not measured peak use."},
        "free_disk_bytes": shutil.disk_usage(checkpoint if checkpoint.exists() else checkpoint.parent).free,
        "numeric_comparisons": "UNVERIFIED", "missing": missing, "conflicts": conflicts,
        "errors": conflicts + missing,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-expected", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--mapping-manifest", type=Path)
    parser.add_argument("--mapping-report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.fetch_expected:
        result = fetch_manifest(args.fetch_expected)
        print(json.dumps({"status": "EXPECTED_METADATA_FETCHED", "shards": len(result["shards"]),
                          "bytes": result["declared_shard_bytes"]}))
        return 0
    if not all((args.checkpoint_dir, args.expected, args.mapping_manifest, args.mapping_report, args.output)):
        parser.error("preflight requires --checkpoint-dir, --expected, --mapping-manifest, --mapping-report, --output")
    result = preflight(args.checkpoint_dir, args.expected, args.mapping_manifest,
                       args.mapping_report, args.output)
    print(json.dumps({"status": result["status"], "verified_shards": result["verified_shards"],
                      "errors": result["errors"], "output": str(args.output)}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())









