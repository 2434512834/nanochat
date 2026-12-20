"""Evidence-safety checks for the official Qwen4 checkpoint preflight."""
import hashlib
import json
import struct

import pytest

from scripts.qwen4_numeric_report_scaffold import write_reports
from scripts.qwen4_real_weight_preflight import _header_check, preflight, MODEL, REVISION


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _tiny_shard(path, key="x"):
    header = {key: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    payload = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(payload)) + payload + b"\0" * 4)


def _fixture(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = checkpoint / "config.json"
    index = checkpoint / "model.safetensors.index.json"
    _write_json(config, {"text_config": {"model_type": "qwen4_moe_text"}})
    weight_map = {}
    shard_rows = []
    for number in range(1, 34):
        name = f"model-{number:05d}-of-00033.safetensors"
        key = f"x{number}"
        shard = checkpoint / name
        _tiny_shard(shard, key)
        weight_map[key] = name
        shard_rows.append({"name": name, "bytes": shard.stat().st_size,
                           "declared_sha256": hashlib.sha256(shard.read_bytes()).hexdigest()})
    _write_json(index, {"metadata": {"total_size": 33 * 4}, "weight_map": weight_map})
    expected = {
        "kind": "qwen4_official_expected_files_v1", "model": MODEL, "revision": REVISION,
        "metadata": {name: {"bytes": path.stat().st_size,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                     for name, path in ((config.name, config), (index.name, index))},
        "shards": shard_rows,
        "declared_shard_bytes": sum(row["bytes"] for row in shard_rows),
        "index_total_size": 33 * 4,
    }
    expected_path = tmp_path / "expected.json"
    _write_json(expected_path, expected)
    mapping_report = tmp_path / "mapping.json"
    _write_json(mapping_report, {"structural_key_coverage": "PASS",
                                 "header_index_check": "PASS",
                                 "checks": {"shape": "PASS", "dtype": "PASS"}})
    mapping_manifest = tmp_path / "mapping.jsonl"
    mapping_manifest.write_text("{}\n", encoding="utf-8")
    return checkpoint, expected_path, mapping_manifest, mapping_report, expected


def _run_fixture(tmp_path, fixture):
    checkpoint, expected_path, mapping_manifest, mapping_report, _ = fixture
    return preflight(checkpoint, expected_path, mapping_manifest, mapping_report,
                     tmp_path / "preflight.json")


def test_header_checks_keys_and_offsets(tmp_path):
    shard = tmp_path / "model.safetensors"
    _tiny_shard(shard)
    assert _header_check(shard, {"x"}) == (True, "PASS")
    assert _header_check(shard, {"y"})[0] is False
    bad_header = {"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 100]}}
    payload = json.dumps(bad_header).encode("utf-8")
    shard.write_bytes(struct.pack("<Q", len(payload)) + payload + b"\0" * 4)
    assert _header_check(shard, {"x"})[0] is False


def test_preflight_rejects_complete_same_size_wrong_sha(tmp_path):
    fixture = _fixture(tmp_path)
    expected = fixture[-1]
    expected["shards"][0]["declared_sha256"] = "0" * 64
    _write_json(fixture[1], expected)
    report = _run_fixture(tmp_path, fixture)
    assert report["status"] == "FAIL"
    assert report["verified_shards"] == 32
    assert report["shards"][0]["status"] == "FAIL"
    assert report["missing"] == []
    assert report["numeric_comparisons"] == "UNVERIFIED"


def test_preflight_missing_shard_stays_unverified_and_offline(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path)
    (fixture[0] / fixture[-1]["shards"][0]["name"]).unlink()
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda *args, **kwargs: pytest.fail("preflight must not use network"))
    report = _run_fixture(tmp_path, fixture)
    assert report["status"] == "UNVERIFIED"
    assert report["verified_shards"] == 32
    assert report["conflicts"] == []
    assert report["numeric_comparisons"] == "UNVERIFIED"


def test_scaffold_refuses_to_replace_measured_report(tmp_path):
    _write_json(tmp_path / "layer_parity.json", {"status": "PASS"})
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        write_reports(tmp_path)

