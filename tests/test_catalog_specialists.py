"""Real specialist corpus routing and fail-closed publication."""
import json
from pathlib import Path
import shutil

import pytest

from data.parquet.quality import sha256_file
from scripts.catalog_specialists import TEACHER, publish, sources


ROOT = Path(__file__).resolve().parents[1]


def test_repository_specialists_keep_splits_schema_and_original_rows(tmp_path):
    dest = tmp_path / "organized"
    manifest = publish(ROOT, dest)
    assert manifest == json.loads((dest / "manifest.json").read_text())
    catalog = [json.loads(s) for s in (dest / "catalog.jsonl").read_text().splitlines()]
    assert len(catalog) == manifest["records"] > 0
    routed = {row["file"] for row in catalog}
    assert {"project/code/train.jsonl", "continual/code/train.jsonl", "cold/math/validation.jsonl",
            "formal/science/train.jsonl", "repair/math/calibration.jsonl", "repair/logic/dev.jsonl",
            "repair/evidence/test.jsonl", "index/mixed/train.jsonl"} <= routed
    outputs = {}
    for name in routed:
        outputs[name] = (dest / name).read_bytes().splitlines()
        assert len(outputs[name]) == manifest["files"][name]["rows"]
        assert sha256_file(dest / name) == manifest["files"][name]["sha256"]
    files = {name: (ROOT / name).read_bytes().splitlines() for name, *_ in sources()}
    assert len(catalog) == sum(map(len, files.values()))
    for item in catalog:
        assert outputs[item["file"]][item["output_line"] - 1] == files[item["source"]][item["line"] - 1]
        assert item["file"].endswith("/" + item["split"] + ".jsonl")
        if item["purpose"] == "index":
            assert item["pairs"] == 0 and item["topic"] == "mixed"
    train = {r["prompt_sha256"] for r in catalog if r["split"] == "train"}
    assert train.isdisjoint(r["prompt_sha256"] for r in catalog if r["split"] != "train")
    with pytest.raises(FileExistsError):
        publish(ROOT, dest)


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "input"
    for name in [f"{TEACHER}/manifest.json", *(name for name, *_ in sources())]:
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, root / name)
    return root


@pytest.mark.parametrize("bad", [
    '{"prompt":"p","response":"a","split":"dev"}',
    '{"prompt":"p","response":"a","domain":"math"}',
    '{"prompt":"p","response":"a","messages":[]}',
    '{"prompt":"p","response":"a","response":"b"}',
    '{"prompt":"p","response":NaN}',
    '{"prompt":"p","response":"   "}',
    '{"prompt":"p","response":"\\ud800"}',
])
def test_bad_or_mixed_rows_never_promoted(root, tmp_path, bad):
    (root / "runs/continual/code.train.jsonl").write_text(bad + "\n")
    with pytest.raises(ValueError, match="code.train.jsonl:1"):
        publish(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cross_source_holdout_and_teacher_digest(root, tmp_path):
    row = json.loads((root / "data/repair/test.jsonl").read_text().splitlines()[0])
    path = root / "runs/continual/code.train.jsonl"
    original = path.read_bytes()
    path.write_text(json.dumps({"prompt": row["prompt"], "response": "different answer"}))
    with pytest.raises(ValueError, match="overlaps holdout"):
        publish(root, tmp_path / "out")
    path.write_bytes(original)
    teacher = root / TEACHER / "train.jsonl"
    teacher.write_bytes(teacher.read_bytes().replace(b"55", b"56", 1))
    with pytest.raises(ValueError, match="teacher manifest mismatch"):
        publish(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()
