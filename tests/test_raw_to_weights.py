"""Offline fixture: raw JSONL -> verified Parquet -> BPE -> Base -> CPT -> fresh reload."""
import json
import pyarrow.parquet as pq
import pytest
import torch

from data.parquet.convert_to_parquet import convert_datasets
from nanochat.checkpoint_manager import build_model
from nanochat.tokenizer import RustBPETokenizer
from scripts import tok_train
from scripts.pretraining_audit import audit, reconcile
from scripts.stage_pipeline import run_pipeline
from test_base_signal_resume import _run_training


def test_raw_to_weights(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    splits = {name: name + ".jsonl" for name in ("train", "val", "test")}
    for split, name in splits.items():
        texts = [f"{split} 训练文本 Example {i} alpha beta" for i in range(16)]
        if split == "train":
            texts.extend([texts[0], ""])
        (raw / name).write_text("".join(json.dumps(dict(text=t, origin=t)) + "\n" for t in texts), encoding="utf8")
    config = {"datasets": [dict(name="fixture", path="raw", domain="mixed", split_files=splits,
                                duplicate_policy="drop", rows_per_shard=8, row_group_size=4,
                                group_field="origin", document_id_field="origin")]}
    out = tmp_path / "parquet"
    [manifest] = convert_datasets(config, tmp_path, out)
    data = out / "fixture"
    assert reconcile(manifest) == dict(raw=50, filtered=1, duplicates_dropped=1, accepted=48)
    manifest["quality_report"]["rows_read"] += 1
    with pytest.raises(ValueError, match="reconcile"):
        reconcile(manifest)
    root = tmp_path / "run"
    tok_dir = root / "tokenizer"
    assert tok_train.main(["--dataset-path", str(data), "--vocab-size", "272",
                           "--max-chars", "4096", "--output-dir", str(tok_dir)]) == 0
    tok = RustBPETokenizer.from_directory(tok_dir)
    report = audit(data, tok, 8, 5)
    assert report["splits"]["val"]["mixed"]["sampled"] == 5
    assert report == audit(data, tok, 8, 5)
    assert "test" not in report["splits"]
    args = ["--device-type=cpu", "--attention-backend=sdpa", "--depth=1", "--aspect-ratio=64",
            "--head-dim=64", "--attention=mha", "--window-pattern=L", "--max-seq-len=8",
            "--ffn-align=64", "--embedding-precision=C", "--device-batch-size=1",
            "--reject-cross-split-duplicates", "--total-batch-size=8",
            "--num-iterations=2", "--packing-buffer-size=4", "--eval-every=-1", "--eval-tokens=0",
            "--core-metric-every=-1", "--sample-every=-1", "--save-every=1",
            "--model-tag=fixture", f"--dataset-path={data}"]
    result = _run_training(args, base_dir=root, send_signal=False)
    assert result.returncode == 0, result.stdout + result.stderr
    source = root / "base_checkpoints" / "fixture"
    target = root / "cpt_checkpoints" / "fixture"
    stage = dict(name="adapt", mode="cpt", steps=1, output_dir=str(target),
                 args=["--train", str(raw / "train.jsonl"), "--validation", str(raw / "val.jsonl"),
                       "--device", "cpu", "--example-storage", "disk"],
                 gates=[dict(split="validation", metric="loss", op="max", value=100)])
    # A separate clean domain input checks stage handoff without the rejected raw rows.
    domain = tmp_path / "domain.jsonl"
    domain.write_text(json.dumps({"text": "XYZ new domain"}) + "\n")
    stage["args"][1] = str(domain)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(version=1, profile="formal", source=dict(dir=str(source), step=2),
                                    stages=[stage])))
    run_pipeline(plan)
    base, _, original = build_model(source, 2, torch.device("cpu"), "eval")
    student, restored, meta = build_model(target, 1, torch.device("cpu"), "eval")
    assert meta["stage_training"]["source"]["checkpoint_id"] == original["checkpoint_id"]
    assert restored.to_snapshot_bytes() == tok.to_snapshot_bytes()
    assert not torch.equal(base.lm_head.weight, student.lm_head.weight)
    assert torch.isfinite(student(torch.tensor([[tok.get_bos_token_id()]]))).all()


def test_lccc_raw_trailing_null(tmp_path, monkeypatch):
    from scripts import prepare_lccc_raw
    monkeypatch.setattr(prepare_lccc_raw, "SPLITS", {"train": ("train", 1)})
    (tmp_path / "LCCC-base_train.json").write_text(json.dumps([["你好", "早安"], None]))
    with pytest.raises(ValueError, match="Unexpected record schema"):
        prepare_lccc_raw.convert(tmp_path, tmp_path / "out")
    assert not list(tmp_path.glob("out*"))
    (tmp_path / "LCCC-base_train.json").write_text(json.dumps([["你好", "早安"]]))
    prepare_lccc_raw.convert(tmp_path, tmp_path / "out")
    assert (tmp_path / "out/train/00000.parquet").exists()
    with pytest.raises(FileExistsError):
        prepare_lccc_raw.convert(tmp_path, tmp_path / "out")


def test_lccc_raw_records_actual_count_instead_of_enforcing_reference(tmp_path, monkeypatch):
    from scripts import prepare_lccc_raw
    monkeypatch.setattr(prepare_lccc_raw, "SPLITS", {"train": ("train", 1)})
    rows = [["你好", "早安"], ["再见", "晚安"]]
    (tmp_path / "LCCC-base_train.json").write_text(json.dumps(rows), encoding="utf-8")
    prepare_lccc_raw.convert(tmp_path, tmp_path / "out")
    assert json.loads((tmp_path / "out/original_split_counts.json").read_text()) == {"train": 2}
    table = pq.read_table(tmp_path / "out/train/00000.parquet")
    assert table.column("turns").to_pylist() == rows
    assert len(list((tmp_path / "out/train").glob("*.parquet"))) == 1
