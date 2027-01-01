"""Exercise the native BASE admission gate and its persisted data identity."""

import hashlib
import json
import os
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch.distributed as dist

from nanochat.dataset_isolation import audit_split_isolation, dataset_identity, parquet_documents
from nanochat.checkpoint_manager import CheckpointError, load_checkpoint_with_tokenizer
from scripts.training_cli import base_parser
import test_base_signal_resume as base


def write_shard(root, split, texts, name="part-001.parquet"):
    path = root / split / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": texts}), path, row_group_size=2)
    return path


@pytest.mark.parametrize("train_document", ["book-1", "book-2"])
@pytest.mark.parametrize("nested", [False, True])
def test_split_audit_checks_lineage_across_distinct_texts(tmp_path, train_document, nested):
    for split, text, field, document in (
        ("train", "first chapter", "source_document_id", train_document),
        ("val", "held out chapter", "document_id", "book-1"),
    ):
        path = write_shard(tmp_path, split, [text])
        identity = {"agent_metadata": [{field: document}]} if nested else {field: [document]}
        pq.write_table(pa.table({"text": [text], **identity}), path)

    report = audit_split_isolation(tmp_path)
    assert report["complete"]
    assert report["counts"]["cross_split_duplicates"] == 0
    assert report["passed"] == (train_document == "book-2")
    if not report["passed"]:
        assert "Document identity crosses splits" in report["error"]
    else:
        legacy = audit_split_isolation(tmp_path, read_documents=lambda path: parquet_documents(path))
        assert dataset_identity(report) == dataset_identity(legacy)


def test_split_audit_shares_document_identity_with_continual_replay(tmp_path):
    data = tmp_path / "dataset"
    write_shard(data, "train", ["unrelated primary text"])
    path = write_shard(data, "val", ["held out chapter"])
    pq.write_table(pa.table({"text": ["held out chapter"], "document_id": ["book-1"]}), path)
    (tmp_path / "replay-train.jsonl").write_text(
        '{"text":"first chapter","source_document_id":"book-1"}\n', encoding="utf-8",
    )
    (tmp_path / "replay-val.jsonl").write_text('{"text":"unrelated replay text"}\n', encoding="utf-8")
    config = tmp_path / "replay.json"
    config.write_text(json.dumps({"domains": {"fixture": {
        "train": "replay-train.jsonl", "validation": "replay-val.jsonl",
        "max_drop": 1, "max_loss_increase": 10,
    }}}), encoding="utf-8")

    report = audit_split_isolation(data, continual_config=config)
    assert report["complete"] and not report["passed"]
    assert report["counts"]["cross_split_duplicates"] == 0
    assert "Document identity crosses splits" in report["error"]
    assert "replay-train.jsonl" in report["error"]


def test_replay_dialogue_and_parquet_share_normalized_session_identity(tmp_path):
    data = tmp_path / "dataset"
    write_shard(data, "train", ["unrelated primary text"])
    path = write_shard(data, "val", ["Question\nAnswer"])
    pq.write_table(pa.table({"text": ["Question\nAnswer"], "turns": [["Question", "Answer"]]}), path)
    (tmp_path / "replay-train.jsonl").write_text(
        '{"prompt":"ques tion","response":"ANSWER"}\n', encoding="utf-8",
    )
    (tmp_path / "replay-val.jsonl").write_text('{"text":"unrelated replay text"}\n', encoding="utf-8")
    config = tmp_path / "replay.json"
    config.write_text(json.dumps({"domains": {"fixture": {
        "train": "replay-train.jsonl", "validation": "replay-val.jsonl",
    }}}), encoding="utf-8")

    report = audit_split_isolation(data, continual_config=config)
    assert report["status"] == "FAIL"
    assert report["counts"]["cross_split_duplicates"] == 0
    assert report["identity_coverage"]["conflicts"] == 1
    assert "replay-train.jsonl" in report["error"]


def prepare(tmp_path, *, leaking=False):
    data = tmp_path / "dataset"
    train = ["1+1=2", "2+2=4"] * 8
    write_shard(data, "train", train)
    write_shard(data, "val", train if leaking else ["3+3=6", "4+4=8"] * 8)
    root = tmp_path / "base"
    base._make_tokenizer(root / "tokenizer")
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=1",
        "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
        "--window-pattern=L", "--max-seq-len=8", "--ffn-align=64",
        "--embedding-precision=C", "--device-batch-size=1",
        "--total-batch-size=16", "--num-iterations=1", "--packing-buffer-size=4",
        "--eval-every=1", "--eval-tokens=16", "--core-metric-every=-1",
        "--sample-every=-1", "--save-every=1", f"--dataset-path={data}",
    ]
    return data, root, args


def run(root, args):
    return base._run_training(args, base_dir=root, send_signal=False, offline=True)


def reports(root):
    return [json.loads(path.read_bytes()) for path in (root / "data_quality").rglob("*.json")]


def checkpoints(root):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (root / "base_checkpoints").rglob("*")
            if path.is_file() and path.name != ".training.lock"}


def assert_rejected(result, root, message):
    assert result.returncode != 0, result.stdout
    assert message in result.stderr, result.stderr
    assert "First BASE update" not in result.stdout
    assert not (root / "optimizer-called").exists()


def test_base_explicit_opt_out_keeps_dataset_identity(tmp_path):
    assert base_parser().parse_args([]).reject_cross_split_duplicates is True
    _, root, args = prepare(tmp_path, leaking=True)
    result = run(root, [*args, "--no-reject-cross-split-duplicates"])
    assert result.returncode == 0, result.stdout + result.stderr
    report, = reports(root)
    assert report["text_scan_skipped"] and "counts" not in report
    final, = (root / "base_checkpoints").rglob("meta_000001.json")
    identity = json.loads(final.read_bytes())["training_data_identity"]
    assert not identity["isolation"]["passed"]
    assert len(identity["shards"]) == 2
    assert all(len(shard["sha256"]) == 64 for shard in identity["shards"])


def test_base_default_rejects_identical_rows_before_update_or_checkpoint(tmp_path, monkeypatch):
    _, root, args = prepare(tmp_path, leaking=True)
    hook = """
from pathlib import Path
from nanochat.optim import MuonAdamW
def forbidden_step(*args, **kwargs):
    (Path(os.environ["NANOCHAT_BASE_DIR"]) / "optimizer-called").touch()
    raise AssertionError("optimizer ran before split isolation")
MuonAdamW.step = forbidden_step
"""
    monkeypatch.setattr(base, "_RUN_BASE", base._RUN_BASE.replace("import torch\n", "import torch\n" + hook, 1))
    result = run(root, args)
    assert_rejected(result, root, "exact duplicate across splits")
    assert "train/part-001.parquet row" in result.stderr
    assert "val/part-001.parquet row" in result.stderr
    assert not checkpoints(root)
    report, = reports(root)
    assert report["complete"] and not report["passed"]
    assert report["counts"]["exact"] == report["counts"]["rejected"] == 16
    assert report["manifests"][0]["sha256"] is None


@pytest.mark.parametrize("train,val,kind", [
    ("１２３", "123", "nfkc"),
    ("hello world", "hello\t  world\u2003", "whitespace"),
    ("１２３\nextra", "123 extra", "whitespace"),
])
def test_normalized_duplicate_with_manifest_present(tmp_path, train, val, kind):
    write_shard(tmp_path, "train", [train])
    write_shard(tmp_path, "val", [val])
    # A claim of zero duplicate rows must never substitute for the full scan.
    (tmp_path / "manifest.json").write_text('{"quality_report":{"exact_duplicates":{"cross_split":0}}}')
    report = audit_split_isolation(tmp_path)
    assert report["complete"] and not report["passed"]
    assert report["counts"][kind] == report["counts"]["rejected"] == 1
    assert report["manifests"][0]["sha256"] == hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()


def test_cross_shard_duplicate(tmp_path):
    write_shard(tmp_path, "train", ["1+1=2"])
    write_shard(tmp_path, "train", ["2+2=4"], "part-002.parquet")
    val = write_shard(tmp_path, "val", ["1+1=2"], "part-003.parquet")
    report = audit_split_isolation(tmp_path)
    assert not report["passed"] and report["counts"]["exact"] == 1
    assert report["shards"][0]["first_duplicate"]["other_path"] == str(val)


@pytest.mark.parametrize("leaking", [True, False])
def test_base_audits_continual_replay_with_primary_data(tmp_path, leaking):
    data, root, args = prepare(tmp_path)
    replay_train = tmp_path / "replay-train.jsonl"
    replay_train.write_text(json.dumps({"text": "3+3=6" if leaking else "r1"}) + "\n", encoding="utf-8")
    (tmp_path / "replay-val.jsonl").write_text('{"text":"v1"}\n', encoding="utf-8")
    config = tmp_path / "replay.json"
    config.write_text(json.dumps({"domains": {"fixture": {
        "train": "replay-train.jsonl", "validation": "replay-val.jsonl",
        "max_drop": 1, "max_loss_increase": 10,
    }}}), encoding="utf-8")
    result = run(root, [*args, f"--continual-config={config}"])
    report, = reports(root)
    assert report["complete"]
    assert report["manifests"][0]["sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    if leaking:
        assert_rejected(result, root, "exact duplicate across splits")
        assert "replay-train.jsonl" in result.stderr and "val/part-001.parquet" in result.stderr
        assert not checkpoints(root)
        assert not report["passed"]
        assert report["counts"]["cross_source"] == 1
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "First BASE update" in result.stdout
        assert report["passed"]
        metadata = json.loads((root / "base_checkpoints/d1/meta_000001.json").read_bytes())
        assert metadata["validation_data_fingerprint"] == audit_split_isolation(data)["validation_data_fingerprint"]
        assert any(row["path"] == str(replay_train)
                   for row in metadata["training_data_identity"]["shards"])


@pytest.mark.parametrize("left,right", [("train", "val"), ("train", "test"), ("val", "test")])
def test_cross_source_duplicate_between_every_split_pair(tmp_path, left, right):
    for source in ("first", "second"):
        for split in ("train", "val", "test"):
            write_shard(tmp_path / source, split, [
                "shared" if (source, split) in (("first", left), ("second", right)) else source + split
            ])
    result = audit_split_isolation([tmp_path / "first", tmp_path / "second"])
    assert result["complete"] and not result["passed"]
    assert result["counts"]["cross_source"] == 1
    assert result["counts"]["exact"] == 1
    assert result["splits"]["test"]["documents"] == 2


def test_invalid_and_blank_rows(tmp_path):
    write_shard(tmp_path, "train", [None, " \t", "some\x00text", "valid"])
    write_shard(tmp_path, "val", ["held out"])
    report = audit_split_isolation(tmp_path)
    assert report["complete"] and not report["passed"]
    assert report["counts"]["invalid"] == report["counts"]["rejected"] == 3
    assert report["counts"]["exact"] == 0
    assert report["splits"]["train"]["characters"] == 16


def test_distinct_data_train_and_resume_rejects_changed_shards(tmp_path, monkeypatch):
    data, root, args = prepare(tmp_path)
    result = run(root, args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "First BASE update" in result.stdout
    meta_path = root / "base_checkpoints/d1/meta_000001.json"
    original_meta = meta_path.read_bytes()
    metadata = json.loads(original_meta)
    identity = metadata["training_data_identity"]
    assert identity["isolation"] == {"complete": True, "passed": True, "splits": ["train", "val"]}
    assert {entry["split"] for entry in identity["shards"]} == {"train", "val"}
    report, = reports(root)
    assert report["complete"] and report["passed"]
    assert report["counts"]["exact"] == 0
    assert report["splits"]["test"]["sha256"] is None
    assert report["manifests"][0]["sha256"] is None
    identity["shards"][0]["sha256"] = "0" * 64
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(CheckpointError, match="training data identity SHA-256 mismatch"):
        load_checkpoint_with_tokenizer(meta_path.parent, 1, "cpu")
    meta_path.write_bytes(original_meta)
    original = checkpoints(root)
    for split in ("train", "val"):
        path = data / split / "part-001.parquet"
        contents = path.read_bytes()
        write_shard(data, split, [f"{split} changed"] * 16)
        result = run(root, [*args, "--resume-from-step=1"])
        assert_rejected(result, root, "Dataset identity differs from the checkpoint")
        assert checkpoints(root) == original
        path.write_bytes(contents)

    hook = """
from nanochat import checkpoint_manager
original_load = checkpoint_manager.load_checkpoint_with_tokenizer
def load_without_data_identity(*args, **kwargs):
    result = original_load(*args, **kwargs)
    result[2].pop("training_data_identity")
    return result
checkpoint_manager.load_checkpoint_with_tokenizer = load_without_data_identity
"""
    monkeypatch.setattr(base, "_RUN_BASE", base._RUN_BASE.replace("import torch\n", "import torch\n" + hook, 1))
    result = run(root, [*args, "--resume-from-step=1"])
    assert_rejected(result, root, "requires a checkpoint with verified Train/Val data identity")
    assert checkpoints(root) == original


def test_base_profile_enables_persistent_token_cache(tmp_path):
    _, root, args = prepare(tmp_path)
    cache = tmp_path / "tokens"
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "version": 1,
        "presets": {"fixture": {"context_tokens": 8, "base": ["--tokenized-cache-dir", str(cache)]}},
    }), encoding="utf-8")
    result = run(root, [*args, "--data-profile", str(profile), "fixture"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "First BASE update" in result.stdout
    assert len(list(cache.glob("*.sqlite3"))) == 1


def test_base_resume_rejects_same_path_profile_content_change(tmp_path):
    _, root, args = prepare(tmp_path)
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"version": 1, "presets": {
        "fixture": {"context_tokens": 8, "base": ["--independent-documents"]},
    }}), encoding="utf-8")
    command = [*args, "--data-profile", str(profile), "fixture"]
    first = run(root, command)
    assert first.returncode == 0, first.stdout + first.stderr
    before = checkpoints(root)
    profile.write_text(profile.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    resume = run(root, [*command, "--resume-from-step=1"])
    assert_rejected(resume, root, "Data profile identity differs")
    assert checkpoints(root) == before


def test_base_scan_refuses_file_mutation_and_cleans_index(tmp_path, monkeypatch):
    _, root, args = prepare(tmp_path)
    hook = """
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from nanochat import dataset_isolation as isolation
scan = isolation.scan_split_rows
def scan_and_replace(shards, read_documents, **options):
    scan(shards, read_documents, **options)
    pq.write_table(pa.table({"text": ["replacement"]}), shards[0]["path"])
isolation.scan_split_rows = scan_and_replace
"""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr(base, "_RUN_BASE", base._RUN_BASE.replace("import torch\n", "import torch\n" + hook, 1))
    result = run(root, args)
    assert_rejected(result, root, "changed during split isolation audit")
    assert not checkpoints(root)
    assert not list(scratch.glob("nanochat-split-audit-*"))
    report, = reports(root)
    assert not report["complete"] and not report["passed"]


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_torchrun_ranks_share_one_failed_base_audit(tmp_path):
    _, root, args = prepare(tmp_path, leaking=True)
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), NANOCHAT_DTYPE="float32",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_MODE="disabled",
               NANOCHAT_OFFLINE="1")
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         "--max-restarts=0", "--log-dir", str(tmp_path / "logs"), "--redirects", "3",
         "--module", "scripts.base_train", *args, "--cpu-data-parallel"],
        env=env, capture_output=True, text=True, timeout=180,
    )
    assert result.returncode != 0, result.stdout
    errors = list((tmp_path / "logs").rglob("stderr.log"))
    assert len(errors) == 2, result.stderr
    for log in errors:
        assert "BASE data isolation failed: ValueError: Dataset has an exact duplicate across splits" in log.read_text()
        assert "First BASE update" not in log.with_name("stdout.log").read_text()
    report, = reports(root)
    assert report["complete"] and not report["passed"]
    assert not checkpoints(root)
