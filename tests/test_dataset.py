import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.dataset import (
    BASE_VALIDATION_PROTOCOL, add_dataset_path_argument, fingerprint_base_validation,
    fingerprint_parquet_files, get_parquet_paths,
    list_parquet_files, parquets_iter_batched,
)


def test_validation_fingerprint_detects_same_size_byte_change(tmp_path):
    shard = tmp_path / "val.parquet"
    shard.write_bytes(b"first bytes")
    before = fingerprint_parquet_files([shard])
    original_time = shard.stat().st_mtime_ns
    shard.write_bytes(b"other bytes")
    import os
    os.utime(shard, ns=(original_time, original_time))
    assert fingerprint_parquet_files([shard]) != before


def test_reads_local_parquet_splits(tmp_path, monkeypatch):
    data_dir = tmp_path / "training data"
    data_dir.mkdir()
    monkeypatch.setenv("NANOCHAT_DATASET_DIR", str(data_dir))
    first_train = data_dir / "shard_001.parquet"
    second_train = data_dir / "shard_002.parquet"
    validation = data_dir / "shard_003.parquet"
    pq.write_table(pa.table({"text": ["validation"]}), validation)
    pq.write_table(pa.table({"text": ["second training shard"]}), second_train)
    pq.write_table(pa.table({"text": ["first row group", "second row group"]}), first_train, row_group_size=1)
    (data_dir / "shard_004.parquet.tmp").touch()
    (data_dir / "shard_005.parquet").mkdir()
    (data_dir / "shard_005.parquet" / "nested.parquet").touch()

    assert list(map(Path, get_parquet_paths("train"))) == [first_train, second_train]
    assert list(map(Path, get_parquet_paths("val"))) == [validation]
    assert list(parquets_iter_batched("train")) == [
        ["first row group"],
        ["second row group"],
        ["second training shard"],
    ]
    assert list(parquets_iter_batched("val")) == [["validation"]]


def test_explicit_dataset_dir_overrides_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_DATASET_DIR", str(tmp_path / "absent"))
    train = tmp_path / "train.parquet"
    validation = tmp_path / "val.parquet"
    pq.write_table(pa.table({"text": ["train"]}), train)
    pq.write_table(pa.table({"text": ["validation"]}), validation)

    parser = argparse.ArgumentParser()
    add_dataset_path_argument(parser)
    args = parser.parse_args(["--dataset-path", str(tmp_path)])

    assert list(map(Path, list_parquet_files(args.dataset_path))) == [train, validation]
    assert list(map(Path, get_parquet_paths("val", data_dir=args.dataset_path))) == [validation]
    assert list(parquets_iter_batched("train", data_dir=args.dataset_path)) == [["train"]]


def test_dataset_dir_must_be_configured(monkeypatch):
    monkeypatch.delenv("NANOCHAT_DATASET_DIR", raising=False)

    with pytest.raises(RuntimeError, match="NANOCHAT_DATASET_DIR"):
        list_parquet_files()


def test_dataset_dir_must_exist_and_be_a_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_parquet_files(tmp_path / "absent")

    path = tmp_path / "shard.parquet"
    path.touch()
    with pytest.raises(NotADirectoryError):
        list_parquet_files(path)


@pytest.mark.parametrize("shard_count", [0, 1])
def test_dataset_requires_train_and_validation_shards(tmp_path, shard_count):
    for index in range(shard_count):
        (tmp_path / f"shard_{index}.parquet").touch()

    with pytest.raises(ValueError):
        list_parquet_files(tmp_path)


def _write_split_shard(dataset, split, texts, shard=0):
    split_dir = dataset / split
    split_dir.mkdir(parents=True, exist_ok=True)
    path = split_dir / f"part-{shard:05d}.parquet"
    pq.write_table(pa.table({"text": texts}), path, row_group_size=1)
    return str(path)


def test_base_validation_fingerprint_checks_order_and_reads_legacy_checkpoints(tmp_path):
    directories = [tmp_path / "z-first", tmp_path / "a-second"]
    paths = [_write_split_shard(root, "val", [root.name]) for root in directories]
    ordered = fingerprint_base_validation(directories)
    assert ordered != fingerprint_base_validation(directories[::-1])
    checkpoint = {"validation_data_fingerprint": ordered, "validation_protocol": BASE_VALIDATION_PROTOCOL}
    assert fingerprint_base_validation(directories, checkpoint_metadata=checkpoint) == ordered
    with pytest.raises(ValueError, match="shard bytes differ"):
        fingerprint_base_validation(directories[::-1], checkpoint_metadata=checkpoint)

    old_digest = fingerprint_parquet_files(paths, legacy_sorted=True)
    assert old_digest == fingerprint_parquet_files(paths[::-1], legacy_sorted=True)
    legacy = {"validation_data_fingerprint": old_digest, "validation_protocol": "finite-one-pass-v1",
              "user_config": {"dataset_path": [str(path) for path in directories]}}
    assert fingerprint_base_validation(directories, checkpoint_metadata=legacy) == ordered
    with pytest.raises(ValueError, match="dataset order differs"):
        fingerprint_base_validation(directories[::-1], checkpoint_metadata=legacy)

    legacy.pop("user_config")
    with pytest.raises(ValueError, match="does not record the order"):
        fingerprint_base_validation(directories, checkpoint_metadata=legacy)
    legacy["validation_data_fingerprint"] = fingerprint_parquet_files(paths[:1], legacy_sorted=True)
    assert fingerprint_base_validation(directories[0], checkpoint_metadata=legacy) == legacy["validation_data_fingerprint"]


def test_repeated_dataset_arguments_read_only_the_requested_split(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_train = _write_split_shard(first, "train", ["first-train"])
    first_val = _write_split_shard(first, "val", ["first-val"])
    first_test = _write_split_shard(first, "test", ["first-test"])
    second_train = _write_split_shard(second, "train", ["second-train"])
    second_val = _write_split_shard(second, "val", ["second-val"])
    second_test = _write_split_shard(second, "test", ["second-test"])

    parser = argparse.ArgumentParser()
    add_dataset_path_argument(parser)
    args = parser.parse_args(["--dataset-path", str(second), "--dataset-path", str(first)])

    assert list_parquet_files(args.dataset_path) == [second_train, second_val, first_train, first_val]
    assert get_parquet_paths("train", args.dataset_path) == [second_train, first_train]
    assert get_parquet_paths("val", args.dataset_path) == [second_val, first_val]
    assert get_parquet_paths("test", args.dataset_path) == [second_test, first_test]
    assert list(parquets_iter_batched("test", data_dir=args.dataset_path)) == [["second-test"], ["first-test"]]


def test_structured_dataset_recurses_within_each_split(tmp_path):
    last_train = _write_split_shard(tmp_path, "train/z", ["last-train"])
    first_train = _write_split_shard(tmp_path, "train/a/deeper", ["first-train"])
    validation = _write_split_shard(tmp_path, "val/2026", ["validation"])
    test = _write_split_shard(tmp_path, "test/2026/12", ["test"])
    (tmp_path / "train" / "a" / "unfinished.parquet.tmp").touch()

    assert list_parquet_files(tmp_path) == [first_train, last_train, validation]
    assert get_parquet_paths("test", tmp_path) == [test]
    assert list(parquets_iter_batched("train", data_dir=tmp_path)) == [["first-train"], ["last-train"]]


def test_structured_dataset_does_not_fall_back_to_flat_files_for_a_missing_split(tmp_path):
    _write_split_shard(tmp_path, "train", ["train"])
    for name in ("flat-train", "flat-val"):
        pq.write_table(pa.table({"text": [name]}), tmp_path / f"{name}.parquet")

    with pytest.raises(ValueError, match="no Parquet shards for 'val'"):
        list_parquet_files(tmp_path)
    with pytest.raises(ValueError, match="no Parquet shards for 'test'"):
        get_parquet_paths("test", tmp_path)


def test_mixed_dataset_layouts_support_training_but_require_test_for_each_root(tmp_path):
    flat = tmp_path / "flat"
    flat.mkdir()
    train = flat / "a-train.parquet"
    val = flat / "b-val.parquet"
    for path in (train, val):
        pq.write_table(pa.table({"text": [path.stem]}), path)
    structured = tmp_path / "structured"
    nested_train = _write_split_shard(structured, "train", ["train"])
    nested_val = _write_split_shard(structured, "val", ["val"])
    _write_split_shard(structured, "test", ["test"])
    roots = [structured, flat]

    assert get_parquet_paths("train", roots) == [nested_train, str(train)]
    assert get_parquet_paths("val", roots) == [nested_val, str(val)]
    with pytest.raises(ValueError, match="needs a test/ directory"):
        get_parquet_paths("test", roots)


def test_duplicate_dataset_roots_are_rejected(tmp_path):
    _write_split_shard(tmp_path, "train", ["train"])
    with pytest.raises(ValueError, match="supplied more than once"):
        get_parquet_paths("train", [tmp_path, str(tmp_path)])


def test_distributed_batches_rotate_across_shards_and_resume(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from nanochat import dataloader

    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (True, 1, 1, 2))
    for shard in range(4):
        _write_split_shard(tmp_path, "test", [f"test-{shard}"], shard)

    batches = dataloader._document_batches("test", None, 1, data_dir=tmp_path)
    assert next(batches) == (["test-1"], (1, 0, 1))
    assert next(batches) == (["test-3"], (3, 0, 1))

    checkpoint = {"pq_idx": 0, "rg_idx": 0, "epoch": 2}
    resumed = dataloader._document_batches("test", checkpoint, 1, data_dir=tmp_path)
    assert next(resumed) == (["test-3"], (3, 0, 2))
    assert next(resumed) == (["test-1"], (1, 0, 3))


def test_distributed_batches_fail_if_a_rank_has_no_rows(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from nanochat import dataloader

    monkeypatch.setattr(dataloader, "get_dist_info", lambda: (True, 1, 1, 2))
    _write_split_shard(tmp_path, "test", ["only row group"])
    checkpoint = {"pq_idx": 0, "rg_idx": 0, "epoch": 2}
    batches = dataloader._document_batches("test", checkpoint, 1, data_dir=tmp_path)
    with pytest.raises(ValueError, match="no rows for rank 1 of 2"):
        next(batches)
