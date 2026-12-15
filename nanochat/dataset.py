"""Utilities for reading locally prepared pretraining dataset shards."""

import os
import hashlib
from pathlib import Path

import pyarrow.parquet as pq


DATASET_SPLITS = ("train", "val", "test")
BASE_VALIDATION_PROTOCOL = "finite-one-pass-v2"
LEGACY_BASE_VALIDATION_PROTOCOLS = (None, "finite-one-pass-v1")


def fingerprint_parquet_files(paths, *, legacy_sorted=False):
    """Bind an ordered validation split to file paths and complete file bytes."""
    digest = hashlib.sha256()
    for path in (sorted(paths) if legacy_sorted else paths):
        name = os.path.abspath(path).encode("utf-8")
        digest.update(len(name).to_bytes(4, "big"))
        digest.update(name)
        digest.update(os.path.getsize(path).to_bytes(8, "big"))
        with open(path, "rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def fingerprint_base_validation(data_dir, *, checkpoint_metadata=None):
    """Bind validation in loader order and check a checkpoint's claimed identity."""
    directories = list(_dataset_directories(data_dir))
    paths = get_parquet_paths("val", directories)
    metadata = checkpoint_metadata or {}
    expected = metadata.get("validation_data_fingerprint")
    if expected is None:
        return fingerprint_parquet_files(paths)

    protocol = metadata.get("validation_protocol")
    legacy = protocol in LEGACY_BASE_VALIDATION_PROTOCOLS
    if not legacy and protocol != BASE_VALIDATION_PROTOCOL:
        raise ValueError(f"Unsupported Base validation protocol: {protocol!r}.")
    if legacy and len(directories) > 1:
        saved_data_dir = metadata.get("user_config", {}).get("dataset_path")
        if not saved_data_dir:
            raise ValueError("Legacy checkpoint does not record the order of multiple validation datasets.")
        saved_order = [path.resolve() for path in _dataset_directories(saved_data_dir)]
        if [path.resolve() for path in directories] != saved_order:
            raise ValueError("Validation dataset order differs from the checkpoint protocol.")
    actual = fingerprint_parquet_files(paths, legacy_sorted=legacy)
    if actual != expected:
        raise ValueError("Validation shard bytes differ from the checkpoint protocol.")
    return fingerprint_parquet_files(paths) if legacy and paths != sorted(paths) else actual


def add_dataset_path_argument(parser):
    parser.add_argument(
        "--dataset-path",
        action="append",
        help="Local Parquet dataset directory. Repeat to combine datasets (defaults to NANOCHAT_DATASET_DIR).",
    )


def _dataset_directories(data_dir):
    if data_dir is None:
        data_dir = os.environ.get("NANOCHAT_DATASET_DIR")
    if not data_dir:
        raise RuntimeError("Specify a local dataset directory with --dataset-path or NANOCHAT_DATASET_DIR.")
    if isinstance(data_dir, (str, os.PathLike)):
        data_dir = [data_dir]

    seen = set()
    for path in data_dir:
        if not path:
            raise ValueError("Dataset directory cannot be empty.")
        directory = Path(path).expanduser()
        if not directory.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
        if not directory.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {directory}")
        resolved = directory.resolve()
        if resolved in seen:
            raise ValueError(f"Dataset directory was supplied more than once: {directory}")
        seen.add(resolved)
        yield directory


def _parquet_files(directory, *, recursive=False):
    pattern = "**/*.parquet" if recursive else "*.parquet"
    return sorted(str(path) for path in directory.glob(pattern) if path.is_file())


def _split_paths(directory, splits):
    if any((directory / split).is_dir() for split in DATASET_SPLITS):
        for split in splits:
            split_dir = directory / split
            paths = _parquet_files(split_dir, recursive=True)
            if not paths:
                raise ValueError(f"Dataset directory {directory} has no Parquet shards for '{split}' in {split_dir}.")
            yield from paths
        return

    if "test" in splits:
        raise ValueError(f"Dataset directory {directory} needs a test/ directory for test evaluation.")
    paths = _parquet_files(directory)
    if len(paths) < 2:
        raise ValueError(
            f"Dataset directory {directory} contains {len(paths)} Parquet shards. "
            "Use train/ and val/ directories or provide at least two .parquet files with a text column. "
            "For flat datasets, the last file in filename order is reserved for validation."
        )
    for split in splits:
        yield from paths[:-1] if split == "train" else paths[-1:]


def list_parquet_files(data_dir=None):
    """Validate and list training and validation shards from the selected datasets."""
    return [path for directory in _dataset_directories(data_dir) for path in _split_paths(directory, ("train", "val"))]


def get_parquet_paths(split, data_dir=None):
    if split not in DATASET_SPLITS:
        raise ValueError(f"Unknown dataset split {split!r}. Expected one of {', '.join(DATASET_SPLITS)}.")
    return [path for directory in _dataset_directories(data_dir) for path in _split_paths(directory, (split,))]


def parquets_iter_batched(split, start=0, step=1, data_dir=None):
    """
    Iterate through the dataset, in batches of underlying row_groups for efficiency.
    - split selects "train", "val", or "test".
    - start and step select row groups within each file.
    """
    for filepath in get_parquet_paths(split, data_dir):
        pf = pq.ParquetFile(filepath)
        for rg_idx in range(start, pf.num_row_groups, step):
            rg = pf.read_row_group(rg_idx, columns=["text"])
            texts = rg.column('text').to_pylist()
            yield texts
