"""
The base/pretraining dataset is a set of parquet files.
This file contains strict local ClimbMix parquet discovery and iteration
utilities.  Data is never downloaded implicitly: callers must provision and
audit the official shard layout before training.
"""

import os
import random
import re
import stat
from pathlib import Path

import pyarrow.parquet as pq

from nanochat.fingerprints import strict_json_loads

# -----------------------------------------------------------------------------
# The specifics of the current pretraining dataset

# Maximum supported numeric shard index.
MAX_SHARD = 6542  # the last datashard is shard_06542.parquet


def index_to_filename(index):
    """Return the canonical filename for a numeric ClimbMix shard index."""
    return f"shard_{index:05d}.parquet"


SHARD_FILENAME_RE = re.compile(r"^shard_(\d{5})\.parquet$")

# -----------------------------------------------------------------------------
# These functions are useful utilities to other modules, can/should be imported


def list_parquet_files(data_dir):
    """Looks into a data dir and returns full paths to all parquet files."""
    if os.path.islink(data_dir):
        raise ValueError(f"Dataset directory must not be a symbolic link: {data_dir}")
    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "Prepare the local ClimbMix parquet shards before running training."
        )

    if not os.path.isdir(data_dir):
        raise NotADirectoryError(
            f"Dataset path is not a directory: {data_dir}. "
            "Point the training run at a directory containing ClimbMix parquet shards."
        )

    try:
        directory_entries = os.listdir(data_dir)
    except PermissionError as exc:
        raise PermissionError(f"Dataset directory is not readable: {data_dir}") from exc
    except OSError as exc:
        raise OSError(
            exc.errno,
            f"Could not list dataset directory {data_dir}: {exc.strerror or exc}",
            data_dir,
        ) from exc
    parquet_files = [f for f in directory_entries if f.endswith(".parquet")]
    indexed_files = []
    unexpected_files = []
    for filename in parquet_files:
        match = SHARD_FILENAME_RE.fullmatch(filename)
        if match is None:
            unexpected_files.append(filename)
            continue
        indexed_files.append((int(match.group(1)), filename))
    if unexpected_files:
        raise ValueError(
            f"Unexpected parquet files in {data_dir}: {unexpected_files}. "
            "Only official shard files named like shard_00000.parquet are allowed."
        )
    for shard_idx, filename in indexed_files:
        if shard_idx > MAX_SHARD:
            raise ValueError(
                f"Unexpected shard index in {filename}: {shard_idx} > {MAX_SHARD}. "
                "Use the supported numeric shard range."
            )
        filepath = os.path.join(data_dir, filename)
        try:
            mode = os.lstat(filepath).st_mode
        except FileNotFoundError as exc:
            raise RuntimeError(f"Dataset shard disappeared during discovery: {filepath}") from exc
        if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
            raise ValueError(f"Dataset shard must be a regular non-symlink file: {filepath}")
    parquet_files = [filename for _, filename in sorted(indexed_files)]
    return [os.path.join(data_dir, filename) for filename in parquet_files]


def load_parquet_split_paths(data_dir, *, parquet_paths=None):
    """Read explicit split assignments from converter output or a local splits.json."""
    root = Path(data_dir)
    paths = list_parquet_files(root) if parquet_paths is None else parquet_paths
    by_name = {Path(path).name: path for path in paths}
    manifest = root / "manifest.json"
    if manifest.exists() or manifest.is_symlink():
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError(f"{manifest}: expected a regular manifest file")
        payload = strict_json_loads(manifest.read_bytes(), source=manifest)
        if not isinstance(payload, dict) or not isinstance(payload.get("shards"), list):
            raise ValueError(f"{manifest}: expected explicit shard assignments")
        split_contract = payload.get("split")
        if not isinstance(split_contract, dict) or split_contract.get("method") not in ("explicit", "catalog"):
            raise ValueError(f"{manifest}: regenerate the corpus with explicit train and val inputs")
        declared = {"train": [], "val": []}
        for entry in payload["shards"]:
            if not isinstance(entry, dict) or entry.get("split") not in ("train", "val"):
                raise ValueError(f"{manifest}: invalid shard split")
            declared[entry["split"]].append(entry.get("filename"))
    else:
        manifest = root / "splits.json"
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError(f"Explicit train and val shard paths are required in {manifest}")
        declared = strict_json_loads(manifest.read_bytes(), source=manifest)
    if not isinstance(declared, dict) or set(declared) != {"train", "val"}:
        raise ValueError(f"{manifest}: expected exactly train and val")
    names = []
    for split, members in declared.items():
        if not isinstance(members, list) or not members:
            raise ValueError(f"{manifest}: {split} must contain shard filenames")
        if any(not isinstance(name, str) or name not in by_name for name in members):
            raise ValueError(f"{manifest}: {split} contains an unknown shard filename")
        names.extend(members)
    if len(names) != len(by_name) or set(names) != set(by_name):
        raise ValueError(f"{manifest}: assign every shard exactly once across train and val")
    return {split: tuple(by_name[name] for name in sorted(declared[split])) for split in ("train", "val")}


def iter_parquet_paths_batched(parquet_paths, *, seed=None):
    """Yield validated text batches from a frozen path list.

    ``seed`` enables deterministic cross-shard/row-group ordering for bounded
    tokenizer sampling.  The default preserves historical streaming order.
    """
    work = []
    for filepath in parquet_paths:
        with pq.ParquetFile(filepath) as parquet:
            schema_names = set(parquet.schema_arrow.names)
            if "text" not in schema_names:
                raise ValueError(
                    f"{filepath} must contain a 'text' column, got {sorted(schema_names)}"
                )
            work.extend((filepath, rg_idx) for rg_idx in range(parquet.num_row_groups))
    if seed is not None:
        random.Random(seed).shuffle(work)
    for filepath, rg_idx in work:
        with pq.ParquetFile(filepath) as parquet:
            rg = parquet.read_row_group(rg_idx, columns=["text"])
        texts = rg.column("text").to_pylist()
        bad_index = next((i for i, text in enumerate(texts) if not isinstance(text, str)), None)
        if bad_index is not None:
            raise ValueError(
                f"{filepath} row_group={rg_idx} text[{bad_index}] must be str, "
                f"got {type(texts[bad_index]).__name__}"
            )
        yield texts


# -----------------------------------------------------------------------------
