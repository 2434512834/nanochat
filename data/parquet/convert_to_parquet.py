"""Write local corpora as train, validation, and test Parquet shards."""

import hashlib
import json
import math
import re
from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from data.dataset_reader import SUPPORTED_FORMATS, detect_format, iter_records


SPLITS = ("train", "val", "test")
DEFAULT_SPLIT_RATIOS = {"train": 0.90, "val": 0.05, "test": 0.05}
TEXT_SCHEMA = pa.schema([("text", pa.string())])
DIALOGUE_SCHEMA = TEXT_SCHEMA.append(pa.field("turns", pa.list_(pa.string())))


class DatasetFormatError(ValueError):
    """The files selected for a dataset do not share one format."""


@dataclass
class _DatasetPlan:
    name: str
    path: Path
    options: dict
    files: list[tuple[str | None, Path]]
    seed: int
    boundaries: tuple[int, int] | None
    rows_per_shard: int
    row_group_size: int


@dataclass
class _FileJob:
    path: Path
    split: str | None
    directory: Path
    options: dict
    seed: int
    boundaries: tuple[int, int] | None
    rows_per_shard: int
    row_group_size: int
    preserve_turns: bool


def _resolve_path(root, value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Dataset and split paths must be non-empty")
    return (root / Path(value).expanduser()).resolve()


def _directory_sources(path):
    found = False
    for candidate in sorted(path.rglob("*")):
        if candidate.suffix[1:].lower() not in SUPPORTED_FORMATS:
            continue
        if not candidate.is_file() or not candidate.resolve().is_relative_to(path):
            continue
        found = True
        yield candidate
    if not found:
        raise ValueError(f"No supported input files found in {path}")


def _split_source_path(root, value):
    path = _resolve_path(root, value)
    if path.exists():
        return path

    # A bare configured filename can also be found in a subdirectory.
    name = Path(value).name
    if name == str(value):
        matches = [
            candidate for candidate in sorted(root.rglob("*"))
            if candidate.name == name and candidate.is_file()
            and candidate.resolve().is_relative_to(root)
        ]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"Multiple files named {value!r} under {root}. Specify a relative path in split_files.")
    raise FileNotFoundError(f"Source path does not exist: {path}")


def _iter_source_files(path, split_files):
    if split_files is None and all(
        (path / split).is_dir() and (path / split).resolve().is_relative_to(path) for split in SPLITS
    ):
        split_files = {split: split for split in SPLITS}
    if split_files is None:
        if path.is_file():
            yield None, path
        elif path.is_dir():
            seen = set()
            for candidate in _directory_sources(path):
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    yield None, candidate
        else:
            raise FileNotFoundError(f"Dataset path does not exist: {path}")
        return

    if not isinstance(split_files, Mapping) or set(split_files) != set(SPLITS):
        raise ValueError("split_files must specify train, val, and test")
    if not path.is_dir():
        raise NotADirectoryError(f"split_files requires a dataset directory: {path}")
    seen = set()
    for split in SPLITS:
        values = split_files[split]
        values = values if isinstance(values, list) else [values]
        if not values:
            raise ValueError(f"No source paths specified for {split} in {path}")
        for value in values:
            selected = _split_source_path(path, value)
            if selected.is_dir():
                candidates = _directory_sources(selected)
            elif selected.is_file():
                candidates = (selected,)
            else:
                raise ValueError(f"Expected a dataset file or directory: {selected}")
            for candidate in candidates:
                resolved = candidate.resolve()
                if resolved in seen:
                    raise ValueError(f"Source file is listed more than once: {candidate}")
                seen.add(resolved)
                yield split, candidate


def _validate_source_formats(name, files, declared):
    automatic = declared is None or (isinstance(declared, str) and declared.lower() == "auto")
    expected = None if automatic else detect_format(files[0][1], declared)
    for _, path in files:
        # A declared format can supply the type for explicitly selected files with unknown suffixes.
        actual = detect_format(path) if path.suffix[1:].lower() in SUPPORTED_FORMATS else detect_format(path, declared)
        if expected is not None and actual != expected:
            raise DatasetFormatError(f"{name}数据集下，数据类型不统一")
        expected = actual


def _split_boundaries(ratios):
    if not isinstance(ratios, Mapping) or set(ratios) != set(SPLITS):
        raise ValueError("split_ratios must specify train, val, and test")
    values = [ratios[split] for split in SPLITS]
    if (
        any(type(value) not in (int, float) or not 0 < value < 1 for value in values)
        or not math.isclose(sum(values), 1.0, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError("split_ratios must be positive numbers that sum to 1")
    space = 1 << 64
    return int(values[0] * space), int(sum(values[:2]) * space)


def _plan_datasets(config, dataset_path):
    if not isinstance(config, Mapping):
        raise ValueError("The dataset configuration must be a mapping")
    datasets = config.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("The configuration must contain at least one dataset")
    root = Path(dataset_path).expanduser().resolve()
    names = set()
    for options in datasets:
        if not isinstance(options, Mapping):
            raise ValueError("Each dataset must be a mapping")
        name = options.get("name")
        if (
            not isinstance(name, str) or not name or name != name.strip() or name.endswith(".")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        ):
            raise ValueError("Each dataset name must be a valid folder name")
        if name.casefold() in names:
            raise ValueError(f"Duplicate dataset name: {name}")
        names.add(name.casefold())

        path = _resolve_path(root, options.get("path"))
        split_files = options.get("split_files")
        files = list(_iter_source_files(path, split_files))
        _validate_source_formats(name, files, options.get("format"))
        ratios = options.get("split_ratios", config.get("split_ratios", DEFAULT_SPLIT_RATIOS))
        boundaries = _split_boundaries(ratios) if files[0][0] is None else None
        seed = options.get("seed", config.get("seed", 42))
        if type(seed) is not int:
            raise ValueError(f"{name}: seed must be an integer")
        rows_per_shard = options.get("rows_per_shard", config.get("rows_per_shard", 65536))
        row_group_size = options.get("row_group_size", config.get("row_group_size", 1024))
        for key, limit in (("rows_per_shard", rows_per_shard), ("row_group_size", row_group_size)):
            if type(limit) is not int or limit < 1:
                raise ValueError(f"{name}: {key} must be a positive integer")
        reader_options = dict(options)
        for key in ("name", "path", "split_files", "split_ratios", "seed", "rows_per_shard", "row_group_size"):
            reader_options.pop(key, None)
        yield _DatasetPlan(name, path, reader_options, files, seed, boundaries, rows_per_shard, row_group_size)


def iter_dataset_sources(config, dataset_path) -> Iterator[tuple[str, str | None, Path, dict]]:
    """Yield the local files selected by the configuration with their reader options."""
    for plan in _plan_datasets(config, dataset_path):
        for split, path in plan.files:
            yield plan.name, split, path, plan.options


class _ShardWriter:
    """Buffer a row group and keep at most one Parquet shard open."""

    def __init__(self, directory, rows_per_shard, row_group_size, schema):
        self.directory = directory
        self.rows_per_shard = rows_per_shard
        self.row_group_size = row_group_size
        self.files = []
        self.rows = 0
        self._part_rows = 0
        self._schema = schema
        self._pending = {name: [] for name in schema.names}
        self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None and self._pending["text"]:
                self._flush()
        finally:
            self._close_shard()

    def add(self, record):
        self._pending["text"].append(record.text)
        if "turns" in self._pending:
            self._pending["turns"].append(record.turns)
        if len(self._pending["text"]) >= min(self.row_group_size, self.rows_per_shard - self._part_rows):
            self._flush()

    def _flush(self):
        if self._writer is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"part-{len(self.files):05d}.parquet"
            self._writer = pq.ParquetWriter(
                path, self._schema, compression="zstd", compression_level=3,
                use_dictionary=False, write_statistics=False,
            )
            self.files.append(path)
        table = pa.Table.from_pydict(self._pending, schema=self._schema)
        self._writer.write_table(table, row_group_size=self.row_group_size)
        count = table.num_rows
        for column in self._pending.values():
            column.clear()
        self._part_rows += count
        self.rows += count
        if self._part_rows == self.rows_per_shard:
            self._close_shard()

    def _close_shard(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None
            self._part_rows = 0


def _choose_split(text, seed_key, boundaries):
    digest = hashlib.blake2b(text.encode("utf-8"), key=seed_key, digest_size=8).digest()
    score = int.from_bytes(digest, "big")
    if score < boundaries[0]:
        return "train"
    if score < boundaries[1]:
        return "val"
    return "test"


def _convert_file(job):
    seed_key = hashlib.sha256(str(job.seed).encode("ascii")).digest()
    errors = []
    read = skipped = 0
    schema = DIALOGUE_SCHEMA if job.preserve_turns else TEXT_SCHEMA
    with ExitStack() as stack:
        writers = {
            split: stack.enter_context(_ShardWriter(
                job.directory / split, job.rows_per_shard, job.row_group_size, schema,
            ))
            for split in ((job.split,) if job.split else SPLITS)
        }
        for record in iter_records(job.path, job.options):
            read += 1
            if record.fatal:
                raise ValueError(f"{job.path}:{record.position or '?'}: {record.error}")
            if record.error or not record.text:
                skipped += 1
                if len(errors) < 10:
                    errors.append({"position": record.position, "error": record.error or "Empty text"})
                continue
            split = job.split or _choose_split(record.text, seed_key, job.boundaries)
            writers[split].add(record)
    return {
        "path": str(job.path),
        "split": job.split,
        "rows_read": read,
        "rows_skipped": skipped,
        "errors": errors,
        "shards": {split: (writer.rows, writer.files) for split, writer in writers.items()},
    }


def _finalize_dataset(plan, results, directory):
    split_info = {split: {"rows": 0, "shards": []} for split in SPLITS}
    for result in results:
        for split, (rows, shards) in result.pop("shards").items():
            info = split_info[split]
            info["rows"] += rows
            for shard in shards:
                relative = Path(split) / f"part-{len(info['shards']):05d}.parquet"
                target = directory / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shard.rename(target)
                info["shards"].append(relative.as_posix())
    empty_splits = [split for split in SPLITS if split_info[split]["rows"] == 0]
    if empty_splits:
        raise ValueError(
            f"{plan.name}: no usable records in {', '.join(empty_splits)}. "
            "Check the inputs or adjust the split ratios for unsplit data."
        )

    manifest = {
        "name": plan.name,
        "source": str(plan.path),
        "seed": plan.seed,
        "rows_read": sum(result["rows_read"] for result in results),
        "rows_skipped": sum(result["rows_skipped"] for result in results),
        "splits": split_info,
        "files": results,
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return manifest


def _check_destinations(plans, output_dir):
    for plan in plans:
        destination = output_dir / plan.name
        if destination.is_symlink() or (
            destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
        ):
            raise FileExistsError(f"Dataset output already exists: {destination}")


def convert_datasets(config, dataset_path, output_dir, workers=1, *, preserve_turns=False) -> list[dict]:
    """Convert selected files and publish one completed directory per dataset."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    plans = list(_plan_datasets(config, dataset_path))
    output = Path(output_dir).expanduser().resolve()
    for plan in plans:
        if plan.path.is_dir() and output.is_relative_to(plan.path):
            raise ValueError(f"Output directory is inside dataset input: {plan.path}")
    output.mkdir(parents=True, exist_ok=True)
    _check_destinations(plans, output)

    with TemporaryDirectory(prefix=".convert-", dir=output) as temporary:
        stage = Path(temporary)
        jobs = [
            _FileJob(
                path, split, stage / "jobs" / str(index) / str(file_index), plan.options,
                plan.seed, plan.boundaries, plan.rows_per_shard, plan.row_group_size,
                preserve_turns and plan.options.get("record_type") == "dialogue_turns",
            )
            for index, plan in enumerate(plans)
            for file_index, (split, path) in enumerate(plan.files)
        ]
        if workers == 1 or len(jobs) == 1:
            results = [_convert_file(job) for job in jobs]
        else:
            with ProcessPoolExecutor(
                max_workers=min(workers, len(jobs)), mp_context=get_context("spawn"),
            ) as pool:
                results = list(pool.map(_convert_file, jobs))

        manifests = []
        offset = 0
        for plan in plans:
            end = offset + len(plan.files)
            manifests.append(_finalize_dataset(plan, results[offset:end], stage / "datasets" / plan.name))
            offset = end
        with FileLock(output / ".nanochat-convert.lock"):
            _check_destinations(plans, output)
            for plan in plans:
                (stage / "datasets" / plan.name).rename(output / plan.name)

    return manifests
