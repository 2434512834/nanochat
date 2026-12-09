"""
Base class for all Tasks.
A Task is basically a dataset of conversations, together with some
metadata and often also evaluation criteria.
Example tasks: MMLU, ARC-Easy, ARC-Challenge, HumanEval, SmolTalk.
"""

import csv
import hashlib
import json
import random
import re
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.fingerprints import canonical_json_bytes
from nanochat.runtime.paths import get_base_dir

HUB_DATA_CONTRACT_SCHEMA = "nanochat.hub_dataset_content.v1"
SFT_DATA_CONTRACT_SCHEMA = "nanochat.sft_data_contract.v2"
TASK_DATA_MANIFEST_SCHEMA = "nanochat.task_data_manifest.v1"
_TASK_COMPONENT_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")


def read_jsonl_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_csv_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _stable_file_contract(path, *, read_payload=False):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"task data file must be a regular non-symlink file: {path}")
    before = path.stat(follow_symlinks=False)
    digest = hashlib.sha256()
    payload_parts = [] if read_payload else None
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            if payload_parts is not None:
                payload_parts.append(chunk)
    after = path.stat(follow_symlinks=False)
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    after_identity = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if before_identity != after_identity:
        raise RuntimeError(f"task data file changed while hashing: {path}")
    contract = {
        "filename": path.name,
        "bytes": after.st_size,
        "sha256": digest.hexdigest(),
    }
    payload = b"".join(payload_parts) if payload_parts is not None else None
    return contract, after_identity, payload


def _manifest_filename(entry, source):
    declared = None
    if isinstance(entry, str):
        filename = entry
    elif isinstance(entry, dict) and set(entry) == {"filename", "bytes", "sha256"}:
        filename = entry["filename"]
        declared = dict(entry)
    else:
        raise ValueError(
            f"{source}: each task manifest entry must be a filename or "
            "an exact filename/bytes/sha256 object"
        )
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"{source}: task manifest filename must be non-empty text")
    parsed = PurePosixPath(filename)
    if (
        parsed.is_absolute()
        or len(parsed.parts) != 1
        or parsed.name != filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or not filename.endswith(".parquet")
    ):
        raise ValueError(f"{source}: unsafe task manifest path: {filename!r}")
    if declared is not None:
        byte_count = declared["bytes"]
        digest = declared["sha256"]
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
            raise ValueError(f"{source}: {filename} bytes must be a positive integer")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"{source}: {filename} sha256 is invalid")
    return filename, declared


def _parse_task_manifest(payload, source):
    if isinstance(payload, list):
        entries = payload
    elif (
        isinstance(payload, dict)
        and payload.get("schema") == TASK_DATA_MANIFEST_SCHEMA
        and set(payload) == {"schema", "files"}
        and isinstance(payload.get("files"), list)
    ):
        entries = payload["files"]
    else:
        raise ValueError(
            f"{source}: task manifest must be a filename list or {TASK_DATA_MANIFEST_SCHEMA} object"
        )
    if not entries:
        raise ValueError(f"{source}: task manifest must contain at least one parquet shard")
    normalized = [_manifest_filename(entry, source) for entry in entries]
    filenames = [filename for filename, _declared in normalized]
    if len(filenames) != len(set(filenames)):
        raise ValueError(f"{source}: task manifest contains duplicate shard filenames")
    return normalized


def _safe_task_component(value, label):
    if (
        not isinstance(value, str)
        or not _TASK_COMPONENT_RE.fullmatch(value)
        or value in {".", ".."}
        or ".." in value
    ):
        raise ValueError(f"unsafe {label}: {value!r}")
    return value


def _safe_task_repo_id(repo_id):
    if not isinstance(repo_id, str) or not repo_id or len(repo_id) > 96:
        raise ValueError("dataset repo id must be non-empty text of at most 96 characters")
    parts = repo_id.split("/")
    if len(parts) != 2:
        raise ValueError("dataset repo id must have the form namespace/name")
    normalized = [_safe_task_component(part, "dataset repo component") for part in parts]
    if any("--" in part for part in normalized):
        raise ValueError(f"unsafe dataset repo id: {repo_id!r}")
    return "/".join(normalized)


def hub_task_data_directory(repo_id, subset="default", split="train"):
    """Return the canonical local cache directory for one Hub dataset split."""
    repo_id = _safe_task_repo_id(repo_id)
    subset = _safe_task_component(subset, "dataset subset")
    split = _safe_task_component(split, "dataset split")
    base_dir = Path(get_base_dir()).resolve()
    raw_task_root = base_dir / "task_data"
    if raw_task_root.is_symlink():
        raise ValueError(f"task_data root must not be a symlink: {raw_task_root}")
    task_root = raw_task_root.resolve()
    slug = _safe_task_component(repo_id.replace("/", "--"), "dataset slug")
    raw_shards_dir = task_root / slug / subset / split
    for candidate in (task_root / slug, task_root / slug / subset, raw_shards_dir):
        if candidate.is_symlink():
            raise ValueError(f"task dataset path must not contain symlinks: {candidate}")
    resolved = raw_shards_dir.resolve()
    try:
        resolved.relative_to(task_root)
    except ValueError as exc:
        raise ValueError(f"task dataset directory escapes task_data root: {resolved}") from exc
    return raw_shards_dir


def _directory_identity(path):
    stat = path.stat(follow_symlinks=False)
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def _inspect_hub_dataset_snapshot(repo_id, subset, split, *, read_tables, data_dir=None):
    repo_id = _safe_task_repo_id(repo_id)
    canonical_dir = hub_task_data_directory(repo_id, subset, split)
    raw_shards_dir = canonical_dir if data_dir is None else Path(data_dir)
    subset = _safe_task_component(subset, "dataset subset")
    split = _safe_task_component(split, "dataset split")
    if raw_shards_dir.is_symlink():
        raise ValueError(f"task dataset directory must not be a symlink: {raw_shards_dir}")
    try:
        shards_dir = raw_shards_dir.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Local dataset cache not found: {raw_shards_dir / 'manifest.json'}. "
            "Prepare the parquet files and manifest.json before running this task."
        ) from exc
    task_root = (Path(get_base_dir()).resolve() / "task_data").resolve()
    try:
        shards_dir.relative_to(task_root)
    except ValueError as exc:
        raise ValueError(f"task dataset directory escapes task_data root: {shards_dir}") from exc
    if not shards_dir.is_dir():
        raise ValueError(f"task dataset path must be a directory: {shards_dir}")
    directory_identity = _directory_identity(shards_dir)
    manifest_path = shards_dir / "manifest.json"
    manifest_contract, manifest_identity, manifest_bytes = _stable_file_contract(
        manifest_path,
        read_payload=True,
    )
    if manifest_bytes is None:
        raise RuntimeError(f"task dataset manifest payload was not read: {manifest_path}")
    try:
        manifest_payload = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid task dataset manifest {manifest_path}: {exc}") from exc
    manifest_entries = _parse_task_manifest(manifest_payload, str(manifest_path))
    filenames = [filename for filename, _declared in manifest_entries]
    expected_files = {"manifest.json", *filenames}
    children = tuple(shards_dir.iterdir())
    invalid_children = [path.name for path in children if path.is_symlink() or not path.is_file()]
    if invalid_children:
        raise ValueError(
            f"{manifest_path}: task cache children must be regular non-symlink files: "
            f"{sorted(invalid_children)}"
        )
    actual_files = {path.name for path in children}
    if actual_files != expected_files:
        raise ValueError(
            f"{manifest_path}: task cache file set mismatch: "
            f"missing={sorted(expected_files - actual_files)}, "
            f"unexpected={sorted(actual_files - expected_files)}"
        )

    before = []
    tables = []
    rows = 0
    for filename, declared in manifest_entries:
        shard_path = shards_dir / filename
        contract, identity, _payload = _stable_file_contract(shard_path)
        if declared is not None and contract != declared:
            raise ValueError(f"{manifest_path}: declared content identity differs for {filename}")
        before.append((contract, identity))
        if read_tables:
            table = pq.read_table(shard_path)
            if table.num_rows <= 0 or table.num_columns <= 0:
                raise ValueError(f"task parquet shard must be non-empty: {shard_path}")
            tables.append(table)
            rows += table.num_rows
        else:
            parquet = pq.ParquetFile(shard_path)
            try:
                if parquet.metadata.num_rows <= 0 or parquet.metadata.num_columns <= 0:
                    raise ValueError(f"task parquet shard must be non-empty: {shard_path}")
                rows += parquet.metadata.num_rows
            finally:
                parquet.close()
    after = [_stable_file_contract(shards_dir / filename)[:2] for filename in filenames]
    if before != after:
        raise RuntimeError(f"task parquet corpus changed while loading: {shards_dir}")
    final_manifest_contract, final_manifest_identity, final_manifest_bytes = _stable_file_contract(
        manifest_path,
        read_payload=True,
    )
    if (
        final_manifest_contract != manifest_contract
        or final_manifest_identity != manifest_identity
        or final_manifest_bytes != manifest_bytes
    ):
        raise RuntimeError(f"task manifest changed while loading: {manifest_path}")
    final_children = tuple(shards_dir.iterdir())
    final_files = {path.name for path in final_children}
    if (
        any(path.is_symlink() or not path.is_file() for path in final_children)
        or final_files != expected_files
        or _directory_identity(shards_dir) != directory_identity
    ):
        raise RuntimeError(f"task cache file set changed while loading: {shards_dir}")

    identity = {
        "schema": HUB_DATA_CONTRACT_SCHEMA,
        "repo_id": repo_id,
        "subset": subset,
        "split": split,
        "manifest": manifest_contract,
        "shards": [contract for contract, _identity in before],
        "rows": rows,
    }
    identity["fingerprint"] = hashlib.sha256(
        canonical_json_bytes(identity, ensure_ascii=False)
    ).hexdigest()
    table = pa.concat_tables(tables) if read_tables else None
    return table, identity


def validate_hub_task_data_directory(
    data_dir,
    *,
    repo_id,
    subset="default",
    split="train",
):
    """Authenticate a local Hub task cache without materializing all rows."""
    _table, identity = _inspect_hub_dataset_snapshot(
        repo_id,
        subset,
        split,
        read_tables=False,
        data_dir=data_dir,
    )
    return identity


def _load_hub_dataset_snapshot(repo_id, subset, split):
    return _inspect_hub_dataset_snapshot(repo_id, subset, split, read_tables=True)


class HubDataset:
    """
    Minimal stand-in for a HuggingFace datasets Dataset: wraps a pyarrow
    Table and offers lazy row access and a seeded shuffle.
    """

    def __init__(self, table, permutation=None, content_contract=None):
        self.table = table
        self.permutation = permutation
        self.content_contract = content_contract

    def __len__(self):
        return self.table.num_rows

    def shuffle(self, seed):
        # matches datasets.Dataset.shuffle(seed=seed) exactly, row order comes out identical
        permutation = np.random.default_rng(seed).permutation(len(self))
        return HubDataset(self.table, permutation, self.content_contract)

    def __getitem__(self, index):
        physical_index = index if self.permutation is None else int(self.permutation[index])
        return {
            column: self.table[column][physical_index].as_py() for column in self.table.column_names
        }


def load_hub_dataset(repo_id, subset="default", split="train"):
    """
    Minimal stand-in for HuggingFace datasets.load_dataset(repo_id, subset, split=split).
    Load a previously prepared local Hugging Face parquet cache.
    """
    table, content_contract = _load_hub_dataset_snapshot(repo_id, subset, split)
    return HubDataset(table, content_contract=content_contract)


def collect_hub_dataset_contracts(*datasets):
    """Collect unique built-in parquet identities through task/mixture views."""
    contracts = {}
    visited = set()

    def visit(dataset):
        if dataset is None or id(dataset) in visited:
            return
        visited.add(id(dataset))
        contract = getattr(dataset, "content_contract", None)
        if isinstance(contract, dict) and contract.get("schema") == HUB_DATA_CONTRACT_SCHEMA:
            contracts[contract["fingerprint"]] = contract
        for attribute in ("ds", "task"):
            child = getattr(dataset, attribute, None)
            if child is not None:
                visit(child)
        tasks = getattr(dataset, "tasks", None)
        if isinstance(tasks, (list, tuple)):
            for child in tasks:
                visit(child)

    for dataset in datasets:
        visit(dataset)
    return sorted(
        contracts.values(),
        key=lambda item: (item["repo_id"], item["subset"], item["split"], item["fingerprint"]),
    )


def build_sft_data_contract(
    *, builtin_contracts=(), audit_contract=None, plugin_contract=None, mixture_contract=None
):
    """Build one stable, non-empty identity for every SFT input component."""
    components = {}
    builtin_contracts = list(builtin_contracts or ())
    if builtin_contracts:
        components["builtin_hub_datasets"] = builtin_contracts
    if audit_contract is not None:
        if not isinstance(audit_contract, dict) or not audit_contract:
            raise ValueError("SFT audit data contract must be a non-empty object")
        components["normalized_data_audit"] = audit_contract
    if plugin_contract is not None:
        if not isinstance(plugin_contract, dict) or not plugin_contract:
            raise ValueError("SFT plugin data contract must be a non-empty object")
        components["data_plugin"] = plugin_contract
    if mixture_contract is not None:
        if not isinstance(mixture_contract, dict) or not mixture_contract:
            raise ValueError("SFT mixture contract must be a non-empty object")
        components["mixture"] = mixture_contract
    if not components:
        raise ValueError("SFT data contract cannot be empty")
    contract = {
        "schema": SFT_DATA_CONTRACT_SCHEMA,
        "components": components,
    }
    contract["fingerprint"] = hashlib.sha256(
        canonical_json_bytes(contract, ensure_ascii=False)
    ).hexdigest()
    return contract


def validate_sft_resume_data_contract(checkpoint_contract, runtime_contract):
    """Fail closed for legacy, empty, or changed SFT input identities."""
    if not isinstance(checkpoint_contract, dict) or not checkpoint_contract:
        raise ValueError(
            "SFT resume checkpoint has no authenticated sft_data_contract; "
            "legacy resume is fail-closed"
        )
    if not isinstance(runtime_contract, dict) or not runtime_contract:
        raise ValueError("SFT runtime data contract is empty; refusing resume")
    if checkpoint_contract != runtime_contract:
        raise ValueError("SFT resume data contract differs from the checkpoint")


class Task:
    """
    Base class of a Task. Allows for lightweight slicing of the underlying dataset.
    """

    def __init__(self, start=0, stop=None, step=1):
        # allows a lightweight logical view over a dataset
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError(f"start must be a non-negative integer, got {start!r}")
        if stop is not None and (
            isinstance(stop, bool) or not isinstance(stop, int) or stop < start
        ):
            raise ValueError(f"stop must be None or an integer >= start, got {stop!r}")
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError(f"step must be a positive integer, got {step!r}")
        self.start = start
        self.stop = stop  # could be None here
        self.step = step

    @property
    def eval_type(self):
        # one of 'generative' | 'categorical'
        raise NotImplementedError

    def num_examples(self):
        raise NotImplementedError

    def get_example(self, index):
        raise NotImplementedError

    def __len__(self):
        start = self.start
        stop = self.num_examples() if self.stop is None else min(self.stop, self.num_examples())
        step = self.step
        span = max(0, stop - start)
        return (span + step - 1) // step  # ceil_div(span, step)

    def __getitem__(self, index: int):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"index must be an integer, got {type(index).__name__}")
        if not 0 <= index < len(self):
            raise IndexError(f"task index {index} out of range for length {len(self)}")
        physical_index = self.start + index * self.step
        return self.get_example(physical_index)

    def evaluate(self, problem, completion):
        raise NotImplementedError


class TaskView(Task):
    """Zero-copy logical slice over an already loaded task."""

    def __init__(self, task, **kwargs):
        if not hasattr(task, "__len__") or not hasattr(task, "__getitem__"):
            raise TypeError(f"task must provide __len__ and __getitem__, got {type(task).__name__}")
        super().__init__(**kwargs)
        self.task = task

    @property
    def eval_type(self):
        return self.task.eval_type

    def num_examples(self):
        return len(self.task)

    def get_example(self, index):
        return self.task[index]

    def evaluate(self, problem, completion):
        return self.task.evaluate(problem, completion)

    def reward(self, problem, completion):
        return self.task.reward(problem, completion)


class IndexedTaskView(Task):
    """Logical view over an explicit, immutable set of source row indices."""

    def __init__(self, task, indices):
        if not hasattr(task, "__len__") or not hasattr(task, "__getitem__"):
            raise TypeError(f"task must provide __len__ and __getitem__, got {type(task).__name__}")
        normalized = []
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("indexed task row indices must be integers")
            if not 0 <= index < len(task):
                raise IndexError(f"indexed task row {index} is outside source length {len(task)}")
            normalized.append(index)
        if len(normalized) != len(set(normalized)):
            raise ValueError("indexed task row indices must be unique")
        super().__init__()
        self.task = task
        self.indices = tuple(normalized)

    @property
    def eval_type(self):
        return self.task.eval_type

    def num_examples(self):
        return len(self.indices)

    def get_example(self, index):
        return self.task[self.indices[index]]

    def evaluate(self, problem, completion):
        return self.task.evaluate(problem, completion)

    def reward(self, problem, completion):
        return self.task.reward(problem, completion)


class TaskMixture(Task):
    """
    For SFT Training it becomes useful to train on a mixture of datasets.
    Fun trick: if you wish to oversample any task, just pass it in multiple times in the list.
    """

    def __init__(self, tasks, **kwargs):
        super().__init__(**kwargs)
        # tasks is a list of Task objects
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)
        # Build list of all (task_idx, local_idx) pairs
        self.index_map = []
        for task_idx, task_length in enumerate(self.lengths):
            for local_idx in range(task_length):
                self.index_map.append((task_idx, local_idx))
        # Deterministically shuffle to mix tasks throughout training
        rng = random.Random(42)
        rng.shuffle(self.index_map)
        # Note: this is not the most elegant or best solution, but it's ok for now

    def num_examples(self):
        return self.num_conversations

    def get_example(self, index):
        """
        Access conversations according to a deterministic shuffle of all examples.
        This ensures tasks are mixed throughout training, regardless of dataset size.
        """
        return self._example_with_source(index)[0]

    def _example_with_source(self, index):
        if not 0 <= index < self.num_conversations:
            raise IndexError(
                f"index {index} out of range for mixture with {self.num_conversations} conversations"
            )
        task_idx, local_idx = self.index_map[index]
        return self.tasks[task_idx][local_idx], task_idx

    def example_with_source(self, index):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"index must be an integer, got {type(index).__name__}")
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._example_with_source(self.start + index * self.step)


def render_mc(question, letters, choices):
    """
    The common multiple choice rendering format we will use.

    Note two important design decisions:
    1)
    Bigger models don't care as much, but smaller models prefer to have
    the letter *after* the choice, which results in better binding.
    2)
    There is no whitespace between the delimiter (=) and the letter.
    This is actually critical because the tokenizer has different token ids
    for " A" vs. "A". The assistant responses will be just the letter itself,
    i.e. "A", so it is important that here in the prompt it is the exact same
    token, i.e. "A" with no whitespace before it. Again, bigger models don't care
    about this too much, but smaller models do care about some of these details.
    """
    query = f"Multiple Choice question: {question}\n"
    query += "".join(
        [f"- {choice}={letter}\n" for letter, choice in zip(letters, choices, strict=False)]
    )
    query += "\nRespond only with the letter of the correct answer."
    return query
