"""
Small plugin contract for SFT datasets.

Plugins keep data-source code out of scripts.chat_sft. A plugin builder is a
callable referenced as ``module:function`` and returns either:

- {"train": train_dataset, "val": val_dataset}
- (train_dataset, val_dataset)

Each dataset must implement ``__len__`` and ``__getitem__`` and return
conversation records compatible with ``tokenizer.render_conversation``.
"""

import hashlib
import importlib
import inspect
import json
from pathlib import Path

from nanochat.fingerprints import canonical_json_bytes
from nanochat.data_quality.text_cleaning import semantic_text_key

PLUGIN_DATA_CONTRACT_SCHEMA = "nanochat.sft_data_plugin.v1"
PLUGIN_SPLIT_CONTRACT_SCHEMA = "nanochat.sft_resolved_dataset.v1"


def _stable_code_file(path, module_name):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"data plugin code must be a regular non-symlink file: {path}")
    before = path.stat(follow_symlinks=False)
    payload = path.read_bytes()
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
        raise RuntimeError(f"data plugin code changed while hashing: {path}")
    return {
        "module": module_name,
        "filename": path.name,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


class FrozenPluginDataset:
    """Verify each plugin row against the resolved snapshot when it is used."""

    def __init__(self, dataset, row_digests, content_contract):
        self.dataset = dataset
        self.row_digests = bytes(row_digests)
        self.content_contract = content_contract

    def __len__(self):
        return self.content_contract["records"]

    def __getitem__(self, index):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("data plugin index must be an integer")
        if not 0 <= index < len(self):
            raise IndexError(index)
        if len(self.dataset) != len(self):
            raise RuntimeError("data plugin dataset length changed after its content snapshot")
        row = self.dataset[index]
        try:
            encoded = canonical_json_bytes(row, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"data plugin row {index} changed to invalid data") from exc
        actual_digest = hashlib.sha256(encoded).digest()
        start = index * hashlib.sha256().digest_size
        expected_digest = self.row_digests[start : start + hashlib.sha256().digest_size]
        if actual_digest != expected_digest:
            raise RuntimeError(f"data plugin row {index} changed after its content snapshot")
        return json.loads(encoded)


def parse_plugin_args(raw_items):
    values = {}
    for item in raw_items or []:
        if "=" not in item:
            raise ValueError(f"plugin args must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"plugin arg key cannot be empty: {item!r}")
        values[key] = value
    return values


def _load_builder_and_module(spec):
    if not spec or ":" not in spec:
        raise ValueError("--data-plugin must use module:function syntax")
    module_name, func_name = spec.split(":", 1)
    if not module_name or not func_name:
        raise ValueError("--data-plugin must use module:function syntax")
    module = importlib.import_module(module_name)
    builder = getattr(module, func_name, None)
    if not callable(builder):
        raise ValueError(f"data plugin builder is not callable: {spec}")
    return builder, module


def validate_dataset(dataset, name):
    if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
        raise TypeError(f"data plugin {name} dataset must implement __len__ and __getitem__")
    if len(dataset) <= 0:
        raise ValueError(f"data plugin {name} dataset is empty")
    return dataset


def normalize_plugin_result(result):
    if isinstance(result, dict):
        train = result.get("train")
        val = result.get("val")
    elif isinstance(result, tuple) and len(result) == 2:
        train, val = result
    else:
        raise TypeError(
            "data plugin builder must return {'train': ..., 'val': ...} or (train, val)"
        )
    return validate_dataset(train, "train"), validate_dataset(val, "val")


def snapshot_dataset(dataset, name):
    dataset = validate_dataset(dataset, name)
    row_digests = bytearray()
    digest = hashlib.sha256()
    for index in range(len(dataset)):
        row = dataset[index]
        if not isinstance(row, dict):
            raise TypeError(
                f"data plugin {name} row {index} must be a conversation object, "
                f"got {type(row).__name__}"
            )
        try:
            encoded = canonical_json_bytes(row, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"data plugin {name} row {index} is not finite JSON-compatible data: {exc}"
            ) from exc
        digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
        digest.update(encoded)
        row_digests.extend(hashlib.sha256(encoded).digest())
    contract = {
        "schema": PLUGIN_SPLIT_CONTRACT_SCHEMA,
        "split": name,
        "records": len(dataset),
        "fingerprint": digest.hexdigest(),
    }
    return FrozenPluginDataset(dataset, row_digests, contract), contract


def _frozen_row_hashes(dataset):
    digest_size = hashlib.sha256().digest_size
    return {
        dataset.row_digests[offset : offset + digest_size].hex()
        for offset in range(0, len(dataset.row_digests), digest_size)
    }


def _prompt_hashes(dataset, name):
    hashes = set()
    for index in range(len(dataset)):
        row = dataset[index]
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(
                f"data plugin {name} row {index} must contain a non-empty messages list"
            )
        user_parts = []
        for message_index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError(
                    f"data plugin {name} row {index} message {message_index} must be an object"
                )
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError(
                    f"data plugin {name} row {index} user message {message_index} "
                    "must contain text content"
                )
            user_parts.append(content)
        if not user_parts:
            raise ValueError(f"data plugin {name} row {index} has no user prompt")
        semantic_prompt = semantic_text_key("\n".join(user_parts))
        hashes.add(hashlib.sha256(semantic_prompt.encode("utf-8")).hexdigest())
    return hashes


def _require_disjoint_plugin_splits(train, val):
    row_overlap = _frozen_row_hashes(train) & _frozen_row_hashes(val)
    prompt_overlap = _prompt_hashes(train, "train") & _prompt_hashes(val, "val")
    if row_overlap or prompt_overlap:
        raise ValueError(
            "data plugin train/validation leakage detected: "
            f"exact_rows={len(row_overlap)}, semantic_prompts={len(prompt_overlap)}"
        )
    return {
        "schema": "nanochat.sft_plugin_split_isolation.v1",
        "exact_row_overlap": 0,
        "semantic_prompt_overlap": 0,
    }


def _plugin_code_contract(module, builder):
    candidates = []
    module_path = getattr(module, "__file__", None)
    if module_path:
        candidates.append((module.__name__, module_path))
    builder_module = inspect.getmodule(builder)
    try:
        builder_path = inspect.getsourcefile(builder) or inspect.getfile(builder)
    except TypeError:
        builder_path = None
    if builder_path:
        candidates.append((getattr(builder_module, "__name__", module.__name__), builder_path))
    contracts = {}
    for module_name, raw_path in candidates:
        path = Path(raw_path).resolve()
        contract = _stable_code_file(path, module_name)
        contracts[(module_name, contract["sha256"])] = contract
    if not contracts:
        raise ValueError("data plugin builder has no inspectable module code file")
    return sorted(
        contracts.values(), key=lambda item: (item["module"], item["filename"], item["sha256"])
    )


def build_plugin_datasets_with_contract(spec, raw_args=None):
    builder, module = _load_builder_and_module(spec)
    plugin_args = parse_plugin_args(raw_args)
    code_before = _plugin_code_contract(module, builder)
    train, val = normalize_plugin_result(builder(**plugin_args))
    frozen_train, train_contract = snapshot_dataset(train, "train")
    frozen_val, val_contract = snapshot_dataset(val, "val")
    split_isolation = _require_disjoint_plugin_splits(frozen_train, frozen_val)
    code_after = _plugin_code_contract(module, builder)
    if code_after != code_before:
        raise RuntimeError("data plugin module code changed while resolving datasets")
    identity = {
        "schema": PLUGIN_DATA_CONTRACT_SCHEMA,
        "spec": spec,
        "arguments": plugin_args,
        "code": code_before,
        "train": train_contract,
        "val": val_contract,
        "split_isolation": split_isolation,
    }
    identity["fingerprint"] = hashlib.sha256(
        canonical_json_bytes(identity, ensure_ascii=False)
    ).hexdigest()
    return frozen_train, frozen_val, identity
