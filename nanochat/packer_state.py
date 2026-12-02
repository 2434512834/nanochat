"""Versioned, fail-closed snapshots for the best-fit pretraining packer.

The live packer stores documents as immutable tuples while snapshot mode is
enabled.  A batch snapshot therefore only copies the bounded outer buffer
tuple; it never deep-copies every token on every yield.  Deserialization still
validates every token once before the state is trusted.
"""

import os
from collections.abc import Mapping, Sequence
from math import isclose

EXACT_SNAPSHOT_MODE = "exact_snapshot"
EXACT_SNAPSHOT_SCHEMA = "nanochat.dataloader_snapshot.v2"
EXACT_RESUME_CONTRACT_SCHEMA = "nanochat.dataloader_resume.v3"
COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM = "compact_weighted_feistel_v1"

_RESUME_CONTRACT_FIELDS = frozenset(
    {
        "schema",
        "split",
        "input_format",
        "batch_size",
        "sequence_len",
        "buffer_size",
        "crop_policy",
        "tokenizer_batch_size",
        "world_size",
        "rank",
        "tokenizer_threads",
        "bos_token_id",
        "data_dir",
        "parquet_paths",
        "parquet_path_weights",
        "data_order_seed",
        "data_order_algorithm",
    }
)
_NEW_LINEAGE_GUIDANCE = (
    "Old or incomplete dataloader state is intentionally incompatible; "
    "start a new training lineage."
)

_COUNTER_NAMES = (
    "loaded_tokens",
    "trained_tokens",
    "cropped_tokens",
    "inserted_bos_tokens",
    "source_batches_read",
    "documents_loaded",
)
_CURSOR_NAMES = ("pq_idx", "rg_idx", "epoch", "global_rg_position")


def _require_int(value, source, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{source} must be an integer >= {minimum}")
    return value


def freeze_token_document(tokens, *, bos_token_id, source):
    """Validate one tokenizer result and make it safe for shallow snapshots."""
    if not isinstance(tokens, Sequence) or isinstance(tokens, (str, bytes, bytearray)):
        raise TypeError(f"{source} must be a token sequence")
    frozen = tuple(tokens)
    if not frozen:
        raise ValueError(f"{source} must not be empty")
    for token in frozen:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError(f"{source} must contain non-negative integer token ids")
    if frozen[0] != bos_token_id:
        raise ValueError(f"{source} must start with BOS {bos_token_id}, got {frozen[0]}")
    return frozen


def snapshot_document_buffer(doc_buffer):
    """Take a bounded shallow snapshot of an immutable document buffer."""
    if not isinstance(doc_buffer, list):
        raise TypeError("live document buffer must be a list")
    if any(not isinstance(document, tuple) for document in doc_buffer):
        raise RuntimeError(
            "exact snapshot mode requires immutable tuple documents in the live buffer"
        )
    return tuple(doc_buffer)


def _validated_cursor(value):
    if not isinstance(value, Mapping):
        raise TypeError("exact snapshot resume state is missing upstream_cursor")
    return {
        "pq_idx": _require_int(value.get("pq_idx"), "upstream_cursor.pq_idx"),
        "rg_idx": _require_int(value.get("rg_idx"), "upstream_cursor.rg_idx"),
        "epoch": _require_int(value.get("epoch"), "upstream_cursor.epoch", minimum=1),
        "global_rg_position": _require_int(
            value.get("global_rg_position"),
            "upstream_cursor.global_rg_position",
        ),
    }


def _validate_cursor_rank(cursor, contract, *, source):
    if cursor["global_rg_position"] % contract["world_size"] != contract["rank"]:
        raise ValueError(
            f"{source} upstream cursor does not belong to the contract rank/world-size"
        )


def _validated_counters(value):
    counters = {}
    for name in _COUNTER_NAMES:
        counters[name] = _require_int(value.get(name), f"dataloader snapshot {name}")
    return counters


def _canonical_contract(value, *, source):
    """Validate the sole current resume contract and normalize JSON containers."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{source} is missing resume_contract. {_NEW_LINEAGE_GUIDANCE}")
    contract = dict(value)
    if contract.get("schema") != EXACT_RESUME_CONTRACT_SCHEMA:
        raise ValueError(
            f"{source} resume contract schema {contract.get('schema')!r} is unsupported; "
            f"required={EXACT_RESUME_CONTRACT_SCHEMA!r}. {_NEW_LINEAGE_GUIDANCE}"
        )
    if contract.get("data_order_algorithm") != COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM:
        raise ValueError(
            f"{source} data-order algorithm "
            f"{contract.get('data_order_algorithm')!r} is unsupported; "
            f"required={COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM!r}. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )
    actual_fields = set(contract)
    if actual_fields != _RESUME_CONTRACT_FIELDS:
        missing = sorted(_RESUME_CONTRACT_FIELDS - actual_fields)
        unexpected = sorted(actual_fields - _RESUME_CONTRACT_FIELDS)
        raise ValueError(
            f"{source} resume contract fields are incompatible: "
            f"missing={missing}, unexpected={unexpected}. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )

    if contract["split"] not in {"train", "val"}:
        raise ValueError(f"{source} resume_contract.split must be 'train' or 'val'")
    if contract["input_format"] != "raw_text_parquet":
        raise ValueError(f"{source} resume_contract.input_format must be 'raw_text_parquet'")
    for field, minimum in (
        ("batch_size", 1),
        ("sequence_len", 2),
        ("buffer_size", 1),
        ("tokenizer_batch_size", 1),
        ("world_size", 1),
        ("rank", 0),
        ("tokenizer_threads", 1),
        ("bos_token_id", 0),
    ):
        _require_int(
            contract[field],
            f"{source} resume_contract.{field}",
            minimum=minimum,
        )
    if contract["rank"] >= contract["world_size"]:
        raise ValueError(f"{source} resume_contract.rank must be smaller than world_size")
    if contract["crop_policy"] not in {"shortest", "carry_remainder"}:
        raise ValueError(f"{source} resume_contract.crop_policy is unsupported")
    data_order_seed = contract["data_order_seed"]
    if isinstance(data_order_seed, bool) or not isinstance(data_order_seed, int):
        raise ValueError(
            f"{source} resume_contract.data_order_seed must be an explicit integer. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )

    parquet_paths = contract.get("parquet_paths")
    if (
        not isinstance(parquet_paths, (list, tuple))
        or not parquet_paths
        or any(
            not isinstance(path, str)
            or not path
            or not os.path.isabs(path)
            or os.path.normpath(path) != path
            for path in parquet_paths
        )
        or len(set(parquet_paths)) != len(parquet_paths)
    ):
        raise ValueError(
            f"{source} resume_contract.parquet_paths must be a non-empty, "
            "duplicate-free list of normalized absolute paths. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )
    contract["parquet_paths"] = list(parquet_paths)

    parquet_path_weights = contract.get("parquet_path_weights")
    if (
        not isinstance(parquet_path_weights, (list, tuple))
        or len(parquet_path_weights) != len(parquet_paths)
        or any(
            isinstance(weight, bool) or not isinstance(weight, int) or not 1 <= weight <= 1000
            for weight in parquet_path_weights
        )
    ):
        raise ValueError(
            f"{source} resume_contract.parquet_path_weights must explicitly "
            "contain one integer in [1, 1000] per parquet path. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )
    contract["parquet_path_weights"] = list(parquet_path_weights)

    data_dir = contract.get("data_dir")
    if data_dir is not None and (
        not isinstance(data_dir, str)
        or not data_dir
        or not os.path.isabs(data_dir)
        or os.path.normpath(data_dir) != data_dir
    ):
        raise ValueError(
            f"{source} resume_contract.data_dir must be null or a normalized absolute path"
        )
    return contract


def _validate_contract(saved_contract, expected_contract):
    saved_contract = _canonical_contract(saved_contract, source="checkpoint")
    expected_contract = _canonical_contract(expected_contract, source="runtime")
    for key, label in (
        ("world_size", "world-size"),
        ("rank", "rank"),
        ("batch_size", "batch-size"),
        ("sequence_len", "sequence-length"),
        ("data_order_seed", "seed"),
    ):
        if saved_contract.get(key) != expected_contract.get(key):
            raise ValueError(
                f"exact snapshot resume {label} mismatch: "
                f"checkpoint={saved_contract.get(key)!r}, "
                f"runtime={expected_contract.get(key)!r}. "
                f"{_NEW_LINEAGE_GUIDANCE}"
            )
    if saved_contract != expected_contract:
        raise ValueError(
            "exact snapshot resume contract mismatch; split, input format, "
            "crop policy, buffer, tokenizer settings, explicit path weights, "
            "and data source must remain frozen. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )
    return expected_contract


def build_exact_snapshot_state(
    *,
    resume_contract,
    upstream_cursor,
    doc_buffer,
    overlap_flags=None,
    yield_index,
    counters,
):
    """Build an exact, serializable state without copying buffered token arrays."""
    checked_contract = _canonical_contract(resume_contract, source="runtime")
    cursor = _validated_cursor(upstream_cursor)
    _validate_cursor_rank(cursor, checked_contract, source="runtime snapshot")
    frozen_buffer = snapshot_document_buffer(doc_buffer)
    checked_counters = _validated_counters(counters)
    checked_yield_index = _require_int(yield_index, "dataloader snapshot yield_index")
    batch_size = checked_contract["batch_size"]
    sequence_len = checked_contract["sequence_len"]
    expected_trained_tokens = checked_yield_index * batch_size * sequence_len
    if checked_counters["trained_tokens"] != expected_trained_tokens:
        raise RuntimeError(
            "live dataloader counters are inconsistent: "
            f"trained_tokens={checked_counters['trained_tokens']}, "
            f"expected={expected_trained_tokens}"
        )
    state = {
        "snapshot_schema": EXACT_SNAPSHOT_SCHEMA,
        "resume_mode": EXACT_SNAPSHOT_MODE,
        "resume_contract": checked_contract,
        "batch_size": batch_size,
        "sequence_len": sequence_len,
        "yield_index": checked_yield_index,
        "upstream_cursor": cursor,
        "doc_buffer": frozen_buffer,
        **cursor,
        **checked_counters,
    }
    if overlap_flags is not None:
        state["overlap_flags"] = tuple(overlap_flags)
    state["crop_policy"] = checked_contract["crop_policy"]
    state["crop_ratio"] = (
        checked_counters["cropped_tokens"] / checked_counters["loaded_tokens"]
        if checked_counters["loaded_tokens"]
        else 0.0
    )
    return state


def restore_exact_snapshot_state(
    state,
    *,
    expected_contract,
    bos_token_id,
):
    """Validate an exact snapshot and return immutable packer runtime state."""
    if not isinstance(state, Mapping):
        raise TypeError("dataloader resume_state_dict must be a dictionary or null")
    if state.get("resume_mode") != EXACT_SNAPSHOT_MODE:
        raise ValueError(
            f"resume_mode={state.get('resume_mode')!r} is unsupported; "
            f"required={EXACT_SNAPSHOT_MODE!r}. {_NEW_LINEAGE_GUIDANCE}"
        )
    if state.get("snapshot_schema") != EXACT_SNAPSHOT_SCHEMA:
        raise ValueError(
            f"snapshot schema {state.get('snapshot_schema')!r} is unsupported; "
            f"required={EXACT_SNAPSHOT_SCHEMA!r}. {_NEW_LINEAGE_GUIDANCE}"
        )
    checked_contract = _validate_contract(
        state.get("resume_contract"),
        expected_contract,
    )

    batch_size = _require_int(
        state.get("batch_size"),
        "dataloader snapshot batch_size",
        minimum=1,
    )
    sequence_len = _require_int(
        state.get("sequence_len"),
        "dataloader snapshot sequence_len",
        minimum=1,
    )
    if batch_size != checked_contract["batch_size"]:
        raise ValueError(
            f"exact snapshot resume batch-size mismatch: checkpoint={batch_size}, "
            f"runtime={checked_contract['batch_size']}"
        )
    if sequence_len != checked_contract["sequence_len"]:
        raise ValueError(
            f"exact snapshot resume sequence-length mismatch: checkpoint={sequence_len}, "
            f"runtime={checked_contract['sequence_len']}"
        )

    yield_index = _require_int(
        state.get("yield_index"),
        "dataloader snapshot yield_index",
    )
    counters = _validated_counters(state)
    expected_trained_tokens = yield_index * batch_size * sequence_len
    if counters["trained_tokens"] != expected_trained_tokens:
        raise ValueError("exact snapshot trained_tokens disagrees with yield_index and fixed shape")

    cursor = _validated_cursor(state.get("upstream_cursor"))
    _validate_cursor_rank(cursor, checked_contract, source="exact snapshot")
    for name in _CURSOR_NAMES:
        if state.get(name) != cursor[name]:
            raise ValueError(f"exact snapshot top-level {name} disagrees with upstream_cursor")

    raw_buffer = state.get("doc_buffer")
    if not isinstance(raw_buffer, (list, tuple)):
        raise TypeError("exact snapshot resume state is missing doc_buffer")
    maximum_documents = (
        checked_contract["buffer_size"] + checked_contract["tokenizer_batch_size"] - 1
    )
    if len(raw_buffer) > maximum_documents:
        raise ValueError(
            "exact snapshot doc_buffer exceeds the contract bound: "
            f"{len(raw_buffer)} > {maximum_documents}"
        )
    doc_buffer = tuple(
        freeze_token_document(
            document,
            bos_token_id=bos_token_id,
            source=f"doc_buffer[{index}]",
        )
        for index, document in enumerate(raw_buffer)
    )
    overlap_flags = state.get("overlap_flags")
    if "overlap_flags" in state and (
        not isinstance(overlap_flags, (list, tuple))
        or len(overlap_flags) != len(doc_buffer)
        or any(type(flag) is not bool or (flag and len(doc) < 3)
               for flag, doc in zip(overlap_flags, doc_buffer))
        or (checked_contract["crop_policy"] != "carry_remainder" and any(overlap_flags))
    ):
        raise ValueError("exact snapshot has invalid overlap_flags")
    if counters["documents_loaded"] < len(doc_buffer):
        raise ValueError(
            "exact snapshot documents_loaded is smaller than the buffered document count"
        )
    if counters["source_batches_read"] < 1:
        raise ValueError("exact snapshot must include at least one upstream source batch")
    if counters["source_batches_read"] > counters["documents_loaded"]:
        raise ValueError("exact snapshot source_batches_read exceeds documents_loaded")

    crop_ratio = state.get("crop_ratio")
    expected_crop_ratio = (
        counters["cropped_tokens"] / counters["loaded_tokens"] if counters["loaded_tokens"] else 0.0
    )
    if (
        isinstance(crop_ratio, bool)
        or not isinstance(crop_ratio, (int, float))
        or not isclose(float(crop_ratio), expected_crop_ratio, rel_tol=0.0, abs_tol=1e-15)
    ):
        raise ValueError("exact snapshot crop_ratio disagrees with its token counters")
    if state.get("crop_policy") != checked_contract["crop_policy"]:
        raise ValueError("exact snapshot crop_policy disagrees with its resume contract")

    return {
        "upstream_cursor": cursor,
        "doc_buffer": doc_buffer,
        "overlap_flags": overlap_flags,
        "yield_index": yield_index,
        "counters": counters,
    }
