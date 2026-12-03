"""Versioned per-rank dataloader state stored in training checkpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from nanochat.packing.packer_state import (
    COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM,
    EXACT_RESUME_CONTRACT_SCHEMA,
    EXACT_SNAPSHOT_MODE,
)

RANKED_DATALOADER_STATE_SCHEMA = "nanochat.dataloader_state_by_rank.v2"
_CROSS_RANK_FIELDS = ("resume_mode", "batch_size", "sequence_len", "yield_index")
_NEW_LINEAGE_GUIDANCE = (
    "Old dataloader checkpoint envelopes are intentionally incompatible; "
    "start a new training lineage."
)


def _require_rank_state(state, rank, world_size):
    if not isinstance(state, Mapping):
        raise ValueError(f"dataloader state for rank {rank} must be an object")
    mode = state.get("resume_mode")
    if mode != EXACT_SNAPSHOT_MODE:
        raise ValueError(
            f"dataloader state for rank {rank} has unsupported resume_mode "
            f"{mode!r}; required={EXACT_SNAPSHOT_MODE!r}. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )
    contract = state.get("resume_contract")
    if not isinstance(contract, Mapping):
        raise ValueError(f"dataloader state for rank {rank} has no resume_contract")
    if contract.get("schema") != EXACT_RESUME_CONTRACT_SCHEMA:
        raise ValueError(
            f"dataloader state for rank {rank} has unsupported resume contract "
            f"{contract.get('schema')!r}; required={EXACT_RESUME_CONTRACT_SCHEMA!r}. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )
    if contract.get("data_order_algorithm") != COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM:
        raise ValueError(
            f"dataloader state for rank {rank} has unsupported data-order "
            f"algorithm {contract.get('data_order_algorithm')!r}; "
            f"required={COMPACT_WEIGHTED_DATA_ORDER_ALGORITHM!r}. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )
    if contract.get("world_size") != world_size:
        raise ValueError(
            f"dataloader state for rank {rank} has world_size "
            f"{contract.get('world_size')!r}, expected {world_size}"
        )
    if contract.get("rank") != rank:
        raise ValueError(
            f"exact dataloader state rank mismatch at slot {rank}: {contract.get('rank')!r}"
        )
    position = state.get("global_rg_position")
    if position is None or (
        isinstance(position, bool)
        or not isinstance(position, int)
        or position < 0
        or position % world_size != rank
    ):
        raise ValueError(f"dataloader state for rank {rank} has invalid global cursor {position!r}")
    return state


def build_ranked_dataloader_state(states):
    """Validate rank-ordered local states and return a JSON-safe envelope."""
    if (
        not isinstance(states, Sequence)
        or isinstance(states, (str, bytes, bytearray))
        or not states
    ):
        raise ValueError("ranked dataloader states must be a non-empty sequence")
    world_size = len(states)
    checked = [_require_rank_state(state, rank, world_size) for rank, state in enumerate(states)]
    reference = checked[0]
    for rank, state in enumerate(checked[1:], start=1):
        for field in _CROSS_RANK_FIELDS:
            if state.get(field) != reference.get(field):
                raise ValueError(
                    f"dataloader state field {field} differs at rank {rank}: "
                    f"{state.get(field)!r} != {reference.get(field)!r}"
                )
    return {
        "schema": RANKED_DATALOADER_STATE_SCHEMA,
        "world_size": world_size,
        "states": list(checked),
    }


def select_ranked_dataloader_state(
    metadata,
    *,
    rank,
    world_size,
):
    """Return this rank's state from the sole supported v2 envelope."""
    if not isinstance(metadata, Mapping):
        raise ValueError("checkpoint metadata must be an object")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size < 1
        or not 0 <= rank < world_size
    ):
        raise ValueError("rank/world_size are invalid")
    envelope = metadata.get("dataloader_state_by_rank")
    if envelope is None:
        raise ValueError(
            "exact resume requires dataloader_state_by_rank even for world_size=1; "
            f"rank-0-only legacy state is unsupported. {_NEW_LINEAGE_GUIDANCE}"
        )
    if not isinstance(envelope, Mapping):
        raise ValueError("dataloader_state_by_rank must be an object")
    if envelope.get("schema") != RANKED_DATALOADER_STATE_SCHEMA:
        raise ValueError(
            "unsupported dataloader_state_by_rank schema "
            f"{envelope.get('schema')!r}; "
            f"required={RANKED_DATALOADER_STATE_SCHEMA!r}. "
            f"{_NEW_LINEAGE_GUIDANCE}"
        )
    if envelope.get("world_size") != world_size:
        raise ValueError(
            "checkpoint dataloader world_size differs from runtime: "
            f"{envelope.get('world_size')!r} != {world_size}"
        )
    states = envelope.get("states")
    if not isinstance(states, (list, tuple)) or len(states) != world_size:
        raise ValueError("dataloader_state_by_rank.states length differs from world_size")
    state = _require_rank_state(states[rank], rank, world_size)
    reference = states[0]
    for field in _CROSS_RANK_FIELDS:
        if state.get(field) != reference.get(field):
            raise ValueError(
                f"dataloader state field {field} differs between rank 0 and rank {rank}"
            )
    return state


__all__ = (
    "RANKED_DATALOADER_STATE_SCHEMA",
    "build_ranked_dataloader_state",
    "select_ranked_dataloader_state",
)
