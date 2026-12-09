"""Authenticated, deterministic data-mixture manifests for BASE training."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

from nanochat.fingerprints import canonical_json_sha256, strict_json_loads

BASE_DATA_MIX_SCHEMA = "nanochat.base_data_mix.v1"
BASE_DATA_MIX_WEIGHT_SEMANTICS = "integer_corpus_multiplier"


def summarize_packed_targets(dataloader_states, components):
    """Attribute targets at the consumed cursor, before trainer-specific loss modifiers."""
    configured_weights = {component["name"]: component["weight"] for component in components}
    counts = dict.fromkeys(configured_weights, 0)
    unattributed = 0
    historical = 0
    for state in dataloader_states:
        attribution = state["component_attribution"]
        for name, count in attribution["target_tokens"].items():
            counts[name] += count
        unattributed += attribution["unattributed_targets"]
        historical += attribution["historical_nominal_tokens"]
    denominator = sum(counts.values()) + unattributed
    return {
        "configured_weights": configured_weights,
        "counts": counts,
        "shares": {name: count / denominator for name, count in counts.items()} if denominator else {},
        "unattributed_targets": unattributed,
        "historical_untracked_nominal_tokens": historical,
        "denominator": denominator,
    }


def load_base_data_mix(path, *, data_root, allowed_train_paths):
    """Load a weighted, explicit shard mixture under one audited data root.

    Weights are positive integer corpus multipliers: each component's shards
    are repeated before the dataloader's deterministic epoch shuffle. They are
    not target token percentages; realized token share also depends on shard
    row counts and document lengths. Explicit relative shard lists keep the
    recipe auditable and make its fingerprint independent of the host's
    absolute mount point.
    """

    lexical_path = Path(path).expanduser().absolute()
    if lexical_path.is_symlink() or not lexical_path.is_file():
        raise ValueError(f"BASE data-mix config must be a regular file: {lexical_path}")
    config_path = lexical_path.resolve()
    before = config_path.stat()
    raw = config_path.read_bytes()
    after = config_path.stat()

    def identity(stat):
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
        )

    if identity(before) != identity(after):
        raise RuntimeError(f"BASE data-mix config changed while reading: {config_path}")
    payload = strict_json_loads(raw, source=config_path)
    if not isinstance(payload, dict) or set(payload) != {"schema", "components"}:
        raise ValueError("BASE data-mix config must contain exactly schema and components")
    if payload["schema"] != BASE_DATA_MIX_SCHEMA:
        raise ValueError(f"unsupported BASE data-mix schema: {payload['schema']!r}")
    components = payload["components"]
    if not isinstance(components, list) or not components:
        raise ValueError("BASE data-mix components must be a non-empty list")

    root = Path(data_root).resolve()
    allowed = {str(Path(value).resolve()) for value in allowed_train_paths}
    names = set()
    assigned_paths = set()
    normalized_components = []
    train_paths = []
    train_path_weights = []
    weighted_shard_occurrences = 0
    for index, component in enumerate(components):
        if not isinstance(component, dict) or set(component) != {"name", "weight", "train_shards"}:
            raise ValueError(f"BASE data-mix components[{index}] has invalid fields")
        name = component["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"BASE data-mix components[{index}].name is invalid or repeated")
        names.add(name)
        weight = component["weight"]
        if isinstance(weight, bool) or not isinstance(weight, int) or not 1 <= weight <= 1000:
            raise ValueError(f"BASE data-mix components[{index}].weight must be in [1, 1000]")
        shards = component["train_shards"]
        if not isinstance(shards, list) or not shards:
            raise ValueError(f"BASE data-mix components[{index}].train_shards must be non-empty")
        normalized_shards = []
        for shard_index, relative in enumerate(shards):
            if not isinstance(relative, str) or not relative:
                raise ValueError(
                    f"BASE data-mix components[{index}].train_shards[{shard_index}] "
                    "must be a relative path"
                )
            relative_path = PurePosixPath(relative)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"BASE data-mix shard escapes its audited root: {relative!r}")
            resolved = str((root / Path(*relative_path.parts)).resolve())
            try:
                common = os.path.commonpath((str(root), resolved))
            except ValueError as exc:
                raise ValueError(
                    f"BASE data-mix shard has incompatible path: {relative!r}"
                ) from exc
            if common != str(root) or resolved not in allowed:
                raise ValueError(
                    f"BASE data-mix shard is not an audited training shard: {relative!r}"
                )
            if resolved in assigned_paths:
                raise ValueError(f"BASE data-mix shard is assigned more than once: {relative!r}")
            assigned_paths.add(resolved)
            normalized_shards.append(relative_path.as_posix())
        normalized_component = {
            "name": name,
            "weight": weight,
            "train_shards": normalized_shards,
        }
        normalized_components.append(normalized_component)
        resolved_component = [
            str((root / Path(*PurePosixPath(relative).parts)).resolve())
            for relative in normalized_shards
        ]
        train_paths.extend(resolved_component)
        train_path_weights.extend([weight] * len(resolved_component))
        weighted_shard_occurrences += weight * len(resolved_component)

    if weighted_shard_occurrences > 100_000:
        raise ValueError("BASE data-mix exceeds 100,000 weighted shard occurrences")
    normalized = {
        "schema": BASE_DATA_MIX_SCHEMA,
        "components": normalized_components,
    }
    return {
        "path": str(config_path),
        "fingerprint": canonical_json_sha256(normalized, ensure_ascii=False),
        "weight_semantics": BASE_DATA_MIX_WEIGHT_SEMANTICS,
        "config": normalized,
        "train_paths": tuple(train_paths),
        "train_path_weights": tuple(train_path_weights),
        "weighted_shard_occurrences": weighted_shard_occurrences,
    }
