"""Byte-bound training inputs and ancestry for standalone arithmetic checkpoints."""

import os
from pathlib import Path
import platform
import subprocess

from data.parquet.quality import sha256_file
from experiments.arithmetic.common.dataset import read_json
from experiments.arithmetic.common.model import save_state
from nanochat.run_identity import _write_json_atomic


VERSION = 1


def manifest_path(checkpoint):
    return Path(checkpoint).with_suffix(".manifest.json")


def artifact(path, root):
    path = Path(path).resolve(strict=True)
    return {"path": os.path.relpath(path, root), "sha256": sha256_file(path)}


def validated_artifact(record, root):
    try:
        path = (root / record["path"]).resolve(strict=True)
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"Artifact SHA-256 mismatch: {path}")
    except (KeyError, TypeError, OSError) as error:
        raise ValueError(f"Missing or malformed arithmetic artifact in {root}") from error
    return path


def resolve(checkpoint, tokenizer_sha256=None, *, require=False, _visited=()):
    """Read and verify every recorded ancestor. Legacy history stays unverified."""
    checkpoint = Path(checkpoint).resolve(strict=True)
    if checkpoint in _visited:
        raise ValueError("Arithmetic checkpoint ancestry contains a cycle")
    digest = sha256_file(checkpoint)
    path = manifest_path(checkpoint)
    if not path.is_file():
        if require:
            raise ValueError(f"Missing training manifest for {checkpoint}")
        return {"status": "unverified", "checkpoint_id": None, "sha256": digest,
                "train": (), "validation": (), "test": (), "manifest": None}
    meta = read_json(path)
    if meta.get("schema_version") != VERSION:
        raise ValueError(f"Unsupported arithmetic manifest version in {path}")
    if meta.get("model_sha256") != digest or meta.get("checkpoint_id") != digest:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {checkpoint}")
    if tokenizer_sha256 is not None and meta.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError(f"Tokenizer fingerprint mismatch: {checkpoint}")
    result = {"status": "verified", "checkpoint_id": digest, "sha256": digest, "manifest": meta}
    for split in ("train", "validation", "test"):
        record = meta.get("data", {}).get(split)
        result[split] = (validated_artifact(record, path.parent),) if record else ()
    if not result["train"] or meta.get("train_data_sha256") != meta["data"]["train"]["sha256"]:
        raise ValueError(f"Manifest does not bind actual training data: {path}")
    if result["validation"] and meta.get("validation_data_sha256") != meta["data"]["validation"]["sha256"]:
        raise ValueError(f"Validation digest disagrees with manifest: {path}")
    if parent := meta.get("parent"):
        parent_path = validated_artifact(parent, path.parent)
        inherited = resolve(parent_path, tokenizer_sha256, _visited=(*_visited, checkpoint))
        if (meta.get("parent_checkpoint_id"), meta.get("parent_checkpoint_sha256")) != (
            inherited["checkpoint_id"], inherited["sha256"]
        ):
            raise ValueError(f"Parent checkpoint identity mismatch: {checkpoint}")
        for split in ("train", "validation", "test"):
            result[split] = tuple(dict.fromkeys((*result[split], *inherited[split])))
        result["status"] = inherited["status"]
    elif meta.get("parent_checkpoint_id") is not None or meta.get("parent_checkpoint_sha256") is not None:
        raise ValueError(f"Missing parent record for {checkpoint}")
    if require and result["status"] != "verified":
        raise ValueError(f"Unverified training ancestry for {checkpoint}")
    return result


def load_experiment(checkpoint, state, tokenizer_sha256, *, require=False):
    if state.get("sha256") is not None and state["sha256"] != tokenizer_sha256:
        raise ValueError("Checkpoint expects a different tokenizer fingerprint")
    marked = "arithmetic_manifest_version" in state
    result = resolve(checkpoint, tokenizer_sha256, require=require or marked and not manifest_path(checkpoint).is_file())
    if marked and (state["arithmetic_manifest_version"] != VERSION
                   or state["config"] != result["manifest"]["model_config"]
                   or state["step"] != result["manifest"]["training_steps"]):
        raise ValueError(f"Checkpoint metadata disagrees with its manifest: {checkpoint}")
    return result


def publish(checkpoint, state, *, experiment, train, validation=None, test=None, parent=None,
            training_config, model_seed, data_seed, supervised_tokens, optimizer):
    """Publish new checkpoints only. A versioned payload cannot masquerade as legacy after a torn write."""
    import torch

    checkpoint = Path(checkpoint).resolve()
    metadata_path = manifest_path(checkpoint)
    if checkpoint.exists() or metadata_path.exists():
        raise FileExistsError(f"Arithmetic checkpoint already exists: {checkpoint}")
    root = checkpoint.parent
    sources = {split: artifact(path, root) for split, path in
               (("train", train), ("validation", validation), ("test", test)) if path is not None}
    history = resolve(parent, state["sha256"]) if parent else None
    parent_record = artifact(parent, root) if history else None
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    save_state(checkpoint, {**state, "arithmetic_manifest_version": VERSION})
    model_digest = sha256_file(checkpoint)
    _write_json_atomic(metadata_path, {
        "schema_version": VERSION, "experiment_name": experiment, "run_id": root.name,
        "git_commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "checkpoint_id": model_digest, "model_sha256": model_digest,
        "tokenizer_sha256": state["sha256"], "train_data_sha256": sources["train"]["sha256"],
        "validation_data_sha256": sources.get("validation", {}).get("sha256"),
        "parent_checkpoint_id": history["checkpoint_id"] if history else None,
        "parent_checkpoint_sha256": history["sha256"] if history else None,
        "parent": parent_record, "provenance_status": history["status"] if history else "verified",
        "training_config": training_config, "model_config": state["config"], "model_seed": model_seed,
        "data_seed": data_seed, "optimizer": optimizer, "training_steps": state["step"],
        "supervised_tokens": supervised_tokens, "data": sources,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda},
    })
