"""Bind local development metrics to an existing model. No generation or promotion."""
import hashlib
import math
from pathlib import Path
import re

from nanochat.local_recipe import digest
from nanochat.training_routes.admission import parse_training_row


def bind_evaluation(data, meta, sha256):
    fields = {"task_id", "split", "protocol", "sampling", "checkpoint_id", "metrics",
              "dataset_sha256", "fixture", "status"}
    if set(data) != fields or data["split"] != "dev" or data["status"] != "complete":
        raise ValueError("Expected a complete development evaluation summary")
    if data["fixture"] is not False or meta.get("fixture"):
        raise ValueError("Cannot import fixture results")
    if not data["checkpoint_id"] or data["checkpoint_id"] != meta["checkpoint_id"]:
        raise ValueError("Evaluation checkpoint mismatch")
    if not isinstance(data["task_id"], str) or not data["task_id"].strip():
        raise ValueError("Missing evaluation task")
    if not re.fullmatch("[a-f0-9]{64}", data["dataset_sha256"]):
        raise ValueError("Bind the development split by SHA256")
    if not all(isinstance(data[k], dict) and data[k] for k in ("sampling", "protocol", "metrics")):
        raise ValueError("Missing evaluation protocol, sampling or metrics")
    if any(not name.strip() or type(x) not in (int, float) or not math.isfinite(x)
           for name, x in data["metrics"].items()):
        raise ValueError("Provide named finite numeric scores")
    identity = meta.get("run_identity") or {}
    run = meta.get("run_id") or identity.get("run_id") or meta["checkpoint_id"]
    return dict(run_id=run, attempt_id="evaluation-" + sha256, model_id=data["checkpoint_id"],
                stage="eval", measurement_kind="inference", checkpoint_id=data["checkpoint_id"],
                status="complete", fixture=False, split="dev", step=meta["step"], task_id=data["task_id"],
                protocol={"task_id": data["task_id"], "split": "dev", "definition": data["protocol"]},
                sampling=data["sampling"], dataset_version=data["dataset_sha256"],
                tokenizer_version=meta["tokenizer"]["sha256"], configuration=meta["model_config"],
                evaluation_sha256=sha256, metrics=data["metrics"])


def import_evaluation(root, source, sha256, checkpoint):
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint
    root = root.resolve(strict=True)
    path = checkpoint.resolve(strict=True)
    if not path.is_relative_to(root) or not re.fullmatch(r"meta_[0-9]{6,}\.json", path.name):
        raise ValueError("Expected a checkpoint metadata file within the run")
    step = int(path.stem[5:])
    if path.name != f"meta_{step:06d}.json":
        raise ValueError("Unexpected checkpoint metadata filename")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Evaluation file SHA256 mismatch")
    meta = _verify_candidate_checkpoint(path.parent, step, purpose="model")
    result = bind_evaluation(parse_training_row(raw), meta, sha256)
    folder = root / "development_metrics"
    if folder.is_symlink():
        raise ValueError("Unexpected link for development metrics")
    return folder / f"evaluation-{digest(result)}.json", result


def read_evaluation(path, data):
    if Path(path).name != f"evaluation-{digest(data)}.json":
        raise ValueError(f"Development metric artifact changed: {path}")
    return data
