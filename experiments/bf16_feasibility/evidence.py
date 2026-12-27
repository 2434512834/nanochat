"""Validate the identity and terminal boundary of BF16 experiment evidence."""

import hashlib
import json
import math


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read(path):
    def reject(value):
        raise ValueError(f"Non-finite JSON value: {value}")

    def unique(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("Duplicate BF16 evidence key")
        return values

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject, object_pairs_hook=unique)


def data_identity(data):
    manifest = data / "metadata.json"
    checksums = read(manifest)["files_sha256"]
    if set(checksums) != {"train.bin", "val.bin", "characters.json"}:
        raise ValueError("Incomplete BF16 dataset manifest")
    for name, checksum in checksums.items():
        if digest(data / name) != checksum:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    return digest(manifest)


def terminal_boundary(config, history):
    phase = config["steps"]
    first = next((row for row in history if row["step"] == phase), None)
    if first is None:
        return None, None
    overfit = (first["train_loss"] <= config["overfit_max_train_loss"]
               and first["validation_loss"] - first["train_loss"] >= config["overfit_min_gap"])
    return phase if overfit else config["extension_steps"], overfit


def validate_result(row, config, data, arm):
    if (row["status"] != "complete" or row["arm"] != arm
            or row["identity"] != {"arm": arm, "config": config, "data": data}
            or row["model_config"] != config):
        raise ValueError("BF16 result identity or status differs")
    history = row["history"]
    steps = [sample["step"] for sample in history]
    if any(type(step) is not int or step < 0 for step in steps) or steps != sorted(set(steps)):
        raise ValueError("BF16 result steps must be strictly increasing")
    target, overfit = terminal_boundary(config, history)
    if (target is None or not steps or steps[-1] != target or type(row["steps"]) is not int
            or row["steps"] != target or row["overfit_at_3000"] is not overfit):
        raise ValueError("BF16 result did not reach the planned terminal boundary")
    for sample in history:
        for key in ("train_loss", "validation_loss"):
            if key in sample:
                value = sample[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("BF16 result has invalid loss")
    validation = {sample["step"]: sample["validation_loss"]
                  for sample in history if "validation_loss" in sample}
    required = set(range(0, target + 1, config["val_every"])) | {config["steps"], target}
    if (not required <= validation.keys() or row["final_validation_loss"] != validation[target]
            or row["best_validation_loss"] != min(validation.values())
            or validation.get(row["best_step"]) != row["best_validation_loss"]):
        raise ValueError("BF16 validation evidence is missing or inconsistent")
    for key in ("nan_events", "inf_events", "parameter_anomaly_events"):
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError("BF16 anomaly counts must be nonnegative integers")


def verified_replays(replay, runs, source):
    if not isinstance(replay, list):
        return {}
    by_arm = {}
    for row in replay:
        if not isinstance(row, dict):
            return {}
        arm = row.get("arm")
        if arm in by_arm or arm not in runs:
            return {}
        by_arm[arm] = row
    verified = {}
    for arm, row in by_arm.items():
        run = runs[arm]
        checkpoint = source / arm / "latest.pt"
        if (row.get("passed") is True and row.get("identity") == run["identity"]
                and type(row.get("saved_step")) is int and row["saved_step"] == run["steps"]
                and row.get("replayed_step") == run["steps"] + 1
                and row.get("replay_count") == 2 and row.get("loss_difference") == 0
                and row.get("tensor_key_sets_equal") is True and row.get("different_tensors") == []
                and type(row.get("tensors_compared")) is int and row["tensors_compared"] > 0
                and checkpoint.is_file() and row.get("checkpoint_sha256") == digest(checkpoint)):
            verified[arm] = row
    return verified
