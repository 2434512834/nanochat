"""Resolve a checkpoint by its requested use and the producing stage's completion contract."""

from dataclasses import dataclass
import math
from pathlib import Path
import re

from nanochat import checkpoint_manager as checkpoints
from nanochat.model_config import model_config_document, parse_model_config
from nanochat.model_eligibility import require_eligible
from nanochat.training_routes.admission import parse_training_json


@dataclass(frozen=True)
class CheckpointSelection:
    directory: Path
    step: int
    metadata: dict

    @property
    def checkpoint_id(self):
        return self.metadata["checkpoint_id"]


def _read_json(path):
    record = parse_training_json(checkpoints._read_checkpoint_bytes(path).decode("utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return record


def _is_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def _finite_metrics(metrics, required):
    return (isinstance(metrics, dict) and required <= metrics.keys()
            and all(type(value) in (int, float) and math.isfinite(value) for value in metrics.values()))


def _run_manifest(directory, source, metadata):
    identity = metadata.get("run_identity") or {}
    run_id, attempt_id = identity.get("run_id"), identity.get("attempt_id")
    if not _is_id(run_id) or not _is_id(attempt_id):
        raise ValueError("checkpoint has no valid run or attempt identity")
    records = directory / "run_records" / run_id / attempt_id
    manifest = _read_json(records / "manifest.json")
    if (manifest.get("schema_version"), manifest.get("phase"), manifest.get("run_id"),
            manifest.get("attempt_id")) != (1, source, run_id, attempt_id):
        raise ValueError("checkpoint phase or run identity differs from the publishing attempt")
    config = manifest["effective_config"]
    bound = model_config_document(parse_model_config(config))["model_config"]
    if (bound != metadata["model_config"] or config["model_tag"] != directory.name
            or manifest["tokenizer_sha256"] != metadata["tokenizer"]["sha256"]):
        raise ValueError("checkpoint model, tag or tokenizer differs from the publishing attempt")
    return manifest


def _require_final_label(directory, step, metadata):
    index = _read_json(directory / "labels.json")
    if index.get("version") != 1 or index.get("final") != {
        "step": step, "checkpoint_id": metadata["checkpoint_id"],
    }:
        raise ValueError("checkpoint does not match the published final step and checkpoint ID")


def _require_base_final(directory, step, metadata):
    state = metadata.get("optimization_run") or {}
    bpb = metadata.get("val_bpb")
    if (checkpoints.base_terminal_step(metadata) != step
            or state.get("status") != "complete" or state.get("terminal_work_complete") is not True
            or state.get("final_evaluation_complete") is not True
            or type(bpb) not in (float, int) or not math.isfinite(bpb) or bpb < 0
            or "dataloader" not in metadata or "sft_resume" in metadata or "rl_resume" in metadata):
        raise ValueError("Base requires all scheduled updates and successful final validation")
    if "updates_complete" in state or "terminal_evaluation" in metadata:
        isolation = (metadata.get("training_data_identity") or {}).get("isolation") or {}
        if isolation.get("complete") is not True or isolation.get("passed") is not True:
            raise ValueError("Base formal completion requires a passing dataset split isolation audit")
        details = metadata.get("validation_details") or {}
        results = (metadata.get("terminal_evaluation") or {}).get("results") or {}
        if (state.get("updates_complete") is not True or set(results) != checkpoints._base_terminal_tasks(metadata)
                or results.get("validation") != details or details.get("bpb") != bpb
                or type(details.get("scored_bytes")) is not int or details["scored_bytes"] <= 0):
            raise ValueError("Base terminal evidence does not match the required evaluations")
    manifest = _run_manifest(directory, "base", metadata)
    if (manifest["effective_config"]["num_iterations"] != metadata["training_schedule"]["num_iterations"]
            or manifest["data_fingerprints"]["validation"] != metadata["validation_data_fingerprint"]):
        raise ValueError("Base completion schedule or validation data differs from the publishing attempt")


def _require_sft_final(directory, step, metadata):
    from nanochat.training.sft_validation import validate_sft_final_eval_report

    manifest = _run_manifest(directory, "sft", metadata)
    saved = metadata["sft_resume"]
    parent = manifest["source_checkpoint"]
    origin = metadata["sft_parent"]
    protocol = metadata.get("sft_eval_protocol") or {}
    if protocol.get("version") != 3:
        raise ValueError("SFT formal completion requires final evaluation protocol version 3")
    effective = manifest["effective_config"]
    if (effective.get("sft_eval_protocol") != protocol
            or effective.get("sft_qualification") != {
                name: saved["config"][name] for name in ("min_val_examples", "min_val_targets", "min_val_task_examples")
            }):
        raise ValueError("SFT evaluation protocol or qualification differs from the publishing attempt")
    if (saved.get("step") != step or not _is_id(metadata.get("sft_parent_id"))
            or not _is_id(metadata.get("source_checkpoint_id"))
            or parent["checkpoint_id"] != metadata["source_checkpoint_id"]
            or origin != effective["sft_parent"]
            or origin["checkpoint_id"] != metadata["sft_parent_id"]
            or origin["tokenizer_sha256"] != metadata["tokenizer"]["sha256"]
            or manifest["data_fingerprints"]["sft_source"] != saved["data_fingerprint"]):
        raise ValueError("SFT checkpoint data or parent differs from the publishing attempt")
    report = _read_json(directory / f"sft_eval_{step:06d}.json")
    validate_sft_final_eval_report(report, step, metadata["checkpoint_id"], metadata=metadata,
                                   require_qualified=True)
    if effective["num_iterations"] != saved["config"]["num_iterations"]:
        raise ValueError("SFT update plan differs from the publishing attempt")


_STAGE_OBJECTIVES = {
    "cpt": {"cpt"}, "distill": {"logits_kd", "response_ce"}, "rlvr": {"rlvr"},
    "dpo": {"dpo", "simpo", "orpo", "kto", "ipo"},
}


def _valid_stage_evaluation(source, training):
    after = training.get("after")
    if not isinstance(after, dict) or training.get("retention_pending"):
        return False
    required = {"loss"}
    if source == "rlvr":
        required.add("verified_accuracy")
    if source == "dpo":
        required.add("preference_accuracy")
    splits = {"validation"}
    if "replay_validation" in (training.get("inputs") or {}):
        splits.add("replay_validation")
    return set(after) == splits and all(_finite_metrics(after[split], required) for split in splits)


def _require_post_training_final(directory, source, step, metadata):
    training = metadata.get("stage_training")
    if isinstance(training, dict):
        settings = training["settings"]
        stage_source = training["source"]
        if (training.get("objective") in _STAGE_OBJECTIVES[source]
                and settings.get("steps") == step and metadata["stage_resume"]["completed"] == step
                and _valid_stage_evaluation(source, training) and _is_id(stage_source.get("checkpoint_id"))):
            if "run_identity" in metadata:
                manifest = _run_manifest(directory, source, metadata)
                if (manifest["source_checkpoint"] != stage_source
                        or manifest["data_fingerprints"] != training["inputs"]
                        or manifest["effective_config"]["num_iterations"] != step):
                    raise ValueError(f"{source} supplied data, parent or update plan differs from the publishing attempt")
            return
    # The post_train entry point writes to its output only after passing its
    # final validation gate. Intermediate states in its work directory lack `after`.
    provenance = metadata.get("provenance") or {}
    post_stage = "distill" if provenance.get("stage") == "kd" else provenance.get("stage")
    post_metrics = {"general_bpb", "loss"}
    if source == "cpt":
        post_metrics.add("domain_bpb")
    if (post_stage == source and source in {"cpt", "distill", "dpo"}
            and provenance["config"].get("steps") == step and _is_id(provenance.get("source_checkpoint_id"))
            and _finite_metrics(metadata.get("after"), post_metrics)):
        return
    raise ValueError(f"checkpoint does not satisfy the {source} stage's final evaluation protocol")


def require_completed_checkpoint(directory, source, step, metadata, *, require_label=True):
    """Validate the stage's release protocol before publishing or using its final."""
    require_eligible(metadata)
    if step < 1 or (metadata.get("user_config") or {}).get("diagnostic_init"):
        raise ValueError("formal initialization and inference require a trained, eligible checkpoint")
    if require_label and source in {"base", "sft", "rl"}:
        _require_final_label(directory, step, metadata)
    if source == "base":
        _require_base_final(directory, step, metadata)
    elif source == "sft":
        _require_sft_final(directory, step, metadata)
    elif source == "rl":
        manifest = _run_manifest(directory, source, metadata)
        state = metadata["rl_resume"]
        if (state.get("num_attempts") != step or state["successful_update_step"] < 1
                or state["run_id"] != manifest["run_id"]
                or metadata["parent_checkpoint_id"] != manifest["source_checkpoint"]["checkpoint_id"]):
            raise ValueError("checkpoint did not complete the RL update plan or match its parent identity")
    elif source in _STAGE_OBJECTIVES:
        _require_post_training_final(directory, source, step, metadata)
    else:
        raise ValueError("a checkpoint family is required to verify formal completion")


def _require_resume_family(source, metadata):
    if source is None:
        return
    primary = {"base": "dataloader", "sft": "sft_resume", "rl": "rl_resume"}
    if source in primary:
        matches = primary[source] in metadata and not any(
            field in metadata for name, field in primary.items() if name != source
        ) and "stage_resume" not in metadata
    else:
        matches = ("stage_resume" in metadata
                   and (metadata.get("stage_training") or {}).get("objective") in _STAGE_OBJECTIVES[source])
    if not matches:
        raise ValueError(f"checkpoint does not contain exact {source} resume state")


def _steps(directory, source, purpose, step, checkpoint_id):
    if step is not None:
        return [step]
    if purpose == "resume" and checkpoint_id is None:
        return [checkpoints.find_last_step(directory, purpose="resume")]
    if purpose != "resume" and source in {"base", "sft", "rl"}:
        final = _read_json(directory / "labels.json").get("final")
        if not isinstance(final, dict) or type(final.get("step")) is not int or final["step"] < 1:
            raise ValueError("checkpoint directory has no published final label")
        return [final["step"]]
    return sorted(int(match[1]) for path in directory.glob("meta_*.json")
                  if (match := re.fullmatch(r"meta_(\d+)\.json", path.name)))


def resolve_checkpoint(checkpoints_dir, *, source, purpose, model_tag=None, step=None, checkpoint_id=None,
                       optimizer_world_size=None, tokenizer_sha256=None, model_config_sha256=None):
    """Select exactly one checkpoint matching explicit identity and purpose constraints."""
    if purpose not in {"resume", "initialize", "inference", "evaluate", "diagnostic"}:
        raise ValueError(f"unknown checkpoint purpose: {purpose}")
    if model_tag is not None and not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", model_tag):
        raise ValueError("invalid model tag")
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("checkpoint step must be nonnegative")
    if checkpoint_id is not None and not _is_id(checkpoint_id):
        raise ValueError("invalid expected checkpoint ID")
    if optimizer_world_size is not None and (type(optimizer_world_size) is not int or optimizer_world_size < 1):
        raise ValueError("optimizer world size must be a positive integer")
    if purpose == "diagnostic" and (model_tag is None or step is None):
        raise ValueError("diagnostic loading requires a model tag and explicit step")
    if source is not None and source not in checkpoints.CHECKPOINT_FAMILIES:
        raise ValueError(f"unknown checkpoint family: {source}")

    root = Path(checkpoints_dir).resolve()
    directories = [root / model_tag] if model_tag is not None else sorted(root.glob("*"))
    formal = purpose in {"initialize", "inference"} or (purpose == "evaluate" and step is None)
    candidates, rejected = [], []
    for directory in directories:
        if not directory.is_dir() or directory.is_symlink():
            continue
        try:
            steps = _steps(directory, source, purpose, step, checkpoint_id)
        except (OSError, ValueError) as error:
            rejected.append(f"{directory.name}: {error}")
            continue
        for number in steps:
            try:
                metadata = checkpoints._read_metadata(directory, number)
                if checkpoint_id is not None and metadata["checkpoint_id"] != checkpoint_id:
                    raise ValueError("checkpoint ID does not match the requested identity")
                if tokenizer_sha256 is not None and metadata["tokenizer"]["sha256"] != tokenizer_sha256:
                    raise ValueError("checkpoint tokenizer SHA-256 does not match the requested tokenizer")
                if model_config_sha256 is not None and metadata["model_config_sha256"] != model_config_sha256:
                    raise ValueError("checkpoint model config SHA-256 does not match the requested architecture")
                if purpose == "evaluate":
                    require_eligible(metadata)
                if formal:
                    require_completed_checkpoint(directory, source, number, metadata)
                if purpose == "resume":
                    _require_resume_family(source, metadata)
                restore = purpose == "resume" or optimizer_world_size is not None
                if optimizer_world_size is not None and metadata["optimizer_ranks"] != list(range(optimizer_world_size)):
                    raise ValueError("requested optimizer state does not match the current world size")
                integrity = "resume" if restore else purpose
                verified = checkpoints._verify_candidate_checkpoint(directory, number, purpose=integrity,
                                                                     verify_tokenizer=formal)
                if verified != metadata:
                    raise ValueError("checkpoint metadata changed during selection")
                candidates.append(CheckpointSelection(directory, number, metadata))
            except (OSError, KeyError, TypeError, AttributeError, ValueError) as error:
                rejected.append(f"{directory.name} step {number}: {error}")
    if len(candidates) != 1:
        choices = [f"{item.directory.name} step {item.step} ({item.checkpoint_id})" for item in candidates]
        hint = " Specify --init-model-tag or --model-tag and an exact checkpoint identity." if choices else ""
        raise checkpoints.CheckpointError(
            f"Found {len(candidates)} {purpose} checkpoints in {root} for tag {model_tag!r}, step {step!r}, "
            f"ID {checkpoint_id!r}.{hint} Candidates: {choices}. Rejected: {rejected}."
        )
    return candidates[0]
