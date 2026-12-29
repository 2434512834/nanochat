"""Discover explicitly recoverable runs and serialize training in a checkpoint directory."""

import atexit
import json
import os
import re
import socket
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from filelock import FileLock, Timeout
import torch.distributed as dist

from nanochat.checkpoint_manager import _read_checkpoint_bytes, _read_metadata, _verify_candidate_checkpoint
from nanochat.model_config import model_config_document, parse_model_config
from nanochat.run_identity import _write_json_atomic
from nanochat.training_routes.admission import parse_training_json


def normalize_run_id(value):
    try:
        return UUID(value).hex
    except ValueError as error:
        raise ValueError(f"Invalid run ID: {value!r}") from error


def acquire_training_lock(directory, *, phase=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = ".stage-training.lock" if phase == "dpo" else ".training.lock"
    lock = FileLock(str(directory / name), timeout=0)
    try:
        lock.acquire()
    except Timeout as error:
        raise ValueError(f"Training directory is locked: {directory}") from error
    return lock


def _library(root, phase):
    return (Path(root).parent if phase in {"base", "sft", "rl"}
            else Path(os.environ.get("NANOCHAT_BASE_DIR") or root))


def _acquire_run_lock(root, phase, run_id):
    return acquire_training_lock(_library(root, phase) / ".run-locks" / normalize_run_id(run_id))


def _require_unfrozen_run(root, phase, run_id):
    library = _library(root, phase)
    if (library / "plan.json").is_file() and any(
        (library / name).exists() for name in ("selection.json", "final.json", "improvement.json")
    ):
        raise ValueError("The training cycle has frozen its selection or completed its final evaluation")
    acceptance = library / "acceptance.json"
    if acceptance.is_file() and parse_training_json(acceptance.read_bytes()).get("run_id") == run_id:
        raise ValueError(f"Run {run_id} already has a published acceptance result")


def record_lock_owner(directory, identity):
    _write_json_atomic(Path(directory) / ".training-owner.json", {
        "pid": os.getpid(), "host": socket.gethostname(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(), **identity,
    })


def _metadata_snapshot(directory):
    rows = []
    for path in sorted(directory.glob("meta_*.json")):
        match = re.fullmatch(r"meta_(\d+)\.json", path.name)
        if match:
            rows.append((int(match[1]), _read_checkpoint_bytes(path)))
    return rows


def _label_snapshot(directory):
    try:
        return _read_checkpoint_bytes(directory / "labels.json")
    except FileNotFoundError:
        return None  # Labels are optional. Other read failures invalidate the candidate.


def verify_selection(directory, selection):
    if (_metadata_snapshot(directory) != selection["snapshot"]
            or _label_snapshot(directory) != selection["labels"]):
        raise ValueError("Checkpoint metadata changed during run selection. Retry --resume.")


def validate_selected_checkpoint(selection, metadata):
    if selection is None:
        return
    attempt = metadata.get("run_identity") or {}
    if (metadata["checkpoint_id"], metadata["step"], attempt.get("run_id"), attempt.get("attempt_id")) != (
        selection["checkpoint_id"], selection["checkpoint_step"], selection["run_id"], selection["attempt_id"],
    ):
        raise ValueError("Checkpoint identity changed after selecting the run")


def prepare_training_run(root, phase, *, rank, distributed, resume, run_id, step, model_tag,
                         default_tag=None):
    """Perform selection and lock admission on rank zero, then share the result."""
    result = [None]
    locks = None
    if rank == 0:
        pending = ExitStack()
        try:
            selection = select_resume(root, phase=phase, run_id=run_id, step=step,
                                      model_tag=model_tag) if resume else None
            tag = selection["model_tag"] if selection else model_tag or default_tag
            if tag is not None:
                directory = Path(root) / tag
                lock = acquire_training_lock(directory, phase=phase)
                pending.callback(lock.release)
                if selection:
                    verify_selection(directory, selection)
                    del selection["snapshot"], selection["labels"]
                elif step is None and any(directory.glob("meta_*.json")):
                    raise ValueError(f"Training directory already has checkpoints: {directory}. "
                                     "Use --resume or choose a new output directory.")
                if selection:
                    owner = selection["run_id"]
                elif step is not None:
                    owner = (_read_metadata(directory, step).get("run_identity") or {}).get("run_id")
                else:
                    owner = os.environ.get("NANOCHAT_RUN_ID")
                if owner is not None:
                    task_lock = _acquire_run_lock(root, phase, owner)
                    pending.callback(task_lock.release)
                    if selection:
                        _require_unfrozen_run(root, phase, owner)
                locks = pending.pop_all()
                atexit.register(locks.close)
            result[0] = (selection, None)
        except (OSError, ValueError) as error:
            result[0] = (None, str(error))
        finally:
            pending.close()
    if distributed:
        dist.broadcast_object_list(result, src=0)
    selection, error = result[0]
    return selection, error, locks


def _terminal(metadata):
    state = metadata.get("optimization_run") or {}
    return (state.get("status") == "complete" or state.get("final_evaluation_complete") is True
            or state.get("terminal_work_complete") is True
            or metadata.get("run_status") == "complete")


def _last_event(path):
    if not path.is_file():
        return {}
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        end = stream.tell()
        size = min(8192, end)
        while size:
            stream.seek(end - size)
            lines = stream.read().split(b"\n")
            if len(lines) >= 3 or size == end:
                complete = lines[:-1]
                if end > size:
                    complete = complete[1:]
                return json.loads(complete[-1]) if complete and complete[-1] else {}
            size = min(size * 2, end)
    return {}


def select_resume(root, *, phase, run_id=None, step=None, model_tag=None):
    """Resolve a single ID using checkpoint ownership and the publishing attempt."""
    if run_id is not None:
        run_id = normalize_run_id(run_id)
    candidates, rejected = [], []
    for directory in sorted(Path(root).glob("*")):
        if (directory.is_symlink() or not directory.is_dir()
                or model_tag is not None and directory.name != model_tag):
            continue
        try:
            snapshot = _metadata_snapshot(directory)
            labels = _label_snapshot(directory)
            owners = {}
            for number, payload in snapshot:
                raw = parse_training_json(payload)
                if not isinstance(raw, dict):
                    raise ValueError(f"step {number} metadata is not an object")
                identity = raw.get("run_identity") or {}
                owner = identity.get("run_id")
                if not isinstance(owner, str) or not re.fullmatch(r"[0-9a-f]{32}", owner):
                    raise ValueError(f"step {number} has no valid run identity; use explicit legacy recovery")
                owners.setdefault(owner, []).append((number, raw))
            if run_id is not None and run_id not in owners:
                continue
            if len(owners) > 1:
                raise ValueError("multiple run IDs share this checkpoint directory")
            if not owners:
                continue
            owner, rows = next(iter(owners.items()))
            final_published = labels is not None and parse_training_json(labels).get("final") is not None
            terminal_rows = [(number, raw) for number, raw in rows if _terminal(raw)]
            unpublished_base_final = None
            if phase == "base" and not final_published and len(terminal_rows) == 1:
                number, raw = terminal_rows[0]
                state = raw.get("optimization_run") or {}
                if (state.get("status") == "complete" and state.get("terminal_work_complete") is True
                        and state.get("final_evaluation_complete") is True):
                    unpublished_base_final = number
            if final_published or (terminal_rows and unpublished_base_final is None):
                raise ValueError(f"run {owner} is complete")
            chosen = max(rows, key=lambda row: row[0]) if step is None else next(
                (row for row in rows if row[0] == step), None,
            )
            if chosen is None:
                raise ValueError(f"run {owner} has no checkpoint at step {step}")
            number, raw = chosen
            if unpublished_base_final is not None and number != unpublished_base_final:
                raise ValueError(f"run {owner} can only recover publication of step {unpublished_base_final}")
            attempt = raw["run_identity"].get("attempt_id")
            if not isinstance(attempt, str) or not re.fullmatch(r"[0-9a-f]{32}", attempt):
                raise ValueError("invalid checkpoint attempt ID")
            manifest_path = directory / "run_records" / owner / attempt / "manifest.json"
            manifest = parse_training_json(_read_checkpoint_bytes(manifest_path))
            if (manifest["schema_version"], manifest["run_id"], manifest["attempt_id"], manifest["phase"]) != (
                    1, owner, attempt, phase):
                raise ValueError("run manifest identity or phase differs from the requested run")
            config = manifest["effective_config"]
            model_config = model_config_document(parse_model_config(config))["model_config"]
            if (config["model_tag"] != directory.name or model_config != raw["model_config"]
                    or manifest["tokenizer_sha256"] != raw["tokenizer"]["sha256"]):
                raise ValueError("checkpoint model or tokenizer differs from the run manifest")
            if phase == "base" and ("dataloader" not in raw or not raw.get("training_data_identity")
                    or manifest["data_fingerprints"]["validation"] != raw["validation_data_fingerprint"]):
                raise ValueError("checkpoint phase or dataset differs from the run manifest")
            if phase == "sft" and (
                raw["sft_resume"]["data_fingerprint"] != manifest["data_fingerprints"]["sft_source"]
                or raw["source_checkpoint_id"] != manifest["source_checkpoint"]["checkpoint_id"]
                or not re.fullmatch(r"[0-9a-f]{32}", raw["sft_parent_id"])
                or raw.get("sft_parent") != config.get("sft_parent")
            ):
                raise ValueError("SFT checkpoint data or parent differs from the run manifest")
            if phase == "rl" and (
                raw["rl_resume"]["run_id"] != owner
                or raw["rl_resume"]["data_fingerprint"] != manifest["data_fingerprints"]["gsm8k_train"]
                or raw["rl_resume"]["eval_data_fingerprint"] != manifest["data_fingerprints"]["gsm8k_dev"]
                or raw["parent_checkpoint_id"] != manifest["source_checkpoint"]["checkpoint_id"]
                or not re.fullmatch(r"[0-9a-f]{32}", raw["source_checkpoint_id"])
            ):
                raise ValueError("RL checkpoint data or parent differs from the run manifest")
            if phase == "dpo" and (
                raw["stage_training"]["inputs"] != manifest["data_fingerprints"]
                or raw["stage_training"]["source"] != manifest["source_checkpoint"]
            ):
                raise ValueError("DPO checkpoint data or parent differs from the run manifest")
            status = (raw.get("optimization_run") or {}).get("status", raw.get("run_status", "in_progress"))
            recoverable = {"in_progress", "signal_stopped", "budget_stopped"}
            if phase in {"base", "sft"}:
                recoverable.update(("evaluation_pending", "evaluation_failed"))
            if unpublished_base_final is not None:
                recoverable.add("complete")
            if status not in recoverable:
                raise ValueError(f"checkpoint status {status!r} does not permit resume")
            with ExitStack() as probe:
                lock = acquire_training_lock(directory, phase=phase)
                probe.callback(lock.release)
                task_lock = _acquire_run_lock(root, phase, owner)
                probe.callback(task_lock.release)
                _require_unfrozen_run(root, phase, owner)
                verify_selection(directory, {"snapshot": snapshot, "labels": labels})
                event = _last_event(manifest_path.with_name("events.jsonl"))
                if event.get("event") == "finished":
                    status = event.get("status", status)
                    if status not in recoverable:
                        raise ValueError(f"run {owner} finished with status {status!r}")
                metadata = _verify_candidate_checkpoint(directory, number, purpose="resume")
                verify_selection(directory, {"snapshot": snapshot, "labels": labels})
            candidates.append({
                "run_id": owner, "attempt_id": attempt, "phase": phase, "model_tag": directory.name,
                "checkpoint_step": number, "checkpoint_id": metadata["checkpoint_id"],
                "status": status, "last_event": event.get("event"), "lock_status": "unlocked",
                "validation": "passed", "snapshot": snapshot, "labels": labels,
            })
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            rejected.append(f"{directory.name}: {error}")
    if len(candidates) != 1:
        summaries = [{key: value for key, value in item.items() if key not in {"snapshot", "labels"}}
                     for item in candidates]
        hint = " Specify --run-id UUID." if len(candidates) > 1 else ""
        if not candidates and not rejected:
            rejected.append("No checkpoints match the requested run ID or model tag")
        raise ValueError(f"Found {len(candidates)} resumable {phase} runs for {run_id or 'any ID'}.{hint}"
                         f" Candidates: {summaries}. Rejected: {rejected}.")
    return candidates[0]
