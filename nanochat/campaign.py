"""Small durable state machine for Base → SFT → evaluation campaigns."""

from __future__ import annotations

from datetime import datetime, timezone
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from uuid import uuid4

import torch

from filelock import FileLock, Timeout

from data.parquet.quality import sha256_file
from nanochat.base_rng import validate_base_rng
from nanochat.chat_protocol import SFT_RESUME_VERSION, require_training_chat_binding
from nanochat.checkpoint_manager import (
    CHECKPOINT_FORMAT_VERSION, CheckpointError, build_model, find_last_step, load_checkpoint_with_tokenizer,
    _read_metadata, quarantine_rejected_checkpoint,
)
from nanochat.checkpoint_selection import require_completed_checkpoint
from nanochat.common import resolve_precision_policy
from nanochat.training_routes.admission import parse_training_row
from nanochat.training.sft_validation import validate_sft_final_eval_report
from nanochat.training.rng import validate_training_rng_snapshot


STAGES = ("base", "base_eval", "sft", "sft_eval")
ACCEPTANCE_GATE_VERSION = 2


def _now():
    return datetime.now(timezone.utc).isoformat()


def _boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return None


def _process_start_ticks(pid):
    try:
        # /proc stat field 22; the executable name can contain spaces.
        return Path(f"/proc/{pid}/stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _valid_gpu_attempt(item, stages, *, training):
    if (not isinstance(item, dict) or item.get("stage") not in stages
            or item.get("status") not in ("running", "completed", "failed", "interrupted")
            or type(item.get("gpu_count")) is not int or item["gpu_count"] < 1
            or not isinstance(item.get("attempt_id"), str)
            or type(item.get("started_monotonic_ns")) is not int
            or not isinstance(item.get("started_at_utc"), str)):
        return False
    if training:
        used = item.get("starting_used_gpu_seconds")
        if (used is not None and (isinstance(used, bool) or not isinstance(used, (int, float))
                                  or not math.isfinite(used) or used < 0)):
            return False
    if item["status"] != "running":
        gpu_seconds = item.get("gpu_seconds")
        if (isinstance(gpu_seconds, bool) or not isinstance(gpu_seconds, (int, float))
                or not math.isfinite(gpu_seconds) or gpu_seconds < 0):
            return False
    for name in ("worker", "child"):
        pid = item.get(f"{name}_pid")
        ticks = item.get(f"{name}_start_ticks")
        if pid is not None and (type(pid) is not int or pid < 1
                                or ticks is not None and not isinstance(ticks, str)):
            return False
    return True


def _quality_policy_digest(policy):
    if policy is None:
        return None
    if (not isinstance(policy, dict) or set(policy) != {
        "version", "suite_sha256", "protocol_sha256", "min_items", "min_accuracy",
    } or type(policy["version"]) is not int or policy["version"] != 1
            or not _is_sha256(policy["suite_sha256"])
            or not _is_sha256(policy["protocol_sha256"])
            or type(policy["min_items"]) is not int or policy["min_items"] < 1
            or isinstance(policy["min_accuracy"], bool)
            or not isinstance(policy["min_accuracy"], (int, float))
            or not math.isfinite(policy["min_accuracy"])
            or not 0 <= policy["min_accuracy"] <= 1):
        raise CampaignError("quality policy must freeze version, suite/protocol SHA256, "
                            "positive min_items, and min_accuracy in [0, 1]")
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _atomic_json(path, payload):
    path = Path(path)
    stage = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with stage.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stage, path)
        if os.name == "posix":
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                try:
                    os.fsync(directory_fd)
                except OSError as error:
                    if error.errno not in {errno.EINVAL, errno.ENOTSUP}:
                        raise
            finally:
                os.close(directory_fd)
    finally:
        stage.unlink(missing_ok=True)


def _has_exact_resume_state(metadata, phase):
    ranks = metadata.get("optimizer_ranks")
    if (metadata.get("checkpoint_format_version") != CHECKPOINT_FORMAT_VERSION or not isinstance(ranks, list)
            or not ranks or ranks != list(range(len(ranks)))):
        return False
    compute_dtype = str((metadata.get("precision_policy") or {}).get("compute_dtype", "")).removeprefix("torch.")
    if compute_dtype not in ("float32", "bfloat16"):
        return False
    requires_cuda = str((metadata.get("precision_policy") or {}).get("device", "cpu")).startswith("cuda")
    if phase == "base":
        states = (metadata.get("dataloader") or {}).get("states")
        if (not isinstance(states, list) or len(states) != len(ranks)
                or any(not isinstance(item, dict) or not isinstance(item.get("config"), dict)
                       for item in states)):
            return False
        loop = metadata.get("loop_state")
        if not isinstance(loop, dict):
            return False
        try:
            validate_base_rng(loop, ranks, requires_cuda=requires_cuda)
        except (KeyError, TypeError, ValueError, RuntimeError):
            return False
        return True
    state = metadata.get("sft_resume") or {}
    rows = state.get("rank_states")
    if (state.get("format_version") != SFT_RESUME_VERSION or state.get("rng_lineage_verified") is not True
            or type(state.get("step")) is not int or state["step"] != metadata.get("step")
            or not isinstance(state.get("data_fingerprint"), str)
            or not state["data_fingerprint"]
            or not isinstance(state.get("config"), dict)
            or not isinstance(state.get("optimizer_groups"), (dict, list))
            or state.get("scaler_state") is not None
            or not isinstance(rows, list) or len(rows) != len(ranks)):
        return False
    try:
        for rank, item in enumerate(rows):
            if (not isinstance(item, dict) or item.get("rank") != rank
                    or any(not isinstance(item.get(key), dict) for key in (
                        "packer", "backward_counts", "committed_counts",
                        "task_target_counts", "source_target_counts",
                    ))):
                return False
            validate_training_rng_snapshot(item["rng"], requires_cuda=requires_cuda)
    except (KeyError, TypeError, ValueError, RuntimeError):
        return False
    return True


class CampaignError(ValueError):
    pass


class Campaign:
    def __init__(self, run_dir):
        self.root = Path(run_dir).resolve()
        self.path = self.root / "run_manifest.json"
        self.lock_path = self.root / ".campaign.lock"
        self.manifest = None

    def locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        return FileLock(str(self.lock_path), timeout=0)

    def open(self, *, mode, model_tag, base_steps, sft_steps,
             settings_sha256, dataset_sha256, tokenizer_sha256, quality_policy=None,
             source_sha256=None, gpu_budget_hours=None):
        """Call under ``locked``; fresh never adopts an existing checkpoint."""
        if mode not in {"fresh", "resume", "auto"}:
            raise CampaignError("campaign mode must be fresh, resume, or auto")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model_tag):
            raise CampaignError("model tag must be a plain directory name")
        if base_steps < 1 or sft_steps < 1:
            raise CampaignError("planned Base and SFT steps must be positive")
        for name, value in (("settings", settings_sha256), ("dataset", dataset_sha256),
                            ("tokenizer", tokenizer_sha256)):
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                raise CampaignError(f"{name} fingerprint must be lowercase SHA256")
        if source_sha256 is not None and not _is_sha256(source_sha256):
            raise CampaignError("source fingerprint must be lowercase SHA256")
        if (gpu_budget_hours is not None
                and (isinstance(gpu_budget_hours, bool)
                     or not isinstance(gpu_budget_hours, (int, float))
                     or not math.isfinite(gpu_budget_hours) or gpu_budget_hours <= 0)):
            raise CampaignError("campaign GPU budget hours must be positive and finite")
        quality_policy_sha256 = _quality_policy_digest(quality_policy)
        if self.path.is_symlink():
            raise CampaignError("run manifest symbolic link is not allowed")
        exists = self.path.exists()
        if mode == "fresh" and exists or mode == "resume" and not exists:
            raise CampaignError(f"campaign {mode} conflicts with run manifest at {self.path}")
        if exists:
            self.manifest = self._read()
            expected = {
                "model_tag": model_tag, "target_steps": {"base": base_steps, "sft": sft_steps},
                "settings_sha256": settings_sha256, "dataset_sha256": dataset_sha256,
                "tokenizer_sha256": tokenizer_sha256,
            }
            if self.manifest.get("source_sha256") is not None:
                expected["source_sha256"] = source_sha256
            for key, value in expected.items():
                if self.manifest.get(key) != value:
                    raise CampaignError(f"campaign {key} differs from its frozen manifest")
            if ("gpu_budget_hours" not in self.manifest
                    or self.manifest["gpu_budget_hours"] != gpu_budget_hours):
                raise CampaignError("campaign GPU budget differs from its frozen manifest")
            if (quality_policy is not None
                    and self.manifest.get("quality_policy_sha256") != quality_policy_sha256):
                raise CampaignError("quality policy differs from its frozen manifest")
        else:
            for phase_dir in ("base_checkpoints", "chatsft_checkpoints"):
                if any((self.root / phase_dir).rglob("meta_*.json")):
                    raise CampaignError("checkpoints exist without a run manifest; choose an empty fresh directory")
            self.manifest = {
                "schema_version": 1, "run_id": uuid4().hex,
                "model_tag": model_tag,
                "target_steps": {"base": base_steps, "sft": sft_steps},
                "settings_sha256": settings_sha256,
                "dataset_sha256": dataset_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "source_sha256": source_sha256,
                "quality_policy": quality_policy,
                "quality_policy_sha256": quality_policy_sha256,
                "gpu_budget_hours": gpu_budget_hours,
                "created_at_utc": _now(), "updated_at_utc": _now(),
                "stages": {name: {"status": "pending"} for name in STAGES},
                "base_training_attempts": [],
                "external_evaluations": [],
                "sft_training_attempts": [],
            }
            self._save()
        return self.manifest

    def load(self):
        self.manifest = self._read()
        return self.manifest

    def _read(self):
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise CampaignError(f"cannot read run manifest {self.path}: {error}") from error
        if (not isinstance(value, dict) or value.get("schema_version") != 1
                or not re.fullmatch(r"[0-9a-f]{32}", value.get("run_id", ""))
                or not isinstance(value.get("stages"), dict)
                or set(value["stages"]) != set(STAGES)):
            raise CampaignError("run manifest has an invalid schema")
        if value.get("quality_policy_sha256") != _quality_policy_digest(value.get("quality_policy")):
            raise CampaignError("run manifest quality policy digest does not match")
        if value.get("source_sha256") is not None and not _is_sha256(value["source_sha256"]):
            raise CampaignError("run manifest source fingerprint is invalid")
        cap_hours = value.get("gpu_budget_hours")
        if (cap_hours is not None
                and (isinstance(cap_hours, bool) or not isinstance(cap_hours, (int, float))
                     or not math.isfinite(cap_hours) or cap_hours <= 0)):
            raise CampaignError("run manifest GPU budget is invalid")
        attempt_ids = set()
        for name, stages, training in (
                ("base_training_attempts", ("base",), True),
                ("external_evaluations", ("base_eval", "sft_eval"), False),
                ("sft_training_attempts", ("sft",), True)):
            attempts = value.setdefault(name, [])
            if (not isinstance(attempts, list)
                    or any(not _valid_gpu_attempt(item, stages, training=training)
                           for item in attempts)):
                raise CampaignError(f"run manifest has invalid {name}")
            for item in attempts:
                if item["attempt_id"] in attempt_ids:
                    raise CampaignError("run manifest repeats a GPU attempt ID")
                attempt_ids.add(item["attempt_id"])
        seed = value.get("sft_seed_base_eval_gpu_seconds", 0.0)
        if (isinstance(seed, bool) or not isinstance(seed, (int, float))
                or not math.isfinite(seed) or seed < 0):
            raise CampaignError("run manifest has an invalid SFT budget seed")
        return value

    def _save(self):
        self.manifest["updated_at_utc"] = _now()
        _atomic_json(self.path, self.manifest)

    def _checkpoint(self, phase):
        folder = "base_checkpoints" if phase == "base" else "chatsft_checkpoints"
        directory = self.root / folder / self.manifest["model_tag"]
        if not directory.is_dir() or not any(directory.glob("meta_*.json")):
            return None
        try:
            step, rejected = find_last_step(directory, purpose="resume", return_details=True)
        except (CheckpointError, FileNotFoundError) as error:
            raise CampaignError(f"{phase} has no valid resumable checkpoint: {error}") from error
        metadata = _read_metadata(directory, step)
        identity = metadata.get("run_identity") or {}
        if identity.get("run_id") != self.manifest["run_id"]:
            raise CampaignError(f"{phase} checkpoint belongs to a different run_id")
        if step > self.manifest["target_steps"][phase]:
            raise CampaignError(f"{phase} checkpoint exceeds the frozen target step")
        if metadata.get("tokenizer", {}).get("sha256") != self.manifest["tokenizer_sha256"]:
            raise CampaignError(f"{phase} tokenizer fingerprint differs from the campaign")
        if metadata.get("campaign_dataset_sha256") != self.manifest["dataset_sha256"]:
            raise CampaignError(f"{phase} data fingerprint is missing or differs from the campaign")
        return {
            "step": step, "checkpoint_id": metadata["checkpoint_id"],
            "metadata": metadata, "rejected_newer_steps": rejected,
            "directory": directory,
        }

    def _verify_sft_source(self, base, sft):
        if sft is None:
            return
        if base is None or self.manifest["stages"]["base"]["status"] != "completed":
            raise CampaignError("SFT checkpoint exists without a completed Base source")
        directory = sft["directory"]
        first = min(int(path.stem.removeprefix("meta_")) for path in directory.glob("meta_*.json"))
        initial = json.loads((directory / f"meta_{first:06d}.json").read_text(encoding="utf-8"))
        if initial.get("source_checkpoint_id") != base["checkpoint_id"]:
            raise CampaignError("SFT source checkpoint ID differs from the completed Base checkpoint")

    def _quarantine_newer_checkpoints(self, phase, checkpoint):
        if checkpoint is None:
            return
        for item in checkpoint["rejected_newer_steps"]:
            archive = quarantine_rejected_checkpoint(
                checkpoint["directory"], item["step"], reason=item["reason"],
                fallback_step=checkpoint["step"], fallback_id=checkpoint["checkpoint_id"],
                run_id=self.manifest["run_id"],
            )
            self.manifest.setdefault("quarantined_checkpoints", []).append({
                **item, "phase": phase, "path": str(archive.relative_to(self.root)),
                "resumed_from_step": checkpoint["step"],
            })
            self._save()

    def _validate_report(self, stage, record, checkpoint):
        path = self.root / record["path"]
        if not path.is_file() or sha256_file(path) != record["sha256"]:
            raise CampaignError(f"{stage} report is missing or changed: {path}")
        report = json.loads(path.read_text(encoding="utf-8"))
        model = report.get("checkpoint") if stage == "base_eval" else report.get("model")
        if not isinstance(model, dict) or model.get("checkpoint_id") != checkpoint["checkpoint_id"]:
            return False
        if (model.get("run_identity") or {}).get("run_id") != self.manifest["run_id"]:
            raise CampaignError(f"{stage} report has a different run identity")
        if stage == "base_eval":
            overall = report.get("overall") or {}
            evaluation = report.get("evaluation") or {}
            if (evaluation.get("split") != "test" or not isinstance(evaluation.get("steps"), int)
                    or evaluation["steps"] <= 0
                    or evaluation.get("tokenizer_sha256") != self.manifest["tokenizer_sha256"]
                    or not _is_sha256(evaluation.get("data_fingerprint_sha256"))
                    or overall.get("scored_bytes", 0) <= 0
                    or overall.get("target_count", 0) <= 0
                    or overall.get("sample_count", 0) <= 0
                    or not isinstance(overall.get("bpb"), (float, int))
                    or not math.isfinite(overall["bpb"])):
                raise CampaignError("Base evaluation report lacks valid test data and target coverage")
        else:
            protocol = report.get("protocol") or {}
            if not isinstance(protocol, dict):
                raise CampaignError("SFT evaluation report has no protocol object")
            payload = {key: protocol.get(key) for key in
                       ("version", "suite_sha256", "tokenizer_sha256", "settings")}
            canonical = lambda value: json.dumps(
                value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
            expected_hash = hashlib.sha256(canonical(payload)).hexdigest()
            expected_run_hash = hashlib.sha256(canonical({
                **payload, "checkpoint_id": checkpoint["checkpoint_id"],
            })).hexdigest()
            overall = report.get("overall") or {}
            items = report.get("items")
            coverage = (report.get("generation") or {}).get("coverage") or {}
            if (protocol.get("protocol_sha256") != expected_hash
                    or protocol.get("checkpoint_id") != checkpoint["checkpoint_id"]
                    or protocol.get("run_sha256") != expected_run_hash
                    or protocol.get("tokenizer_sha256") != self.manifest["tokenizer_sha256"]
                    or not _is_sha256(protocol.get("suite_sha256"))
                    or not isinstance(items, list) or not items
                    or any(not isinstance(item, dict) or not isinstance(item.get("id"), str)
                           for item in items)
                    or len({item["id"] for item in items}) != len(items)
                    or overall.get("total") != len(items)
                    or coverage.get("completed") != len(items)
                    or coverage.get("expected") != len(items)
                    or any(type(item.get("normalized_correct")) is not bool for item in items)
                    or type(overall.get("correct")) is not int
                    or overall["correct"] != sum(item["normalized_correct"] for item in items)
                    or not isinstance(overall.get("accuracy"), (int, float))
                    or not math.isfinite(overall["accuracy"])
                    or not math.isclose(overall["accuracy"], overall["correct"] / len(items),
                                        rel_tol=0.0, abs_tol=1e-12)):
                raise CampaignError("SFT evaluation report lacks a valid protocol or full item coverage")
            policy = self.manifest.get("quality_policy")
            if policy is not None and (protocol["suite_sha256"] != policy["suite_sha256"]
                                       or protocol["protocol_sha256"] != policy["protocol_sha256"]):
                raise CampaignError("SFT evaluation report differs from the frozen quality policy")
        return True

    def _evaluation_elapsed(self, attempt):
        if attempt.get("boot_id") is not None and attempt["boot_id"] == _boot_id():
            elapsed = (time.monotonic_ns() - attempt["started_monotonic_ns"]) / 1e9
        else:
            started = datetime.fromisoformat(attempt["started_at_utc"])
            elapsed = (datetime.now(timezone.utc) - started).total_seconds()
        if not math.isfinite(elapsed) or elapsed < 0:
            raise CampaignError("cannot settle external evaluation: clock moved backwards")
        return elapsed

    def _process_alive(self, attempt, name):
        if attempt.get("boot_id") != _boot_id():
            return False
        pid = attempt.get(f"{name}_pid")
        ticks = attempt.get(f"{name}_start_ticks")
        return (type(pid) is int and pid > 0 and ticks is not None
                and _process_start_ticks(pid) == ticks)

    def _worker_alive(self, attempt):
        return (self._process_alive(attempt, "worker")
                or self._process_alive(attempt, "child"))

    def _all_gpu_attempts(self):
        for name in ("base_training_attempts", "external_evaluations", "sft_training_attempts"):
            yield from self.manifest[name]

    def _start_gpu_attempt(self, stage, gpu_count, checkpoint_id, worker_pid, *, used=None):
        attempt = {
            "attempt_id": uuid4().hex, "stage": stage, "gpu_count": gpu_count,
            "checkpoint_id": checkpoint_id, "started_at_utc": _now(),
            "started_monotonic_ns": time.monotonic_ns(), "boot_id": _boot_id(),
            "worker_pid": worker_pid,
            "worker_start_ticks": _process_start_ticks(worker_pid) if worker_pid else None,
            "status": "running",
        }
        if stage in ("base", "sft"):
            attempt["starting_used_gpu_seconds"] = used
        name = ("base_training_attempts" if stage == "base" else
                "sft_training_attempts" if stage == "sft" else "external_evaluations")
        self.manifest[name].append(attempt)
        self._save()
        return attempt["attempt_id"]

    def set_attempt_child_pid(self, attempt_id, child_pid):
        """Keep an orphaned GPU child visible if its wrapper is killed externally."""
        if type(child_pid) is not int or child_pid < 1:
            raise CampaignError("GPU child PID must be positive")
        matches = [item for item in self._all_gpu_attempts()
                   if item["attempt_id"] == attempt_id]
        if len(matches) != 1 or matches[0]["status"] != "running":
            raise CampaignError("GPU attempt is not running")
        attempt = matches[0]
        if attempt.get("child_pid") is not None and attempt["child_pid"] != child_pid:
            raise CampaignError("GPU attempt already binds a different child")
        attempt["child_pid"] = child_pid
        attempt["child_start_ticks"] = _process_start_ticks(child_pid)
        self._save()

    def _finish_evaluation_attempt(self, attempt, status):
        if attempt["status"] != "running":
            return attempt
        elapsed = self._evaluation_elapsed(attempt)
        attempt.update(status=status, finished_at_utc=_now(), elapsed_seconds=elapsed,
                       gpu_seconds=elapsed * attempt["gpu_count"])
        self._save()
        return attempt

    def _settle_interrupted_evaluations(self):
        for attempt in self._all_gpu_attempts():
            if attempt["status"] == "running" and not self._worker_alive(attempt):
                self._finish_evaluation_attempt(attempt, "interrupted")

    def _external_gpu_seconds(self, stage):
        return sum(item["gpu_seconds"] for item in self.manifest["external_evaluations"]
                   if item["stage"] == stage and item["status"] != "running")

    def _checkpoint_budget(self, phase, checkpoint):
        if checkpoint is None:
            return None
        metadata = checkpoint["metadata"]
        budget = ((metadata.get("optimization_run") or {}).get("budget") if phase == "base"
                  else metadata.get("sft_budget"))
        if budget is None:
            return None
        if not isinstance(budget, dict):
            raise CampaignError(f"{phase} checkpoint has an invalid GPU budget")
        cap = budget.get("total_gpu_seconds")
        used = budget.get("used_gpu_seconds")
        if (isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap)
                or cap <= 0 or isinstance(used, bool) or not isinstance(used, (int, float))
                or not math.isfinite(used) or used < 0):
            raise CampaignError(f"{phase} checkpoint has an invalid GPU budget")
        if phase == "base":
            ledger_path = checkpoint["directory"] / "budget_ledger.json"
            if ledger_path.is_file():
                try:
                    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
                    ledger_cap = ledger["total_gpu_seconds"]
                    ledger_used = ledger["used_gpu_seconds"]
                except (OSError, ValueError, KeyError, TypeError) as error:
                    raise CampaignError("Base GPU budget sidecar is invalid") from error
                if (not isinstance(ledger_cap, (int, float)) or not math.isfinite(ledger_cap)
                        or not math.isclose(ledger_cap, cap, rel_tol=0, abs_tol=1e-6)
                        or isinstance(ledger_used, bool)
                        or not isinstance(ledger_used, (int, float)) or not math.isfinite(ledger_used)
                        or ledger_used < 0):
                    raise CampaignError("Base GPU budget sidecar disagrees with the checkpoint")
                used = max(used, ledger_used)
        return float(cap), float(used)

    def _base_used_gpu_seconds(self, base):
        checkpoint_budget = self._checkpoint_budget("base", base)
        cap = self.manifest.get("gpu_budget_hours")
        if cap is not None:
            cap *= 3600.0
            if checkpoint_budget is not None and not math.isclose(
                    cap, checkpoint_budget[0], rel_tol=0, abs_tol=1e-6):
                raise CampaignError("Base checkpoint budget differs from the frozen campaign cap")
            if base is not None and checkpoint_budget is None:
                raise CampaignError("budgeted Base checkpoint has no GPU budget")
        elif checkpoint_budget is not None:
            raise CampaignError("Base checkpoint has a GPU budget but the campaign has no frozen cap")
        if cap is None:
            return None
        attempt_floor = max((item["starting_used_gpu_seconds"] + item["gpu_seconds"]
                             for item in self.manifest["base_training_attempts"]
                             if item["status"] != "running"
                             and item["starting_used_gpu_seconds"] is not None),
                            default=0.0)
        return cap, max(checkpoint_budget[1] if checkpoint_budget else 0.0, attempt_floor)

    def _evaluation_budget(self, stage, base, sft):
        budget = (self._base_used_gpu_seconds(base) if stage == "base_eval"
                  else self._sft_used_gpu_seconds(base, sft))
        if budget is None:
            return None
        cap, used = budget
        used += self._external_gpu_seconds(stage)
        return cap, used

    def _campaign_budget_summary(self, base, sft):
        budget = self._evaluation_budget("sft_eval", base, sft)
        if budget is None:
            return None
        cap, used = budget
        if used > cap + 1e-6:
            raise CampaignError("campaign GPU budget was exceeded; acceptance is blocked")
        return {"total_gpu_seconds": cap, "charged_gpu_seconds": used,
                "remaining_gpu_seconds": max(0.0, cap - used)}

    def _sft_used_gpu_seconds(self, base, sft):
        base_budget = self._base_used_gpu_seconds(base)
        sft_budget = self._checkpoint_budget("sft", sft)
        if base_budget is None:
            if sft_budget is not None:
                raise CampaignError("SFT checkpoint budget lacks a Base campaign cap")
            return None
        if (sft_budget is not None
                and not math.isclose(base_budget[0], sft_budget[0], rel_tol=0, abs_tol=1e-6)):
            raise CampaignError("SFT checkpoint budget differs from the Base campaign cap")
        base_eval_seconds = self._external_gpu_seconds("base_eval")
        seed = self.manifest.get("sft_seed_base_eval_gpu_seconds", 0.0)
        late_base_eval_seconds = max(0.0, base_eval_seconds - seed)
        attempt_floor = max((item["starting_used_gpu_seconds"] + item["gpu_seconds"]
                             for item in self.manifest["sft_training_attempts"]
                             if item["status"] != "running"
                             and item["starting_used_gpu_seconds"] is not None),
                            default=0.0)
        used = max(base_budget[1] + base_eval_seconds,
                   (sft_budget[1] if sft_budget else 0.0) + late_base_eval_seconds,
                   attempt_floor + late_base_eval_seconds)
        return base_budget[0], used

    def _idle_checkpoints(self):
        base, sft = self.reconcile()
        if any(item["status"] == "running" for item in self._all_gpu_attempts()):
            raise CampaignError("another GPU attempt is still running")
        return base, sft

    def start_external_evaluation(self, stage, gpu_count=1, *, worker_pid=None):
        """Persist a charged attempt before the GPU process starts; call under lock."""
        if stage not in ("base_eval", "sft_eval") or type(gpu_count) is not int or gpu_count < 1:
            raise CampaignError("external evaluation needs a valid stage and positive GPU count")
        base, sft = self._idle_checkpoints()
        source = base if stage == "base_eval" else sft
        phase = "base" if stage == "base_eval" else "sft"
        if source is None or self.manifest["stages"][phase]["status"] != "completed":
            raise CampaignError(f"{stage} has no completed source checkpoint")
        limit = None
        budget = self._evaluation_budget(stage, base, sft)
        if budget is not None:
            cap, used = budget
            # Keep a small margin for process termination and ledger fsync.
            limit = (cap - used) / gpu_count - 1.0
            if limit <= 0:
                raise CampaignError(f"{stage} has no remaining GPU budget for a new evaluation")
        attempt_id = self._start_gpu_attempt(
            stage, gpu_count, source["checkpoint_id"], worker_pid,
        )
        return attempt_id, limit

    def start_sft_training(self, gpu_count=1, *, worker_pid=None):
        """Persist a whole SFT invocation so failure before its first save is charged."""
        if type(gpu_count) is not int or gpu_count < 1:
            raise CampaignError("SFT training needs a positive GPU count")
        base, sft = self._idle_checkpoints()
        if (base is None or self.manifest["stages"]["base"]["status"] != "completed"
                or self.manifest["stages"]["base_eval"]["status"] != "completed"
                or self.manifest["stages"]["sft"]["status"] not in ("pending", "resumable")):
            raise CampaignError("SFT training needs completed Base/evaluation and an unfinished SFT")
        budget = self._sft_used_gpu_seconds(base, sft)
        used = None
        limit = None
        if budget is not None:
            cap, used = budget
            if not any(item["stage"] == "base_eval" and item["status"] == "completed"
                       and item["checkpoint_id"] == base["checkpoint_id"]
                       for item in self.manifest["external_evaluations"]):
                raise CampaignError("budgeted Base evaluation lacks a successful charged attempt")
            if cap - used <= 360.0 * gpu_count:
                raise CampaignError("insufficient campaign GPU budget for SFT reserve and first step")
            limit = (cap - used) / gpu_count - 1.0
        self._quarantine_newer_checkpoints("sft", sft)
        self.manifest["sft_seed_base_eval_gpu_seconds"] = self._external_gpu_seconds("base_eval")
        attempt_id = self._start_gpu_attempt(
            "sft", gpu_count, sft["checkpoint_id"] if sft else base["checkpoint_id"],
            worker_pid, used=used,
        )
        return attempt_id, limit, None if used is None else used / 3600.0

    def start_base_training(self, gpu_count=1, *, worker_pid=None,
                            minimum_gpu_seconds=0.0):
        """Charge even a Base invocation that exits before its first checkpoint."""
        if (type(gpu_count) is not int or gpu_count < 1
                or not math.isfinite(minimum_gpu_seconds) or minimum_gpu_seconds < 0):
            raise CampaignError("Base training needs a positive GPU count and valid minimum budget")
        base, _ = self._idle_checkpoints()
        if self.manifest["stages"]["base"]["status"] == "completed":
            raise CampaignError("Base training is already complete")
        budget = self._base_used_gpu_seconds(base)
        used = None
        limit = None
        if budget is not None:
            cap, used = budget
            if cap - used <= minimum_gpu_seconds + gpu_count:
                raise CampaignError("insufficient campaign GPU budget for another Base step and save")
            limit = (cap - used) / gpu_count - 1.0
        self._quarantine_newer_checkpoints("base", base)
        attempt_id = self._start_gpu_attempt(
            "base", gpu_count, base["checkpoint_id"] if base else None,
            worker_pid, used=used,
        )
        return attempt_id, limit, None if used is None else used / 3600.0

    def finish_external_evaluation(self, attempt_id, *, succeeded):
        """Idempotently settle one attempt, including failed evaluation time."""
        if self.manifest is None:
            self.load()
        matches = [item for item in self._all_gpu_attempts()
                   if item["attempt_id"] == attempt_id]
        if len(matches) != 1:
            raise CampaignError("unknown external evaluation attempt")
        if matches[0]["status"] == "running" and self._process_alive(matches[0], "child"):
            raise CampaignError("GPU child is still running; settle it before finishing the attempt")
        return self._finish_evaluation_attempt(matches[0], "completed" if succeeded else "failed")

    def spent_gpu_hours_for_sft(self, *, minimum_gpu_seconds=360.0):
        """Return Base checkpoint plus all Base evaluation charges for fresh SFT."""
        if not math.isfinite(minimum_gpu_seconds) or minimum_gpu_seconds < 0:
            raise CampaignError("SFT minimum GPU seconds must be finite and nonnegative")
        base, sft = self.reconcile()
        if base is None or any(
                self.manifest["stages"][stage]["status"] != "completed"
                for stage in ("base", "base_eval")):
            raise CampaignError("SFT needs a completed Base checkpoint and evaluation")
        budget = self._sft_used_gpu_seconds(base, sft)
        if budget is None:
            return None
        if not any(item["stage"] == "base_eval" and item["status"] == "completed"
                   and item["checkpoint_id"] == base["checkpoint_id"]
                   for item in self.manifest["external_evaluations"]):
            raise CampaignError("budgeted Base evaluation lacks a successful charged attempt")
        cap, used = budget
        if cap - used <= minimum_gpu_seconds:
            raise CampaignError("insufficient campaign GPU budget for SFT reserve and first step")
        return used / 3600.0

    def reconcile(self):
        """Trust verified disk artifacts over a stale running marker."""
        if self.manifest is None:
            self.load()
        self._settle_interrupted_evaluations()
        base = self._checkpoint("base")
        base_stage = self.manifest["stages"]["base"]
        base_stage.clear()
        if base is None:
            base_stage["status"] = "pending"
        else:
            status, reason = "resumable", None
            if base["step"] == self.manifest["target_steps"]["base"]:
                try:
                    require_completed_checkpoint(base["directory"], "base", base["step"], base["metadata"])
                    status = "completed"
                except (OSError, KeyError, TypeError, ValueError) as error:
                    reason = str(error)
            base_stage.update(status=status,
                              step=base["step"], checkpoint_id=base["checkpoint_id"],
                              rejected_newer_steps=base["rejected_newer_steps"], release_error=reason)
        sft = self._checkpoint("sft")
        self._verify_sft_source(base, sft)
        sft_stage = self.manifest["stages"]["sft"]
        sft_stage.clear()
        if sft is None:
            sft_stage["status"] = "pending"
        else:
            state = sft["metadata"].get("sft_resume") or {}
            early_stopped = (state.get("early_stop_state") or {}).get("stopped") is True
            budget_stopped = (sft["metadata"].get("sft_budget") or {}).get("budget_stopped") is True
            updates_complete = early_stopped or sft["step"] == self.manifest["target_steps"]["sft"]
            status, reason = "resumable", None
            if updates_complete and not budget_stopped:
                try:
                    report_path = sft["directory"] / f"sft_eval_{sft['step']:06d}.json"
                    report = parse_training_row(report_path.read_text(encoding="utf-8"))
                    validate_sft_final_eval_report(report, sft["step"], sft["checkpoint_id"],
                                                   metadata=sft["metadata"])
                    if report["status"] == "evaluation_unqualified":
                        status = "evaluation_unqualified"
                        reason = report["validation"]["qualification"].get("reason")
                    elif report["status"] == "evaluation_failed":
                        reason = report["error"]
                    else:
                        require_completed_checkpoint(sft["directory"], "sft", sft["step"], sft["metadata"])
                        status = "completed"
                except (OSError, KeyError, TypeError, ValueError) as error:
                    reason = str(error)
            sft_stage.update(status=status,
                             step=sft["step"], checkpoint_id=sft["checkpoint_id"],
                             rejected_newer_steps=sft["rejected_newer_steps"], release_error=reason)
        for stage, source in (("base_eval", base), ("sft_eval", sft)):
            current = self.manifest["stages"][stage]
            if current.get("status") == "completed" and "report" in current and source is not None:
                if (current.get("checkpoint_id", source["checkpoint_id"]) == source["checkpoint_id"]
                        and self._validate_report(stage, current["report"], source)):
                    continue
            self.manifest["stages"][stage] = {"status": "pending"}
        self._save()
        return base, sft

    def next_action(self):
        base, sft = self.reconcile()
        stages = self.manifest["stages"]
        if stages["base"]["status"] != "completed":
            base_state = (base["metadata"].get("optimization_run") or {}) if base else {}
            if base_state.get("terminal_work_complete") and not base_state.get("final_evaluation_complete"):
                raise CampaignError("Base finished without required validation; release is unavailable")
            return ("base_train", base["step"] if base else None)
        if stages["base_eval"]["status"] != "completed":
            return ("base_eval", base["step"])
        if sft is not None:
            try:
                require_training_chat_binding(sft["metadata"], "sft_resume", self.manifest["tokenizer_sha256"])
            except ValueError as error:
                raise CampaignError(f"SFT step {sft['step']} has an invalid chat binding: {error}") from error
        if stages["sft"]["status"] == "evaluation_unqualified":
            raise CampaignError(f"SFT final validation did not qualify: {stages['sft']['release_error']}")
        if stages["sft"]["status"] != "completed":
            return ("chat_sft", sft["step"] if sft else None)
        if stages["sft_eval"]["status"] != "completed":
            return ("sft_eval", sft["step"])
        if (self.root / "acceptance.json").is_file():
            accepted = json.loads((self.root / "acceptance.json").read_text(encoding="utf-8"))
            budget_summary = self._campaign_budget_summary(base, sft)
            if (accepted.get("run_id") == self.manifest["run_id"]
                    and accepted.get("acceptance_gate_version") == ACCEPTANCE_GATE_VERSION
                    and accepted.get("quality_policy_sha256") == self.manifest.get("quality_policy_sha256")
                    and accepted.get("checkpoints", {}).get("base", {}).get("checkpoint_id") == base["checkpoint_id"]
                    and accepted.get("checkpoints", {}).get("sft", {}).get("checkpoint_id") == sft["checkpoint_id"]
                    and accepted.get("evaluation_reports") == {
                        stage: stages[stage]["report"] for stage in ("base_eval", "sft_eval")}
                    and accepted.get("gpu_budget") == budget_summary
                    and not any(item["status"] == "running" for item in self._all_gpu_attempts())
                    and accepted.get("resumable") is True and accepted.get("inferable") is True
                    and accepted.get("quality_passed") is not False):
                return ("done", None)
        return ("accept", None)

    def record_evaluation(self, stage, report_path):
        if stage not in {"base_eval", "sft_eval"}:
            raise CampaignError("evaluation stage must be base_eval or sft_eval")
        base, sft = self.reconcile()
        source = base if stage == "base_eval" else sft
        if source is None or self.manifest["stages"]["base" if stage == "base_eval" else "sft"]["status"] != "completed":
            raise CampaignError(f"{stage} has no completed source checkpoint")
        if (self._checkpoint_budget("base" if stage == "base_eval" else "sft", source) is not None
                and not any(item["stage"] == stage and item["status"] == "completed"
                            and item["checkpoint_id"] == source["checkpoint_id"]
                            for item in self.manifest["external_evaluations"])):
            raise CampaignError(f"{stage} has no successful charged evaluation attempt")
        path = Path(report_path).resolve()
        if not path.is_relative_to(self.root):
            raise CampaignError("evaluation report must be inside the run directory")
        record = {"path": path.relative_to(self.root).as_posix(), "sha256": sha256_file(path)}
        if not self._validate_report(stage, record, source):
            raise CampaignError("evaluation report belongs to a different checkpoint")
        self.manifest["stages"][stage] = {"status": "completed", "report": record,
                                           "checkpoint_id": source["checkpoint_id"]}
        self._save()
        return record

    def find_base_report(self, *, split="test"):
        base, _ = self.reconcile()
        if base is None:
            raise CampaignError("no verified Base checkpoint")
        folder = self.root / "base_eval"
        candidates = []
        for path in folder.glob("*_bpb_*.json"):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (report.get("checkpoint", {}).get("checkpoint_id") == base["checkpoint_id"]
                    and report.get("evaluation", {}).get("split") == split):
                candidates.append(path)
        if not candidates:
            raise CampaignError(f"no {split} Base BPB report for the current checkpoint")
        return sorted(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))[-1]

    def accept(self):
        base, sft = self.reconcile()
        if any(self.manifest["stages"][stage]["status"] != "completed" for stage in STAGES):
            raise CampaignError("all stages and their evaluation reports must complete before acceptance")
        if any(item["status"] == "running" for item in self._all_gpu_attempts()):
            raise CampaignError("a GPU attempt is still running; acceptance is blocked")
        budget_summary = self._campaign_budget_summary(base, sft)
        loaded = {}
        restore_errors = []
        inference_errors = []
        for phase, checkpoint in (("base", base), ("sft", sft)):
            metadata = checkpoint["metadata"]
            integrity = None
            try:
                _, optimizer, verified, _ = load_checkpoint_with_tokenizer(
                    checkpoint["directory"], checkpoint["step"], "cpu", load_optimizer=True,
                    mmap=True, expected_resume=metadata,
                )
                integrity = verified["checkpoint_file_integrity"]
                if optimizer is None or not _has_exact_resume_state(verified, phase):
                    restore_errors.append(f"{phase}: optimizer or exact per-rank resume state is incomplete")
                del optimizer
            except Exception as error:
                restore_errors.append(f"{phase}: {type(error).__name__}: {error}")
            loaded[phase] = {"step": checkpoint["step"],
                             "checkpoint_id": checkpoint["checkpoint_id"],
                             "tokenizer_sha256": metadata["tokenizer"]["sha256"],
                             "file_integrity": integrity}
        if loaded["base"]["tokenizer_sha256"] != loaded["sft"]["tokenizer_sha256"]:
            raise CampaignError("Base and SFT checkpoints bind different tokenizers")
        try:
            cpu_device = torch.device("cpu")
            model, tokenizer, _ = build_model(
                sft["directory"], sft["step"], cpu_device, "eval",
                attention_backend="sdpa",
                precision_policy=resolve_precision_policy(cpu_device, "float32"),
            )
            model.eval()
            with torch.no_grad():
                bos = tokenizer.get_bos_token_id()
                logits = model(torch.tensor([[bos, bos]], dtype=torch.long),
                               logits_mode="last")
            if logits.shape != (1, 1, model.config.vocab_size) or not torch.isfinite(logits).all():
                raise ValueError("SFT model produced invalid one-token logits")
        except Exception as error:
            inference_errors.append(f"sft: {type(error).__name__}: {error}")
        reports = {stage: self.manifest["stages"][stage]["report"]
                   for stage in ("base_eval", "sft_eval")}
        policy = self.manifest.get("quality_policy")
        if policy is None:
            quality_passed = None
            quality_reason = "No sealed test suite and predeclared quality threshold were supplied"
        else:
            report_path = self.root / reports["sft_eval"]["path"]
            scored = json.loads(report_path.read_text(encoding="utf-8"))
            total = scored["overall"]["total"]
            accuracy = scored["overall"]["accuracy"]
            isolation = scored.get("split_isolation") or {}
            audits = scored.get("split_audits")
            isolation_ok = (isinstance(audits, list) and bool(audits)
                            and isolation.get("all_audits_passed") is True
                            and isolation.get("group_audit_complete") is True
                            and isolation.get("audits_supplied") == len(audits)
                            and isolation.get("datasets") == len(audits)
                            and all(isinstance(row, dict) and row.get("status") == "pass"
                                    and row.get("group_audit_available") is True
                                    and row.get("near_scope_complete") is True
                                    and _is_sha256(row.get("report_sha256"))
                                    and _is_sha256(row.get("source_manifest_sha256"))
                                    for row in audits))
            overlap = scored.get("exact_overlap") or {}
            unseen_items = sum(item.get("slice") == "unseen" for item in scored["items"])
            overlap_ok = (overlap.get("exact_overlap_checked") is True
                          and type(overlap.get("unseen_cases_checked")) is int
                          and overlap["unseen_cases_checked"] == total
                          and unseen_items == total)
            quality_passed = (total >= policy["min_items"]
                              and accuracy >= policy["min_accuracy"]
                              and isolation_ok and overlap_ok)
            quality_reason = ("predeclared quality thresholds passed" if quality_passed
                              else f"quality gate failed: items={total}, accuracy={accuracy:.6f}, "
                                   f"split_isolation={isolation_ok}, unseen_items={unseen_items}, "
                                   f"exact_overlap={overlap_ok}")
        existing_path = self.root / "acceptance.json"
        # An old successful report cannot override a new failure on the same artifacts.
        if not restore_errors and not inference_errors and existing_path.is_file():
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            if (existing.get("run_id") == self.manifest["run_id"]
                    and existing.get("acceptance_gate_version") == ACCEPTANCE_GATE_VERSION
                    and existing.get("checkpoints") == loaded
                    and existing.get("evaluation_reports") == reports
                    and existing.get("gpu_budget") == budget_summary
                    and existing.get("quality_policy_sha256") == self.manifest.get("quality_policy_sha256")
                    and existing.get("quality_passed") == quality_passed
                    and existing.get("quality_reason") == quality_reason
                    and existing.get("resumable") is True and existing.get("inferable") is True):
                return existing
        result = {
            "schema_version": 1, "run_id": self.manifest["run_id"], "created_at_utc": _now(),
            "acceptance_gate_version": ACCEPTANCE_GATE_VERSION,
            "settings_sha256": self.manifest["settings_sha256"],
            "source_sha256": self.manifest.get("source_sha256"),
            "dataset_sha256": self.manifest["dataset_sha256"],
            "quality_policy_sha256": self.manifest.get("quality_policy_sha256"),
            "experiment_completed": True,
            "resumable": not restore_errors,
            "inferable": not inference_errors,
            "restore_errors": restore_errors,
            "inference_errors": inference_errors,
            "quality_passed": quality_passed,
            "quality_reason": quality_reason,
            "gpu_budget": budget_summary,
            "checkpoints": loaded, "evaluation_reports": reports,
        }
        _atomic_json(existing_path, result)
        return result


def choose_resumable(root, run_id=None):
    """Only auto-select when exactly one unlocked unfinished campaign exists."""
    candidates = []
    for path in Path(root).glob("*/run_manifest.json"):
        try:
            header = json.loads(path.read_bytes())
        except (OSError, ValueError):
            header = None
        if isinstance(header, dict) and header.get("kind") == "training_cycle":
            continue
        campaign = Campaign(path.parent)
        try:
            with campaign.locked():
                manifest = campaign.load()
                if run_id is not None and manifest["run_id"] != run_id:
                    continue
                campaign.reconcile()
                if (any(manifest["stages"][stage]["status"] != "completed" for stage in STAGES)
                        or not (campaign.root / "acceptance.json").is_file()):
                    candidates.append((manifest["run_id"], campaign.root))
        except Timeout:
            continue
    if len(candidates) != 1:
        raise CampaignError(f"expected one unfinished unlocked run, found {len(candidates)}: {candidates}")
    return candidates[0][1]
