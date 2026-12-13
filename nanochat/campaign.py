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
from uuid import uuid4

import torch

from filelock import FileLock, Timeout

from nanochat.checkpoint_manager import (
    CheckpointError, build_model, find_last_step, load_checkpoint_with_tokenizer,
)


STAGES = ("base", "base_eval", "sft", "sft_eval")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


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
    if (metadata.get("checkpoint_format_version") != 2 or not isinstance(ranks, list)
            or not ranks or ranks != list(range(len(ranks)))):
        return False
    if phase == "base":
        states = (metadata.get("dataloader") or {}).get("states")
        rng = (metadata.get("loop_state") or {}).get("torch_rng_states")
        return (isinstance(states, list) and len(states) == len(ranks)
                and isinstance(rng, list) and len(rng) == len(ranks)
                and all(isinstance(item, dict) and isinstance(item.get("cpu"), list)
                        for item in rng))
    state = metadata.get("sft_resume") or {}
    rows = state.get("rank_states")
    return (state.get("format_version") == 3
            and state.get("rng_lineage_verified") is True
            and isinstance(rows, list) and len(rows) == len(ranks)
            and all(isinstance(item, dict) and isinstance(item.get("rng"), dict)
                    for item in rows))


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
             source_sha256=None):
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
                "created_at_utc": _now(), "updated_at_utc": _now(),
                "stages": {name: {"status": "pending"} for name in STAGES},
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
        metadata = json.loads((directory / f"meta_{step:06d}.json").read_text(encoding="utf-8"))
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

    def _validate_report(self, stage, record, checkpoint):
        path = self.root / record["path"]
        if not path.is_file() or _digest(path) != record["sha256"]:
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
            expected_hash = hashlib.sha256(json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            overall = report.get("overall") or {}
            items = report.get("items")
            coverage = (report.get("generation") or {}).get("coverage") or {}
            if (protocol.get("protocol_sha256") != expected_hash
                    or protocol.get("tokenizer_sha256") != self.manifest["tokenizer_sha256"]
                    or not _is_sha256(protocol.get("suite_sha256"))
                    or not isinstance(items, list) or not items
                    or any(not isinstance(item, dict) or not isinstance(item.get("id"), str)
                           for item in items)
                    or len({item["id"] for item in items}) != len(items)
                    or overall.get("total") != len(items)
                    or coverage.get("completed") != len(items)
                    or coverage.get("expected") != len(items)
                    or not isinstance(overall.get("accuracy"), (int, float))
                    or not math.isfinite(overall["accuracy"])):
                raise CampaignError("SFT evaluation report lacks a valid protocol or full item coverage")
            policy = self.manifest.get("quality_policy")
            if policy is not None and (protocol["suite_sha256"] != policy["suite_sha256"]
                                       or protocol["protocol_sha256"] != policy["protocol_sha256"]):
                raise CampaignError("SFT evaluation report differs from the frozen quality policy")
        return True

    def reconcile(self):
        """Trust verified disk artifacts over a stale running marker."""
        if self.manifest is None:
            self.load()
        base = self._checkpoint("base")
        base_stage = self.manifest["stages"]["base"]
        base_stage.clear()
        if base is None:
            base_stage["status"] = "pending"
        else:
            complete = (base["step"] == self.manifest["target_steps"]["base"]
                        and base["metadata"].get("optimization_run", {}).get("status") == "complete")
            base_stage.update(status="completed" if complete else "resumable",
                              step=base["step"], checkpoint_id=base["checkpoint_id"],
                              rejected_newer_steps=base["rejected_newer_steps"])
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
            complete = not budget_stopped and (early_stopped or sft["step"] == self.manifest["target_steps"]["sft"])
            sft_stage.update(status="completed" if complete else "resumable",
                             step=sft["step"], checkpoint_id=sft["checkpoint_id"],
                             rejected_newer_steps=sft["rejected_newer_steps"])
        for stage, source in (("base_eval", base), ("sft_eval", sft)):
            current = self.manifest["stages"][stage]
            if current.get("status") == "completed" and "report" in current and source is not None:
                if self._validate_report(stage, current["report"], source):
                    continue
            self.manifest["stages"][stage] = {"status": "pending"}
        self._save()
        return base, sft

    def next_action(self):
        base, sft = self.reconcile()
        stages = self.manifest["stages"]
        if stages["base"]["status"] != "completed":
            return ("base_train", base["step"] if base else None)
        if stages["base_eval"]["status"] != "completed":
            return ("base_eval", base["step"])
        if stages["sft"]["status"] != "completed":
            return ("chat_sft", sft["step"] if sft else None)
        if stages["sft_eval"]["status"] != "completed":
            return ("sft_eval", sft["step"])
        if (self.root / "acceptance.json").is_file():
            accepted = json.loads((self.root / "acceptance.json").read_text(encoding="utf-8"))
            if (accepted.get("run_id") == self.manifest["run_id"]
                    and accepted.get("checkpoints", {}).get("base", {}).get("checkpoint_id") == base["checkpoint_id"]
                    and accepted.get("checkpoints", {}).get("sft", {}).get("checkpoint_id") == sft["checkpoint_id"]
                    and accepted.get("resumable") is True and accepted.get("inferable") is True):
                return ("done", None)
        return ("accept", None)

    def record_evaluation(self, stage, report_path):
        if stage not in {"base_eval", "sft_eval"}:
            raise CampaignError("evaluation stage must be base_eval or sft_eval")
        base, sft = self.reconcile()
        source = base if stage == "base_eval" else sft
        if source is None or self.manifest["stages"]["base" if stage == "base_eval" else "sft"]["status"] != "completed":
            raise CampaignError(f"{stage} has no completed source checkpoint")
        path = Path(report_path).resolve()
        if not path.is_relative_to(self.root):
            raise CampaignError("evaluation report must be inside the run directory")
        record = {"path": path.relative_to(self.root).as_posix(), "sha256": _digest(path)}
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
        loaded = {}
        restore_errors = []
        inference_errors = []
        for phase, checkpoint in (("base", base), ("sft", sft)):
            metadata = checkpoint["metadata"]
            integrity = None
            try:
                _, optimizer, verified, _ = load_checkpoint_with_tokenizer(
                    checkpoint["directory"], checkpoint["step"], "cpu", load_optimizer=True,
                )
                integrity = verified["checkpoint_file_integrity"]
                if optimizer is None or not _has_exact_resume_state(verified, phase):
                    restore_errors.append(f"{phase}: optimizer or exact per-rank resume state is incomplete")
            except Exception as error:
                restore_errors.append(f"{phase}: {type(error).__name__}: {error}")
            loaded[phase] = {"step": checkpoint["step"],
                             "checkpoint_id": checkpoint["checkpoint_id"],
                             "tokenizer_sha256": metadata["tokenizer"]["sha256"],
                             "file_integrity": integrity}
        if loaded["base"]["tokenizer_sha256"] != loaded["sft"]["tokenizer_sha256"]:
            raise CampaignError("Base and SFT checkpoints bind different tokenizers")
        try:
            model, tokenizer, _ = build_model(
                sft["directory"], sft["step"], torch.device("cpu"), "eval",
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
            quality_passed = total >= policy["min_items"] and accuracy >= policy["min_accuracy"]
            quality_reason = ("predeclared quality thresholds passed" if quality_passed
                              else f"quality below predeclared threshold: items={total}, "
                                   f"accuracy={accuracy:.6f}")
        existing_path = self.root / "acceptance.json"
        if existing_path.is_file():
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            if (existing.get("run_id") == self.manifest["run_id"]
                    and existing.get("checkpoints") == loaded
                    and existing.get("evaluation_reports") == reports
                    and existing.get("quality_policy_sha256") == self.manifest.get("quality_policy_sha256")
                    and existing.get("resumable") is True and existing.get("inferable") is True):
                return existing
        result = {
            "schema_version": 1, "run_id": self.manifest["run_id"], "created_at_utc": _now(),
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
            "checkpoints": loaded, "evaluation_reports": reports,
        }
        _atomic_json(existing_path, result)
        return result


def choose_resumable(root, run_id=None):
    """Only auto-select when exactly one unlocked unfinished campaign exists."""
    candidates = []
    for path in Path(root).glob("*/run_manifest.json"):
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
