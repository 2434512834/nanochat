"""Persistent stage selection around the existing V2 cycle. No training code here."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from filelock import FileLock

from nanochat.local_recipe import digest
from nanochat.run_identity import _write_json_atomic
from nanochat.training_ops.formal_registry import FORMAL_ORDER, canonical
from nanochat.training_ops.window_budget import checkpoint_usage, deadline, projection
from nanochat.training_routes.admission import parse_training_row

DATA_STAGES = (
    "register", "audit", "clean", "classify", "dedup", "quality", "split", "mixture",
    "tokenizer", "encode", "pack",
)
MODEL_STAGES = ("evaluate", "infer", "candidate", "export", "quantize")
_RESEARCH_SLOTS = {
    "context": {"mid": "cpt"},
    "sft": {"specialist_sft": "distill", "agent_sft": "distill"},
    "rlvr": {"agent_rlvr": "agent"},
    "joint": {"align": "joint", "preference": "dpo"},
}
TRAIN = {}
for stage_id in FORMAL_ORDER:
    TRAIN[stage_id] = stage_id
    TRAIN.update(_RESEARCH_SLOTS.get(stage_id, {}))
STAGES = DATA_STAGES + tuple(TRAIN) + MODEL_STAGES


def select(enabled, *, start=None, end=None, only=None, skip=()):
    if not isinstance(enabled, list) or any(k not in STAGES for k in enabled) or len(set(enabled)) != len(enabled):
        raise ValueError("Require distinct enabled stages from the formal registry")
    if only and (start or end or skip):
        raise ValueError("--only cannot be combined with a range or exclusions")
    for key in (start, end, only, *skip):
        if key is not None and key not in enabled:
            raise ValueError(f"Stage is not enabled: {key}")
    left = STAGES.index(only or start) if only or start else 0
    right = STAGES.index(only or end) if only or end else len(STAGES)-1
    result = [key for key in STAGES[left:right+1] if key in enabled and key not in skip]
    if not result:
        raise ValueError("No stages selected")
    if len({canonical(key) for key in result}) != len(result):
        raise ValueError("Cannot select both Joint Training and its align alias")
    return result


def pool(key):
    if key in ("base", "mid", "cpt", "context"):
        return "base"
    if key in ("sft", "specialist_sft", "cold_start", "distill"):
        return "sft"
    if key in ("agent_sft", "agent_rlvr"):
        return "agent"
    if key in ("dpo", "preference"):
        return "dpo"
    if key in ("rlvr", "joint", "align"):
        return "rlvr"
    if key in ("evaluate", "infer", "candidate"):
        return "evaluation"
    if key in ("export", "quantize"):
        return "checkpoint"
    if key == "admission" or key in DATA_STAGES:
        return "data"
    raise ValueError(f"Unknown formal stage {key}")


def read(path):
    return parse_training_row(Path(path).read_bytes())


def candidate(record, *, verify_all_shards=False):
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint, CHECKPOINT_FAMILIES
    from nanochat.model_eligibility import require_eligible
    if (not isinstance(record, dict) or record.get("family") not in CHECKPOINT_FAMILIES
            or type(record.get("step")) is not int or record["step"] < 0):
        raise ValueError("Expected an explicit V2 candidate with a family and step")
    require_eligible(record)
    meta = _verify_candidate_checkpoint(Path(record["dir"]), record["step"], purpose="model",
                                        verify_all_shards=verify_all_shards)
    if not record.get("checkpoint_id") or meta["checkpoint_id"] != record["checkpoint_id"]:
        raise ValueError("Checkpoint no longer matches the promoted candidate")
    return meta


def approved_source(path):
    """Select a checkpoint bound to a durably committed promotion decision."""
    path = Path(path).resolve(strict=True)
    if path.name.startswith("meta_"):
        root = path.parents[2]
        matches = []
        for event in root.glob("decision-*.json"):
            decision = read(event)
            row = decision.get("candidate", {})
            if decision.get("passed") is True and Path(row.get("dir", "")).resolve() == path.parent and (
                    path.name == f"meta_{row['step']:06d}.json"):
                matches.append((event, row))
        if len(matches) != 1:
            raise ValueError("Checkpoint must identify one previously promoted V2 decision")
        (decision_file, record), = matches
    elif path.name.startswith("decision-"):
        root = path.parent
        decision = read(path)
        if decision.get("passed") is not True:
            raise ValueError("A rejected candidate cannot be promoted on rollback")
        record = decision["candidate"]
        decision_file = path
    elif path.name in ("best.json", "promoted.json"):
        root = path.parent
        record = read(path)
        matches = [event for event in root.glob("decision-*.json")
                   if (row := read(event)).get("passed") is True and row.get("candidate") == record]
        if len(matches) != 1:
            raise ValueError("Candidate lacks its original promotion record")
        decision_file, = matches
    else:
        raise ValueError("Supply a V2 best, promoted, decision or checkpoint metadata file")
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
    directory = Path(record["dir"]).resolve()
    if (not directory.is_relative_to(root)
            or directory.parent.name != CHECKPOINT_FAMILIES.get(record.get("family"))):
        raise ValueError("Source candidate outside the original run")
    if not (root / "run_manifest.json").is_file():
        raise ValueError("Candidate has no committed lifecycle journal")
    from nanochat.cycle_manifest import CycleManifest, digest as cycle_digest
    journal = CycleManifest(root, root / "plan.json", _write_json_atomic)
    index = decision_file.stem.removeprefix("decision-")
    entry = journal.state["stages"].get(index, {})
    checkpoint = entry.get("checkpoint") or {}
    if (entry.get("status") != "completed" or entry.get("mode") != record.get("mode")
            or entry.get("evaluation") != {"status": "completed", "passed": True}
            or any(checkpoint.get(field) != record.get(field) for field in ("dir", "step", "checkpoint_id"))
            or not any(item["path"] == decision_file.name for item in entry.get("artifacts", ()))):
        raise ValueError("Candidate has no committed passing promotion")
    journal.verify_artifacts(entry["artifacts"])
    meta = candidate(record, verify_all_shards=True)
    if "manifest_sha256" in checkpoint and checkpoint["manifest_sha256"] != cycle_digest(meta.get("checkpoint_manifest")):
        raise ValueError("Source checkpoint manifest differs from its committed promotion")
    from nanochat.training_ops.formal_registry import NATIVE, verify_native_identity
    kind = record.get("mode")
    if kind in ("joint", "cold_start", "context") or (kind in NATIVE and "stage_contract" in record):
        verify_native_identity(kind, meta.get("stage_training", {}), complete=True)
    return record


def export_candidate(record, directory):
    """Publish a model-only copy. It cannot be used for optimizer continuation."""
    from nanochat.checkpoint_manager import export_checkpoint_model_config
    meta = candidate(record)
    source = Path(record["dir"])
    step = record["step"]
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as scratch:
        work = Path(scratch) / "model"
        (work / "tokenizers").mkdir(parents=True)
        for path in (f"model_{step:06d}.pt", f"meta_{step:06d}.json",
                     f"tokenizers/{meta['tokenizer']['sha256']}.json"):
            shutil.copyfile(source / path, work / path)
        candidate(dict(record, dir=str(work)))
        _write_json_atomic(work / "config.json", export_checkpoint_model_config(work, step))
        work.rename(directory)


def bind_sft_parent(root, source):
    """chat_sft resolves an initial model by family and local tag."""
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
    if source["family"] not in ("base", "cpt", "dpo", "distill", "rlvr", "sft"):
        raise ValueError("General SFT needs a base, cpt, dpo, distill, rlvr or sft parent")
    dest = root / CHECKPOINT_FAMILIES[source["family"]] / "imported-parent"
    if not dest.exists():
        export_candidate(source, dest)
    if dest.is_symlink():
        raise ValueError("Invalid imported parent")
    local = dict(source, dir=str(dest))
    candidate(local)
    return local


class Window:
    """Only the launcher writes the journal. Workers receive immutable assignments."""

    def __init__(self, root, config, slots, resume):
        self.root = Path(root).resolve()
        self.file = self.root / "window.json"
        self.config = config
        self.budget = config["budget"]
        self.slots = slots
        self.resume = resume

    @contextmanager
    def locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        identity = digest(dict(config=self.config, slots=self.slots))
        previous = os.environ.pop("NANOCHAT_WINDOW_ASSIGNMENT", None)
        prior_digest = os.environ.pop("NANOCHAT_WINDOW_SHA256", None)
        try:
            with FileLock(str(self.root / ".window.lock"), timeout=0):
                now = time.time()
                if self.resume:
                    snapshot = read(self.file)
                    state = snapshot["state"]
                    if snapshot["sha256"] != digest(state) or state["identity"] != identity:
                        raise ValueError("Training window or its original inputs changed")
                    if now < state["updated_at"]:
                        raise ValueError("Clock moved backwards before resume")
                    self.state = state
                    if state["active"]:
                        self._settle("interrupted")
                else:
                    if any(p.name != ".window.lock" for p in self.root.iterdir()):
                        raise FileExistsError("New training requires an empty run directory")
                    self.state = dict(version=1, identity=identity, started=now, active=None, spent={},
                                      completed={}, attempts=[], status="running")
                    _write_json_atomic(self.root / "window-plan.json", self.config)
                self.state["status"] = "running"
                self._save()
                try:
                    yield self
                    if self.state["active"] or self.state["remaining"]:
                        raise RuntimeError("Training returned with unfinished stages")
                except BaseException as error:
                    interrupted = isinstance(error, (TimeoutError, KeyboardInterrupt)) or (
                        getattr(error, "returncode", None) in (130, 143, -2, -15))
                    self.state.update(status="paused" if interrupted else "failed",
                                      error=f"{type(error).__name__}: {error}"[:2048])
                    if self.state["active"]:
                        self._settle(self.state["status"])
                    self._save()
                    raise
                self.state.update(status="complete", error=None)
                self._save()
        finally:
            os.environ.pop("NANOCHAT_WINDOW_ASSIGNMENT", None)
            if previous is not None:
                os.environ["NANOCHAT_WINDOW_ASSIGNMENT"] = previous
            os.environ.pop("NANOCHAT_WINDOW_SHA256", None)
            if prior_digest is not None:
                os.environ["NANOCHAT_WINDOW_SHA256"] = prior_digest

    def _save(self):
        self.state["remaining"] = [k for k in self.slots if k not in self.state["completed"]]
        self.state["updated_at"] = time.time()
        _write_json_atomic(self.file, {"state": self.state, "sha256": digest(self.state)})

    def _settle(self, status):
        attempt = self.state["active"]
        attempt.update(status=status, ended_at=time.time())
        dt = attempt["ended_at"] - attempt["started_at"]
        if dt < 0:
            raise ValueError("Clock moved backwards during stage")
        spent = self.state["spent"]
        key = attempt["group"]
        spent[key] = spent.get(key, 0) + dt
        self.state["attempts"].append(attempt)
        self.state["active"] = None
        os.environ.pop("NANOCHAT_WINDOW_ASSIGNMENT", None)
        os.environ.pop("NANOCHAT_WINDOW_SHA256", None)

    def begin(self, slot, key):
        if self.state["active"] or (slot != "admission" and self.state["remaining"][:1] != [slot]):
            raise RuntimeError(f"Unexpected formal stage order at {slot}")
        now = time.time()
        group = pool(key)
        limit = deadline(self.budget, self.state["started"], group, self.state["spent"], now)
        if now >= limit:
            raise TimeoutError(f"{group} time budget exhausted before {slot}")
        folder = self.root / slot / uuid4().hex
        folder.mkdir(parents=True)
        self.state["active"] = dict(slot=slot, group=group, started_at=now, deadline=limit, path=str(folder))
        self._save()
        info = dict(group=group, deadline=limit, budget=self.budget, checkpoint_used=0,
                    forecast=projection(limit - now, self.budget.get("measurements", {}).get(group, {})))
        if key in TRAIN:
            info["checkpoint_used"] = checkpoint_usage(self.root / "cycle")
            os.environ["NANOCHAT_WINDOW_ASSIGNMENT"] = str(folder / "assignment.json")
            os.environ["NANOCHAT_WINDOW_SHA256"] = digest(info)
        _write_json_atomic(folder / "assignment.json", info)
        return folder

    def finish(self, result):
        active = self.state["active"]
        slot = active["slot"]
        folder = Path(active["path"])
        _write_json_atomic(folder / "result.json", result)
        self._settle("complete")
        if slot != "admission":
            self.state["completed"][slot] = dict(path=str(folder), result=result)
        self._save()

    def completed(self, slot):
        item = self.state["completed"].get(slot)
        if item is None:
            return None
        if read(Path(item["path"]) / "result.json") != item["result"]:
            raise ValueError(f"Stage output changed after completion: {slot}")
        return item["result"]
