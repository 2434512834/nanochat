"""Opt-in incident decisions. Never mutate a live optimizer, corpus or checkpoint."""
import errno
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from nanochat.training_routes.admission import required_text


KINDS = {"loss_spike", "nan", "inf", "gradient", "oom", "disk_full", "checkpoint_write",
         "checkpoint_read", "data_read", "environment", "zero_supervision", "flat_reward", "unknown"}
ACTIONS = {"record", "quarantine", "skip", "stop", "restore"}
# Only individually identified records, before admission into a distributed run.
ROW_KINDS = {"data_read", "environment", "zero_supervision", "loss_spike"}
METRICS = {"nan", "inf", "gradient", "flat_reward", "zero_supervision", "loss_spike"}


def validate_policy(policy):
    if (not isinstance(policy, dict) or set(policy) - {"enabled", "rules"}
            or type(policy.get("enabled")) is not bool):
        raise ValueError("Expected incidents.enabled and optional rules")
    rules = policy.get("rules", {})
    if not isinstance(rules, dict) or set(rules) - KINDS:
        raise ValueError("Unknown incident category")
    for category, rule in rules.items():
        if (not isinstance(rule, dict) or set(rule) - {"action", "consecutive"}
                or not isinstance(rule.get("action"), str) or rule["action"] not in ACTIONS):
            raise ValueError(f"Invalid action for {category}")
        limit = rule.get("consecutive", 1)
        if type(limit) is not int or limit < 1 or (category not in METRICS and limit > 1):
            raise ValueError(f"Invalid consecutive threshold for {category}")
        if rule["action"] in {"quarantine", "skip"} and category not in ROW_KINDS:
            raise ValueError(f"Cannot discard samples on {category}")
    return policy


def classify_failure(error):
    """Prefer concrete causes over wrapped text. Unclassified errors still terminate."""
    causes, seen = [], set()
    while error is not None and id(error) not in seen and len(causes) < 12:
        seen.add(id(error))
        causes.append(error)
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    message = " ".join(f"{type(e).__name__} {e}" for e in causes).casefold()
    if any(getattr(e, "errno", None) in {errno.ENOSPC, getattr(errno, "EDQUOT", -1)} for e in causes):
        return "disk_full"
    if re.search(r"no space left|disk quota|insufficient (disk|free)|disk full", message):
        return "disk_full"
    if any(isinstance(e, MemoryError) for e in causes) or re.search(r"out ?of ?memory|\boom\b", message):
        return "oom"
    if re.search(r"checkpoint|pytorchstreamwriter|torch\.save", message):
        if re.search(r"writ|save|publish|streamwriter|flush", message):
            return "checkpoint_write"
        return "checkpoint_read"
    if re.search(r"\bnan\b", message):
        return "nan"
    if re.search(r"\binf(inity)?\b", message):
        return "inf"
    if re.search(r"gradient|grad.norm", message):
        return "gradient"
    if re.search(r"no supervised|zero supervision|no valid targets|empty supervision", message):
        return "zero_supervision"
    if re.search(r"sandbox|tool execution|environment|rollout failed", message):
        return "environment"
    if re.search(r"dataloader|dataset|data read|parquet|jsonl|decodeerror", message):
        return "data_read"
    return "unknown"


def failure_context(exc, policy):
    category = classify_failure(exc)
    rule = policy.get("rules", {}).get(category, {})
    return dict(category=category, requested=rule.get("action", "stop"), action="stop",
                restore_requested=rule.get("action") == "restore" and rule.get("consecutive", 1) == 1,
                run_id=os.environ.get("NANOCHAT_RUN_ID"), retry_current_step=False,
                publish_partial_state=False)


def _reference(item):
    result = {}
    for field in ("sample_id", "source_id", "task", "source", "ref", "microbatch", "document_offset"):
        value = item.get(field)
        if value is None:
            continue
        if field == "ref" and isinstance(value, (tuple, list)) and 0 < len(value) <= 16:
            if not all(type(part) is int for part in value):
                raise ValueError("Packed references require integer coordinates")
            result[field] = list(value)
            continue
        if field == "source" and isinstance(value, Path):
            value = str(value)
        if type(value) not in (int, str) or not str(value).strip() or len(str(value)) > 1024:
            raise ValueError("Incident references require short scalar identities")
        result[field] = value
    return result


def _metric(value):
    if type(value) not in (float, int):
        raise ValueError("Supply host scalars from already reduced metrics")
    return value


class IncidentTracker:
    """One owner per stage. Read global observations once per attempted accumulation window."""
    def __init__(self, root, stage, run_id, policy, *, state=None):
        self.root = Path(root)
        self.stage = required_text(stage, "stage")
        self.run_id = required_text(run_id, "run_id")
        policy = validate_policy(policy)
        if not policy["enabled"]:
            raise ValueError("Explicitly enable recovery.incidents first")
        payload = json.dumps(policy, sort_keys=True, allow_nan=False)
        self.identity = dict(version=1, stage=stage, run_id=run_id, policy_sha256=sha256(payload.encode()).hexdigest())
        self.rules = json.loads(payload).get("rules", {})
        self.counters = dict.fromkeys(METRICS, 0)
        self.last_attempt = -1
        if state is not None:
            counts = state.get("consecutive")
            if (state.get("identity") != self.identity or type(state.get("attempt")) is not int
                    or state["attempt"] < -1 or not isinstance(counts, dict) or set(counts) != METRICS
                    or any(type(n) is not int or not 0 <= n <= state["attempt"]+1 for n in counts.values())):
                raise ValueError("Invalid incident state or changed policy")
            self.counters = counts.copy()
            self.last_attempt = state["attempt"]

    def state_dict(self):
        return dict(identity=self.identity.copy(), consecutive=self.counters.copy(), attempt=self.last_attempt)

    def act(self, category, reason, *, sample=None, offline=False, context=None, checkpoint_dir=None):
        """Write the disposition before returning it. Skip/quarantine only in offline admission."""
        from nanochat.run_identity import _write_json_atomic

        if category not in KINDS or type(offline) is not bool:
            raise ValueError("Unknown incident category or boundary")
        requested = self.rules.get(category, {}).get("action", "stop")
        action = requested
        sample = _reference(sample or {})
        if action in ("skip", "quarantine"):
            if not offline:
                action = "stop"
            elif not all(k in sample for k in ("sample_id", "task", "source_id")):
                raise ValueError("Offline exclusions require sample_id, task and source_id")
        event = dict(**self.identity, time=time.time(), attempt=self.last_attempt, category=category,
                     reason=required_text(reason, "reason")[:1024], requested=requested, action=action,
                     sample=sample, retry_started=False, context=context or {})
        if action == "restore":
            if checkpoint_dir is None:
                raise ValueError("Restore requires an explicit checkpoint directory")
            event["candidate"] = resume_candidate(checkpoint_dir, stage=self.stage, run_id=self.run_id)
        folder = self.root / ("quarantine" if action == "quarantine" else "incidents")
        folder.mkdir(parents=True, exist_ok=True)
        event["incident_id"] = uuid4().hex
        _write_json_atomic(folder / (event["incident_id"] + ".json"), event)
        return event

    def observe(self, attempt, *, loss=None, gradient_norm=None, supervision=None, reward_counts=None,
                loss_spike=None, sample=None, checkpoint_dir=None):
        """Use global target counts and (eligible groups, groups with reward variation)."""
        if type(attempt) is not int or attempt <= self.last_attempt:
            raise ValueError("Each attempt must be observed exactly once in ascending order")
        flags = {}
        values = [_metric(x) for x in (loss, gradient_norm) if x is not None]
        if values:
            flags["nan"] = any(math.isnan(x) for x in values)
            flags["inf"] = any(math.isinf(x) for x in values)
        if gradient_norm is not None:
            flags["gradient"] = not math.isfinite(gradient_norm) or gradient_norm <= 0
        if supervision is not None:
            if type(supervision) is not int or supervision < 0:
                raise ValueError("Expected global supervised tokens")
            flags["zero_supervision"] = supervision == 0
        if reward_counts is not None:
            total, varied = reward_counts
            if type(total) is not int or type(varied) is not int or not 0 <= varied <= total:
                raise ValueError("Invalid reward group counts")
            if total:
                flags["flat_reward"] = varied == 0
        details = {}
        if loss_spike is not None:
            if not isinstance(loss_spike, dict):
                raise ValueError("Expected GAP loss_spike_context or {}")
            flags["loss_spike"] = bool(loss_spike)
            if loss_spike:
                details = {k: loss_spike[k] for k in ("loss", "baseline_median", "ratio", "packed_ref_count")}
                details["packed_refs"] = [_reference(x) for x in loss_spike["packed_refs"][:8]]
        self.last_attempt = attempt
        events = []
        for key, active in flags.items():
            count = self.counters[key] = self.counters[key]+1 if active else 0
            if count >= self.rules.get(key, {}).get("consecutive", 1):
                context = {"consecutive": count}
                if key == "loss_spike":
                    context.update(details)
                if key == "flat_reward":
                    context.update(eligible_groups=reward_counts[0], varied_groups=reward_counts[1])
                events.append(self.act(key, f"{key} for {count} observations", sample=sample,
                                       context=context, checkpoint_dir=checkpoint_dir))
        return events


def resume_candidate(checkpoint_dir, *, stage, run_id):
    """Read-only suggestion for a fresh launcher. Never called from a failed worker."""
    from nanochat.checkpoint_manager import find_last_step, _read_metadata
    root = Path(checkpoint_dir).resolve()
    step, rejected = find_last_step(root, purpose="resume", return_details=True)
    metadata = _read_metadata(root, step)
    if (metadata.get("stage_id") != required_text(stage, "stage")
            or metadata.get("run_id") != required_text(run_id, "run_id")):
        raise ValueError("Resume candidate belongs to a different stage or run")
    return dict(step=step, checkpoint_id=metadata["checkpoint_id"], directory=str(root),
                rejected=rejected, requires_launcher_preflight=True)


def guard_batch_change(before, after):
    """Guard a proposed replan. Equal token budgets alone cannot establish replay equivalence."""
    def contract(plan):
        factors = ("micro_batch", "accumulation_steps", "world_size", "sequence_length")
        if any(type(plan.get(k)) is not int or plan[k] <= 0 for k in factors):
            raise ValueError("Positive integer batch factors required")
        tokens = math.prod(plan[k] for k in factors)
        if type(plan.get("global_batch_tokens")) is not int or tokens != plan["global_batch_tokens"]:
            raise ValueError("Global batch differs from product of batch factors")
        return (tokens, plan["sequence_length"], plan["world_size"],
                required_text(plan.get("objective_id"), "objective_id"),
                required_text(plan.get("normalization"), "normalization"),
                required_text(plan.get("recipe_sha256"), "recipe_sha256"))
    if contract(before) != contract(after):
        raise ValueError("Replan changes effective global batch or training objective")
    return dict(global_batch_tokens=after["global_batch_tokens"], bitwise_replay_guaranteed=False)
