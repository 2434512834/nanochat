"""Optional health checks at committed BASE/SFT boundaries.

Call from every rank in the same order. Hooks are scoped to the first forward
in each sampled attempt. Only commit() and qualified validation advance history.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import statistics
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field

import torch
import torch.distributed as dist

from nanochat.layer_monitor import observe
from nanochat.training_ops.health_samples import HealthSample


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


@torch.no_grad()
def require_finite_state(model_state, optimizer_state=None, stage_step=None):
    """Local pre-publication check. The publisher must propagate failures to peers."""
    checks = defaultdict(list)
    destinations = {}

    def visit(value, path):
        if torch.is_tensor(value):
            if not (value.is_floating_point() or value.is_complex()):
                return
            # Bound boolean scratch even for a large non-contiguous embedding.
            if value.numel() > 1 << 20:
                dim = max(range(value.ndim), key=value.size)
                for part in value.chunk(2, dim):
                    visit(part, path)
            else:
                # The master records the local parameter dtype. Older
                # checkpoints only establish FP32 as an upper limit here.
                target = destinations.get(path)
                if (target is None and value.dtype == torch.float64 and path.startswith("optimizer/state/")
                        and path.endswith(("/exp_avg", "/exp_avg_sq", "/momentum_buffer", "/second_momentum_buffer"))):
                    target = torch.float32
                if target is not None and value.dtype != target:
                    checks[value.device].append((f"{path}/{value.dtype} -> {target}", torch.isfinite(value.to(target)).all()))
                checks[value.device].append((path, torch.isfinite(value).all()))
                if path.startswith("optimizer/") and path.endswith(("/exp_avg_sq", "/second_momentum_buffer")):
                    checks[value.device].append((path + "/nonnegative", (value >= 0).all()))
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}/{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}/{index}")
        elif isinstance(value, float) and not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite checkpoint scalar in {path}")

    if isinstance(optimizer_state, dict) and (stage_step is not None or "stage_rng" in optimizer_state):
        from nanochat.optimizer_state import validate_slot_layout
        validate_slot_layout(optimizer_state["param_groups"], optimizer_state["state"],
                             require_initialized=bool(stage_step))
    if isinstance(optimizer_state, dict) and isinstance(optimizer_state.get("state"), dict):
        from nanochat.optimizer_state import validate_master, validate_slot_layout
        groups = optimizer_state.get("param_groups")
        param_moments = set()
        if isinstance(groups, list) and any(isinstance(g, dict) and g.get("kind") in ("adamw", "muon")
                                            for g in groups):
            validate_slot_layout(groups, optimizer_state["state"], require_initialized=False)
            for group in groups:
                if group["kind"] == "adamw" and group.get("state_dtype", "param") == "param":
                    param_moments.update(group["params"])
        for index, slot in optimizer_state["state"].items():
            if isinstance(slot, dict) and validate_master(slot) is not None:
                keys = ("master_weight", "exp_avg", "exp_avg_sq") if index in param_moments else ("master_weight",)
                for key in keys:
                    destinations[f"optimizer/state/{index}/{key}"] = slot["master_dtype"]
    visit(model_state, "model")
    visit(optimizer_state, "optimizer")
    for rows in checks.values():
        for (name, _), ok in zip(rows, torch.stack([x for _, x in rows]).tolist(), strict=True):
            if not ok:
                if name.endswith("/nonnegative"):
                    raise FloatingPointError(f"Negative optimizer variance in {name}")
                raise FloatingPointError(f"Nonfinite checkpoint tensor in {name}")


def _collect(function):
    """A sample must fail on all ranks before any peer starts its next collective."""
    if not dist.is_available() or not dist.is_initialized():
        return [function()]
    try:
        packet = (None, function())
    except Exception as exc:
        packet = (f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}", None)
    packets = [None] * dist.get_world_size()
    dist.all_gather_object(packets, packet)
    errors = [error for error, _ in packets if error]
    if errors:
        raise RuntimeError("Training health failure: " + ", ".join(errors))
    return [payload for _, payload in packets]


def _digest(data):
    encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass
class HealthConfig:
    enabled: bool = True
    monitor_interval: int = 100
    sample_layers: list[int] | None = None
    sample_tokens: int = 16
    sample_heads: int = 2
    sample_values: int = 1024
    activation_monitor: bool = False
    diagnostic_mode: bool = False
    record_histogram: bool = False
    token_groups: dict = field(default_factory=dict)
    window: int = 20
    alpha: float = .2
    sigma: float = 6.
    consecutive: int = 1
    cooldown: int = 100
    limits: dict = field(default_factory=dict)
    checkpoint_dir: str | None = None
    protected_skills: list[str] = field(default_factory=list)
    max_domain_drop: float = .05
    minimum_scores: dict = field(default_factory=dict)
    min_delta: float = 0.
    plateau_patience: int = 0
    plateau_decay: float = .5
    min_lr_factor: float = .125
    auto_lr: bool = False
    stop_on_regression: bool = False

    def bind(self, n_layer, vocab_size):
        for name in ("enabled", "activation_monitor", "diagnostic_mode", "record_histogram",
                     "auto_lr", "stop_on_regression"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Health {name} must be boolean")
        if self.diagnostic_mode and not self.activation_monitor:
            raise ValueError("Diagnostics need activation_monitor")
        for name, lo, hi in (("monitor_interval", 1, None), ("sample_tokens", 1, 128),
                             ("sample_heads", 1, 256), ("sample_values", 1, 65536),
                             ("window", 5, 4096), ("consecutive", 1, None),
                             ("cooldown", 0, None), ("plateau_patience", 0, None)):
            value = getattr(self, name)
            if type(value) is not int or value < lo or (hi and value > hi):
                raise ValueError(f"Invalid health {name}")
        for name in ("alpha", "sigma", "max_domain_drop", "min_delta", "plateau_decay", "min_lr_factor"):
            if not _finite(getattr(self, name)):
                raise ValueError(f"Nonfinite health {name}")
        if not (0 < self.alpha <= 1 and self.sigma > 0 and 0 <= self.max_domain_drop <= 1
                and self.min_delta >= 0 and 0 < self.plateau_decay < 1 and 2**-126 <= self.min_lr_factor <= 1):
            raise ValueError("Invalid health thresholds")
        if self.auto_lr and not self.plateau_patience:
            raise ValueError("auto_lr requires positive plateau_patience")
        if self.checkpoint_dir is not None and (not isinstance(self.checkpoint_dir, str) or not self.checkpoint_dir):
            raise ValueError("Invalid checkpoint_dir")
        if not isinstance(self.protected_skills, list) or any(
                not isinstance(k, str) or not k for k in self.protected_skills):
            raise ValueError("protected_skills must be a list of score names")
        if not isinstance(self.minimum_scores, dict) or any(
                not isinstance(k, str) or not k or not _finite(v) or not 0 <= v <= 1
                for k, v in self.minimum_scores.items()):
            raise ValueError("Invalid minimum_scores")
        if "repetition" in self.minimum_scores or "repetition" in self.protected_skills:
            raise ValueError("Repetition is lower-is-better. Use limits.repetition.max")
        if not isinstance(self.limits, dict):
            raise ValueError("Expected a map of metric limits")
        for key, rule in self.limits.items():
            if (not isinstance(key, str) or not key or not isinstance(rule, dict)
                    or set(rule) - {"min", "max", "level", "action"}
                    or any(not _finite(rule[k]) for k in ("min", "max") if k in rule)
                    or rule.get("min", -math.inf) > rule.get("max", math.inf)
                    or rule.get("level", "WARNING") not in ("INFO", "WARNING", "ERROR", "CRITICAL")
                    or rule.get("action", "warn") not in ("record", "warn", "diagnose", "stop", "wait")):
                raise ValueError(f"Invalid health rule for {key}")
        if self.sample_layers is None:
            self.sample_layers = sorted({0, n_layer - 1}) if n_layer else []
        if (not isinstance(self.sample_layers, list)
                or any(type(i) is not int or not 0 <= i < n_layer for i in self.sample_layers)
                or len(set(self.sample_layers)) != len(self.sample_layers)):
            raise ValueError("sample_layers must contain unique, existing block indices")
        if self.activation_monitor and not n_layer:
            raise ValueError("Activation hooks require native transformer blocks")
        if not isinstance(self.token_groups, dict) or len(self.token_groups) > 8:
            raise ValueError("Specify up to eight named embedding cohorts")
        for name, ids in self.token_groups.items():
            if (not isinstance(name, str) or not name or not isinstance(ids, list) or not 1 <= len(ids) <= 128
                    or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError(f"Invalid token group {name}")


def validate_monitor_config(config, *, n_layer, vocab_size):
    """Preflight against the actual architecture without constructing a training model."""
    if config == {}:
        return None
    if not isinstance(config, dict) or type(config.get("enabled")) is not bool:
        raise ValueError("Monitor configuration requires boolean enabled")
    try:
        policy = HealthConfig(**deepcopy(config))
    except TypeError as exc:
        raise ValueError(f"Invalid health configuration: {exc}") from exc
    policy.bind(n_layer, vocab_size)
    return policy


def _protocol(protocol):
    if protocol is None:
        return None
    fields = ("tokenizer", "evaluation_data", "mask", "loss", "denominator", "region", "evaluation_protocol")
    if not isinstance(protocol, dict) or any(
            not isinstance(protocol.get(key), str) or not protocol[key] for key in fields):
        raise ValueError("Missing loss comparison protocol fields")
    return deepcopy(protocol)


def validate_monitor_state(state, step, *, config, protocol):
    """Check a committed snapshot without constructing a model or joining collectives."""
    if not isinstance(state, dict):
        raise ValueError("Expected a monitor_state object")
    saved = dict(state)
    checksum = saved.pop("sha256", None)
    if (checksum != _digest(saved) or saved.get("version") != 1
            or type(saved.get("step")) is not int or saved["step"] != step
            or saved.get("config") != config or saved.get("protocol") != protocol
            or not _finite(saved.get("lr_factor"))
            or not config["min_lr_factor"] <= saved["lr_factor"] <= 1
            or (not config["auto_lr"] and saved["lr_factor"] != 1)):
        raise ValueError("Invalid or incompatible monitor_state")
    return saved


class TrainingHealth:
    def __init__(self, model, optimizer, config, *, state=None, step=0, protocol=None):
        self.model = model
        self.optimizer = optimizer
        bindings = _collect(lambda: self._initialize(config, state, step, protocol))
        if len(set(bindings)) != 1:
            raise ValueError("Health configuration or checkpoint differs across ranks")

    def _initialize(self, config, state, step, protocol):
        self.config = validate_monitor_config(
            {"enabled": True, **config},
            n_layer=len(getattr(getattr(self.model, "transformer", None), "h", ())),
            vocab_size=getattr(getattr(self.model, "config", None), "vocab_size", 0))
        if not self.config.enabled:
            raise ValueError("Construct TrainingHealth only when enabled")
        self.protocol = _protocol(protocol)
        self.stop_requested = False
        self._sample = None
        self._attempt = None
        if type(step) is not int or step < 0:
            raise ValueError("Health step must be a non-negative integer")
        initial = dict(version=1, config=asdict(self.config), protocol=self.protocol, step=step,
                       history={}, streak={}, last_alert={}, last_validation=None,
                       last_train_loss=None, best_bpb=None, best_step=None, best_scores={},
                       bad_evaluations=0, lr_factor=1., reductions=0, last_stop=None, last_error=None)
        if state is None:
            if step:
                raise ValueError("Missing monitor_state for a resumed training run")
            self._state = initial
        else:
            saved = validate_monitor_state(state, step, config=initial["config"], protocol=self.protocol)
            if set(saved) != set(initial):
                raise ValueError("Invalid or incompatible monitor_state")
            self._state = deepcopy(saved)
        return _digest(self._state)

    @property
    def lr_factor(self):
        return self._state["lr_factor"]

    def state_dict(self):
        if self._attempt is not None:
            raise RuntimeError("Only committed health boundaries may be checkpointed")
        return dict(deepcopy(self._state), sha256=_digest(self._state))

    def checkpoint_guard(self):
        def check():
            self.state_dict()
            require_finite_state(self.model.state_dict(), self.optimizer.state_dict())
        _collect(check)

    def begin(self, step):
        if step != self._state["step"] + 1 or self.stop_requested:
            raise ValueError("Unexpected training step after health boundary")
        self._attempt = step
        self._sample = HealthSample(self.model, self.config) if step % self.config.monitor_interval == 0 else None

    def forward(self):
        return self._sample.forward() if self._sample is not None else nullcontext()

    def before_step(self):
        if self._sample is not None:
            _collect(self._sample.before_step)

    def _observe(self, step, metrics):
        """Rolling warning decisions use the same reduced counters on every rank."""
        history = self._state["history"]
        cfg = self.config
        bad = [key for key, value in metrics.items() if not _finite(value)]
        if bad:
            raise FloatingPointError(f"Nonfinite health metrics: {bad}")
        deviations = {}
        for key in metrics:
            recent = history.get(key, {}).get("recent", [])
            if len(recent) >= 5:
                median = statistics.median(recent)
                deviations[key] = dict(median=median, std=statistics.pstdev(recent),
                                       mad=statistics.median(abs(x - median) for x in recent))
        trends = observe(history, metrics, window=cfg.window, alpha=cfg.alpha, threshold=cfg.sigma)
        issues = defaultdict(list)
        for trend in trends:
            key, reason = trend.rsplit("/", 1)
            if key in ("loss", "validation_bpb", "validation_gap", "gradient_norm", "rss_bytes",
                       "gpu_allocated_bytes", "repetition", "peak_probability"):
                issues[key].append(reason)
        if "gradient_norm" in deviations:
            baseline = deviations["gradient_norm"]
            if metrics["gradient_norm"] < baseline["median"] - cfg.sigma * max(
                    1.4826 * baseline["mad"], .05 * abs(baseline["median"]), 1e-12):
                issues["gradient_norm"].append("vanishing")
        if "loss" in metrics:
            recent = history["loss"]["recent"]
            if len(recent) == cfg.window and min(recent[1:]) >= recent[0] - cfg.min_delta:
                issues["loss"].append("plateau")
        if metrics.get("stalled_sample"):
            issues["stalled_sample"].append("active_gradients_without_sampled_change")
        alerts = []
        for key, value in metrics.items():
            rule = cfg.limits.get(key, {})
            if not rule.get("min", -math.inf) <= value <= rule.get("max", math.inf):
                issues[key].append("outside_limits")
            elif "min" in rule or "max" in rule:
                # Do not apply a threshold-triggered stop to a milder trend warning.
                issues[key].clear()
            streak = self._state["streak"]
            streak[key] = streak.get(key, 0) + 1 if issues[key] else 0
            if streak[key] >= cfg.consecutive and rule.get("level") in ("ERROR", "CRITICAL"):
                self._state["last_error"] = step
            last = self._state["last_alert"].get(key)
            if streak[key] < cfg.consecutive or (last is not None and step - last < cfg.cooldown):
                continue
            self._state["last_alert"][key] = step
            action = rule.get("action", "warn")
            alert = dict(metric=key, value=value, reasons=issues[key],
                         level=rule.get("level", "WARNING"), action=action)
            if action in ("stop", "wait"):
                self.stop_requested = True
                self._state["last_stop"] = dict(alert, step=step)
            if action == "diagnose":
                alert["history"] = deepcopy(history[key])
            if action == "warn" and (not dist.is_initialized() or dist.get_rank() == 0):
                logging.warning("Health at step %d: %s %s (%g)", step, key, issues[key], value)
            alerts.append(alert)
        return dict(metrics=metrics, alerts=alerts, baseline=deviations, stop_requested=self.stop_requested)

    def commit(self, step, loss, *, step_seconds, valid_targets, region_metrics=None,
               fetch_seconds=None, compute_seconds=None):
        if step != self._attempt or not valid_targets > 0:
            raise ValueError("Health commit needs a matching successful supervised attempt")
        if not _finite(loss):
            raise FloatingPointError("Nonfinite training loss")
        sample = self._sample
        if sample is None:
            self._state.update(step=step, last_train_loss=loss)
            self._attempt = None
            return None

        local = {}

        def summarize():
            import psutil
            local.update(sample.finish())
            invalid = [k for k, v in local.items() if not _finite(v)]
            if invalid:
                raise FloatingPointError(f"Nonfinite health sample: {invalid[:8]}")
            delta = math.hypot(*(v for k, v in local.items() if k.startswith("group.") and k.endswith(".delta")))
            active = (any(group["lr"] > 0 for group in self.optimizer.param_groups)
                      and any(v > 0 for k, v in local.items() if k.endswith(".gradient.norm")))
            values = dict(sample_delta=delta, stalled_sample=int(active and not delta),
                          step_seconds=step_seconds, rss_bytes=psutil.Process(os.getpid()).memory_info().rss)
            device = next(self.model.parameters()).device
            if device.type == "cuda":
                values.update(gpu_allocated_bytes=torch.cuda.memory_allocated(device),
                              gpu_reserved_bytes=torch.cuda.memory_reserved(device),
                              gpu_total_bytes=torch.cuda.get_device_properties(device).total_memory)
            if self.config.checkpoint_dir:
                values["disk_free_bytes"] = shutil.disk_usage(self.config.checkpoint_dir).free
            if fetch_seconds is not None:
                values["fetch_seconds"] = fetch_seconds
            if compute_seconds is not None:
                values["compute_seconds"] = compute_seconds
            for name in self.config.limits.keys() & local.keys():
                values[name] = local[name]
            if "logits.entropy" in local:
                values.update(logits_entropy=local["logits.entropy"], peak_probability=local["logits.peak_probability"])
            stats = getattr(self.optimizer, "last_step_stats", None) or {}
            if stats.get("global_grad_norm") is not None:
                values["gradient_norm"] = stats["global_grad_norm"]
            if any(not _finite(x) for x in values.values()):
                raise FloatingPointError("Nonfinite runtime statistics")
            return values

        ranks = _collect(summarize)
        metrics = dict(loss=loss, valid_targets=valid_targets)
        for key in sorted(set().union(*ranks)):
            reduce = min if key in ("disk_free_bytes", "gpu_total_bytes", "logits_entropy") else max
            observed = [row[key] for row in ranks if key in row]
            if min(observed) < self.config.limits.get(key, {}).get("min", -math.inf):
                reduce = min
            metrics[key] = reduce(observed)
        if region_metrics:
            for key in ("bpb", "weighted_loss"):
                if region_metrics.get(key) is not None:
                    metrics["train_" + key] = region_metrics[key]
        report = self._observe(step, metrics)
        report.update(sample=local, sample_details=sample.details, sample_scope="local_pre_reduce_gradient",
                      advice=training_advice(metrics))
        self._state.update(step=step, last_train_loss=loss)
        self._sample = self._attempt = None
        return report

    def validation(self, step, metrics, *, final=False):
        """Use only development evidence. Never replace the launcher's acceptance gate."""
        state = self._state
        cfg = self.config
        if step != state["step"] or self._attempt is not None:
            raise ValueError("Validation requires a committed health boundary")
        if metrics.get("split", "validation") not in ("dev", "val", "validation"):
            raise ValueError("Only dev/validation may inform training health")
        if metrics.get("fixture") or metrics.get("is_fixture"):
            raise ValueError("Fixture metrics cannot control training")
        if "protocol" in metrics and (not self.protocol or metrics["protocol"] != self.protocol):
            raise ValueError("Health evaluation protocol differs")
        if state["last_validation"] == step:
            return dict(accepted=False, reason="already_counted")
        if (metrics.get("coverage_verified", True) is not True
                or "qualification" in metrics and (metrics["qualification"] or {}).get("accepted") is not True):
            return dict(accepted=False, reason="ineligible_validation")
        bpb = metrics["bpb"]
        if not _finite(bpb) or bpb < 0:
            raise FloatingPointError("Invalid validation BPB")
        values = dict(validation_bpb=bpb)
        if metrics.get("target_ce") is not None:
            values["validation_target_ce"] = metrics["target_ce"]
            if (self.protocol and self.protocol["loss"] == "target_ce"
                    and self.protocol["denominator"] == "valid_targets" and state["last_train_loss"] is not None):
                values["validation_gap"] = metrics["target_ce"] - state["last_train_loss"]
        scores = {}
        for key in ("assistant_end_accuracy", "eos_rate", "repetition", "generalization", "unseen_accuracy"):
            if metrics.get(key) is not None:
                scores[key] = metrics[key]
        for group in ("task_accuracy", "domain_accuracy"):
            group_scores = metrics.get(group)
            if group_scores is None:
                continue
            if not isinstance(group_scores, dict):
                raise ValueError(f"Expected a mapping for {group}")
            for name, value in group_scores.items():
                if value is not None:
                    scores[f"{group}.{name}"] = value
        if any(not _finite(v) or not 0 <= v <= 1 for v in scores.values()):
            raise ValueError("Expected finite scores in [0,1]")
        values.update(scores)
        report = self._observe(step, values)
        healthy = (state["last_error"] is None or
                   state["last_validation"] is not None and state["last_error"] <= state["last_validation"])
        state["last_validation"] = step
        reference = state["best_scores"]
        changes = {k: v - reference[k] for k, v in scores.items() if k in reference}
        retention = {k: scores[k] / reference[k] for k in changes
                     if reference[k] > 0 and k in cfg.protected_skills}
        regressions = {k: diff for k, diff in changes.items()
                       if (k in cfg.protected_skills or k.startswith(("domain_accuracy.", "task_accuracy.")))
                       and diff < -cfg.max_domain_drop}
        missing = sorted((set(cfg.minimum_scores) | set(cfg.protected_skills)) - scores.keys())
        below = sorted(k for k, floor in cfg.minimum_scores.items() if k in scores and scores[k] < floor)
        better = state["best_bpb"] is None or bpb < state["best_bpb"] - cfg.min_delta
        if better:
            state.update(best_bpb=bpb, best_step=step, bad_evaluations=0)
        elif not final:
            state["bad_evaluations"] += 1
        for name, value in scores.items():
            best = min if name == "repetition" else max
            reference[name] = best(value, reference.get(name, value))
        if regressions and cfg.stop_on_regression and not final:
            self.stop_requested = True
            state["last_stop"] = dict(step=step, regressions=regressions)
        proposal = None
        if not final and cfg.plateau_patience and state["bad_evaluations"] >= cfg.plateau_patience:
            proposed = max(cfg.min_lr_factor, self.lr_factor * cfg.plateau_decay)
            apply = cfg.auto_lr and not self.stop_requested and proposed < self.lr_factor
            proposal = dict(before=self.lr_factor, proposed=proposed, applied=apply, reason="bpb_plateau")
            if apply:
                state.update(lr_factor=proposed, reductions=state["reductions"] + 1)
            state["bad_evaluations"] = 0
        report.update(accepted=True, best_step=state["best_step"], improved=better,
                      score_changes=changes, protected_retention=retention,
                      regressions=regressions, missing=missing, below=below,
                      stop_requested=self.stop_requested, lr_recommendation=proposal,
                      promotion_candidate=step > 0 and better and healthy
                      and not (missing or below or regressions or self.stop_requested),
                      curriculum_advice="replay_protected_skills" if regressions else
                      ("review_coverage" if missing or below else "maintain"))
        return report


def training_advice(metrics):
    """Heuristics labelled as suggestions. No launch parameter is changed."""
    advice = []
    if "fetch_seconds" in metrics and metrics["fetch_seconds"] > .25 * metrics["step_seconds"]:
        advice.append("profile_data_loading")
    if "gpu_total_bytes" in metrics and metrics["gpu_reserved_bytes"] > .9 * metrics["gpu_total_bytes"]:
        advice.append("try_smaller_microbatch_preserving_global_tokens")
    if "compute_seconds" in metrics and metrics["compute_seconds"] > .8 * metrics["step_seconds"]:
        advice.append("profile_compute_kernels")
    if metrics.get("stalled_sample"):
        advice.append("check_fp32_master_weights_and_reduced_gradients")
    return advice
