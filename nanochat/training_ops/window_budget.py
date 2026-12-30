"""管理单设备正式训练窗口的时间、资源上限和进度预测。

父进程统计包含子进程启动等开销的总耗时；训练步数和 token 的预留仍由
TrainingBudget 管理。这里的预测只用于决定何时停止，不修改训练预算。
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import time

from nanochat.training_ops.resource_budget import _number, _utc, budget_config
from nanochat.run_identity import _write_json_atomic
from nanochat.training_routes.admission import parse_training_row

POOLS = ("data", "base", "sft", "dpo", "rlvr", "agent", "evaluation", "checkpoint")
MEASURES = ("tokens_per_second", "effective_tokens_per_second", "steps_per_second",
            "rollouts_per_second", "evaluation_latency")
LIMITS = ("max_input_tokens", "max_supervised_tokens", "max_steps", "checkpoint_bytes",
          "reserve_disk_bytes", "reserve_vram_bytes")
UNKNOWN = "UNKNOWN"


def policy(config):
    """检查窗口配置中的必需字段、允许字段和资源数值。"""
    time_fields = {name + "_time_budget" for name in (*POOLS, "total")}
    required_fields = time_fields | {"shutdown_reserve", "update_margin"}
    allowed_fields = required_fields | set(LIMITS) | {"measurements"}
    if not isinstance(config, dict) or required_fields - config.keys() or config.keys() - allowed_fields:
        raise ValueError("Missing or unsupported training window limits")
    nonnegative_fields = {name + "_time_budget" for name in POOLS[:-2]}
    for key in required_fields:
        _number(key, config[key], positive=key not in nonnegative_fields)
    allocated = math.fsum([config[p + "_time_budget"] for p in POOLS] + [config["shutdown_reserve"]])
    if allocated > config["total_time_budget"]:
        raise ValueError("Time allocations exceed total_time_budget")
    for key in LIMITS:
        if config.get(key) is not None:
            _number(key, config[key], integer=True, positive=not key.startswith("reserve"))
    measurements = config.get("measurements", {})
    if not isinstance(measurements, dict) or measurements.keys() - set(POOLS):
        raise ValueError("Measurements must be keyed by time pool")
    for values in measurements.values():
        if not isinstance(values, dict) or values.keys() - set(MEASURES):
            raise ValueError("Unknown performance measure")
        for key, value in values.items():
            _number(key, value, positive=True)
    return config


def ledger_limits(config, started):
    """Translate to the original global ledger without resetting it on a retry."""
    values = {key: config[key] for key in LIMITS if key.startswith("max_") and config.get(key) is not None}
    return budget_config(dict(
        values, deadline_utc=_utc(started + config["total_time_budget"] - config["shutdown_reserve"]),
        save_reserve_seconds=config["checkpoint_time_budget"],
        validation_reserve_seconds=config["evaluation_time_budget"],
        # An operator safety margin, never a throughput observation.
        expected_step_seconds=config["update_margin"],
    ))


def deadline(config, started, group, spent, now):
    """Leave the evaluation, checkpoint and shutdown allocations independent."""
    if group not in POOLS:
        raise ValueError("Unknown budget group")
    if now < started:
        raise ValueError("Clock moved backwards during a training window")
    limit = started + config["total_time_budget"] - config["shutdown_reserve"]
    if group != "checkpoint":
        limit -= config["checkpoint_time_budget"]
    if group not in ("checkpoint", "evaluation"):
        measured = config.get("measurements", {}).get("evaluation", {}).get("evaluation_latency", 0)
        limit -= max(config["evaluation_time_budget"], measured)
    return min(limit, now + max(0, config[group + "_time_budget"] - spent.get(group, 0)))


def projection(seconds, measurements, *, used=None, config=None):
    """分别预测各项剩余工作量；rollout 数量不等于优化器步数。"""
    seconds = max(0, seconds)
    report = {"seconds": seconds}
    for key in MEASURES:
        value = measurements.get(key)
        if value is not None:
            _number(key, value, positive=True)
        report[key] = value if value is not None else UNKNOWN
        label = "evaluations" if key == "evaluation_latency" else key.removesuffix("_per_second")
        if value is None:
            possible = None
        elif label == "evaluations":
            # evaluation_latency 是每次评估耗时，其余指标是每秒处理量。
            possible = seconds / value
        else:
            possible = seconds * value
        limit = {"steps": "steps", "tokens": "input_tokens", "effective_tokens": "supervised_tokens"}.get(label)
        if possible is not None and limit and config and config.get("max_" + limit) is not None:
            possible = min(possible, max(0, config["max_" + limit] - (used or {}).get(limit, 0)))
        report["remaining_" + label] = UNKNOWN if possible is None else math.floor(possible)
    return report


class WorkerWindow:
    """Primary-rank side of a stage assignment. Called only at settled boundaries."""

    def __init__(self, path, device):
        self.path = Path(path)
        assignment = parse_training_row(self.path.read_bytes())
        from nanochat.local_recipe import digest
        if digest(assignment) != os.environ["NANOCHAT_WINDOW_SHA256"]:
            raise ValueError("Formal window assignment changed")
        self.deadline = assignment["deadline"]
        self.directory = self.path.parent
        self.config = assignment["budget"]
        self.measurements = dict(self.config.get("measurements", {}).get(assignment["group"], {}))
        self.device = device
        self.elapsed = self.inputs = self.targets = self.updates = 0
        self.last = 0
        self.checkpoint_used = assignment["checkpoint_used"]
        self.pending_save = False
        self.free_vram = None

    def complete(self, seconds, tokens, targets):
        self.elapsed += seconds
        self.updates += 1
        self.inputs += tokens
        self.targets += targets
        self.last = seconds
        if self.elapsed > 0:
            self.measurements.update(tokens_per_second=self.inputs / self.elapsed,
                                     steps_per_second=self.updates / self.elapsed)
            if self.targets > 0:
                self.measurements["effective_tokens_per_second"] = self.targets / self.elapsed

    def stop_reason(self, budget, root):
        now = time.time()
        if self.pending_save:
            self.after_save(root)
        minimum = self.config.get("reserve_vram_bytes")
        if minimum and self.device.type == "cuda" and self.updates % budget.config["window_size"] == 0:
            import torch
            self.free_vram, _ = torch.cuda.mem_get_info(self.device)
            if self.free_vram < minimum:
                return "formal_window_vram"
        rate = self.measurements.get("steps_per_second")
        margin = max(self.config["update_margin"], self.last, 1 / rate if rate else 0,
                     budget._forecast()["expected_step_seconds"])
        if now + margin >= self.deadline:
            return "formal_window_time"
        cap = self.config.get("checkpoint_bytes")
        if cap is not None and self.checkpoint_used + budget.checkpoint_bytes > cap:
            return "formal_window_checkpoint_bytes"
        return None

    def after_save(self, root):
        if self.config.get("checkpoint_bytes") is not None:
            self.checkpoint_used = checkpoint_usage(root)
        self.pending_save = False

    def report(self, budget, reason):
        now = time.time()
        values = projection(self.deadline - now, self.measurements,
                            used=budget.state["used"], config=self.config)
        _write_json_atomic(self.directory / "progress.json",
                           dict(values, reason=reason, updated_at=now, updates=self.updates,
                                stage=budget.state["stage"], checkpoint_bytes=self.checkpoint_used,
                                free_vram_bytes=self.free_vram if self.free_vram is not None else UNKNOWN,
                                used=budget.state["used"]))


def checkpoint_usage(root):
    """统计所有 checkpoint 家族目录中的文件大小。"""
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES

    total_bytes = 0
    for name in set(CHECKPOINT_FAMILIES.values()):
        for path in (Path(root) / name).rglob("*"):
            if path.is_file():
                total_bytes += path.stat().st_size
    return total_bytes


def current_assignment(device):
    path = os.environ.get("NANOCHAT_WINDOW_ASSIGNMENT")
    return WorkerWindow(path, device) if path and os.environ.get("NANOCHAT_OPS_PLAN") else None
