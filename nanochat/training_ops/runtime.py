"""Lifecycle of explicitly enabled controls. No work is scheduled by importing this module."""
from contextlib import contextmanager
import os
from pathlib import Path
import time

from nanochat.training_routes.admission import parse_training_row


def read_config(path):
    return validate_config(parse_training_row(Path(path).read_bytes()))


def validate_config(config):
    """Validate standalone files and the same sections nested in a formal profile."""
    if not isinstance(config, dict):
        raise ValueError("Training operations must be an object")
    sections = {"training_budget", "resource_limit", "checkpoint", "monitor", "experiment", "data_sources",
                "report", "offline", "evaluation", "tokenizer", "data_quality", "recovery", "sft",
                "regression_guard"}
    if set(config) - sections or any(not isinstance(v, dict) for v in config.values()):
        raise ValueError(f"Expected training operations sections {sorted(sections)}")
    if not config:
        raise ValueError("Empty training operations configuration")
    supported = {"offline": {"enabled"}, "sft": {"recipe"}, "tokenizer": {"directory", "sha256"},
                 "recovery": {"max_retries", "no_progress_seconds", "incidents"},
                 "experiment": {"fixture", "id", "parent_run_id", "index"},
                 "report": {"enabled"}, "evaluation": {"max_domain_drop"}}
    for section, keys in supported.items():
        if unknown := set(config.get(section, {})) - keys:
            raise ValueError(f"Unsupported {section} fields: {sorted(unknown)}")
    if config.get("checkpoint", {}).get("kind") == "diagnostic":
        raise ValueError("A diagnostic checkpoint cannot be used for a training cycle")
    for section, key in (("experiment", "fixture"), ("report", "enabled"), ("monitor", "enabled")):
        if section in config and type(config[section].get(key, False)) is not bool:
            raise ValueError(f"{section}.{key} must be boolean")
    if config.get("monitor") and "enabled" not in config["monitor"]:
        raise ValueError("Explicit monitor.enabled is required")
    for key, floor in (("max_retries", 0), ("no_progress_seconds", 1)):
        value = config.get("recovery", {}).get(key, floor)
        if type(value) is not int or value < floor:
            raise ValueError(f"Invalid recovery.{key}")
    if "incidents" in config.get("recovery", {}):
        from nanochat.training_ops.incidents import validate_policy
        validate_policy(config["recovery"]["incidents"])
    if config.get("checkpoint", {}).get("check_finite", True) is not True:
        raise ValueError("Training cannot publish unchecked checkpoints")
    if config.get("checkpoint", {}).get("persistent", True) is not True:
        raise ValueError("Formal training needs persistent checkpoint storage")
    return config


@contextmanager
def cycle_environment(spec, root):
    """Only inherit a frozen plan in this cycle's subprocesses."""
    if "training_ops" not in spec:
        yield
        return
    from nanochat.local_recipe import digest
    env = {"NANOCHAT_OPS_PLAN": str(root / "plan.json"),
           "NANOCHAT_OPS_DIGEST": digest(spec),
           "NANOCHAT_TOKENIZER_SHA256": spec["training_ops"]["tokenizer"]["sha256"]}
    if spec.get("formal_window", {}).get("strict_data_isolation"):
        env["NANOCHAT_STRICT_DATA_ISOLATION"] = "1"
    previous = {k: os.environ.get(k) for k in env}
    try:
        os.environ.update(env)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def operations():
    path = os.environ.get("NANOCHAT_OPS_PLAN")
    if path:
        from nanochat.local_recipe import digest
        plan = parse_training_row(Path(path).read_bytes())
        if digest(plan) != os.environ["NANOCHAT_OPS_DIGEST"]:
            raise ValueError("Training plan changed before subprocess startup")
        return plan["training_ops"]
    path = os.environ.get("NANOCHAT_TRAINING_OPS")
    return read_config(path) if path else {}


def install_failure_recorder(root, stage, rank, *, micro_batch=None, sequence_len=None,
                             global_batch_tokens=None, world_size=1):
    """Record uncaught worker failures without saving partially updated tensors."""
    import sys
    import traceback
    from uuid import uuid4
    from nanochat.run_identity import _write_json_atomic
    previous = sys.excepthook
    incidents = operations().get("recovery", {}).get("incidents", {})

    def failure(kind, exc, trace):
        try:
            directory = Path(root) / "failures"
            directory.mkdir(parents=True, exist_ok=True)
            report = dict(stage=stage, rank=rank, time=time.time(), error=kind.__name__,
                          summary=str(exc)[:4096], frames=traceback.format_tb(trace, limit=12),
                          recovery="recheck_last_published_checkpoint", retry_started=False)
            if incidents.get("enabled"):
                from nanochat.training_ops.incidents import failure_context
                report["incident"] = failure_context(exc, incidents)
            oom = "out of memory" in str(exc).lower() or report.get("incident", {}).get("category") == "oom"
            if oom and micro_batch and sequence_len and global_batch_tokens:
                from nanochat.training_ops.resources import oom_advice
                try:
                    report["oom"] = oom_advice(micro_batch, sequence_len, global_batch_tokens, world_size)
                except (ValueError, ArithmeticError) as advice_error:
                    report["oom_advice_error"] = str(advice_error)[:1024]
            _write_json_atomic(directory / (uuid4().hex + ".json"), report)
        except Exception as error:
            print(f"Could not write worker failure record: {error}", file=sys.stderr)
        finally:
            previous(kind, exc, trace)
    sys.excepthook = failure


def activation_sampling(config):
    monitor = config.get("monitor", {})
    return monitor.get("enabled") is True and monitor.get("activation_monitor") is True


class Controls:
    """Only rank zero writes a budget. All ranks see the same admission decisions."""
    def __init__(self, config, stage, root, rank, world, device, start, saved, *,
                 model=None, optimizer=None, step=0, protocol=None, checkpoint_dir=None):
        from nanochat.local_recipe import digest
        self.config = config
        self.rank, self.world, self.stage = rank, world, stage
        self.identity = digest(config) if config else None
        if saved is not None and saved.get("training_ops_sha256") != self.identity:
            raise ValueError("Training controls changed on resume")
        self.health = self.budget = self.reason = self.window = None
        self.timed = bool(config.get("training_budget"))
        if not config:
            return
        self.timeout = config.get("recovery", {}).get("no_progress_seconds")
        if self.timeout is not None:
            if type(self.timeout) is not int or self.timeout <= 0:
                raise ValueError("no_progress_seconds must be a positive integer")
            self.progress()
        monitor = config.get("monitor", {})
        if model is not None and monitor.get("enabled") is True:
            from nanochat.training_ops.health import TrainingHealth
            self.health = TrainingHealth(model, optimizer, monitor, step=step, protocol=protocol,
                                         state=saved["monitor_state"] if saved is not None else None)
        if self.timed:
            from nanochat.training_ops.resources import TrainingBudget

            def open_budget():
                if os.environ.get("NANOCHAT_WINDOW_ASSIGNMENT"):
                    from nanochat.training_ops.window_budget import current_assignment
                    self.window = current_assignment(device)
                    self.window_root = root
                self.budget = TrainingBudget(config["training_budget"], Path(root) / "training_budget.json",
                                             checkpoint_dir=checkpoint_dir, checkpoint=config.get("checkpoint"),
                                             gpu_count=world if device.type == "cuda" else 0,
                                             stage=stage, saved=saved["budget_state"] if saved is not None else None,
                                             initial_seconds=time.monotonic()-start)
            self._primary(open_budget)

    def progress(self):
        # Fail closed if a data worker or a device call never returns. An abrupt
        # exit leaves the reservation charged and the last published save intact.
        if self.config and self.timeout:
            import faulthandler
            faulthandler.dump_traceback_later(self.timeout, exit=True)

    def _primary(self, callback):
        packet = [None, None]
        if not self.rank:
            try:
                packet[0] = callback()
            except Exception as exc:
                packet[1] = f"{type(exc).__name__}: {exc}"
        if self.world > 1:
            import torch.distributed as dist
            dist.broadcast_object_list(packet, src=0)
        if packet[1]:
            raise RuntimeError(f"{self.stage} budget failure: {packet[1]}")
        return packet[0]

    @property
    def stopped(self):
        return self.reason is not None or (self.health is not None and self.health.stop_requested)

    def reserve(self, tokens, samples, per_token, *, epoch=None, supervised_tokens=None):
        if self.stopped:
            return False
        if self.timed:
            def attempt():
                if self.window:
                    reason = self.window.stop_reason(self.budget, self.window_root)
                    if reason:
                        self.window.report(self.budget, reason)
                        return reason
                admitted_epoch = epoch if "max_epoch" in self.config["training_budget"] else None
                if self.stage == "base" and admitted_epoch is not None:
                    # Buffered documents can be committed out of read order.
                    admitted_epoch = max(admitted_epoch, self.budget.state["epoch"])
                if not self.budget.reserve(input_tokens=tokens,
                                           supervised_tokens=tokens if supervised_tokens is None else supervised_tokens,
                                           samples=samples,
                                           flops=int(tokens*per_token),
                                           epoch=admitted_epoch):
                    return self.budget.reason or "budget exhausted"
            self.reason = self._primary(attempt)
            if self.reason and not self.rank:
                print(f"{self.stage} budget stop: {self.reason}", flush=True)
        return self.reason is None

    def complete(self, seconds, tokens, targets, samples, per_token):
        self.progress()
        if self.timed:
            def settle():
                self.budget.complete(seconds=seconds, input_tokens=tokens, supervised_tokens=targets,
                                     samples=samples, flops=int(tokens * per_token))
                if self.window:
                    self.window.complete(seconds, tokens, targets)
                    if self.window.updates == 1 or self.window.updates % self.budget.config["window_size"] == 0:
                        self.window.report(self.budget, None)
            self._primary(settle)

    def cancel(self, seconds):
        self._primary(lambda: self.budget.complete(seconds=seconds, updated=False, input_tokens=0,
                                                   supervised_tokens=0, samples=0, flops=0))

    def timing(self, phase, start):
        if self.timed:
            def record():
                self.budget.add_timing(phase, time.monotonic() - start)
                if self.window and phase == "checkpoint":
                    self.window.after_save(self.window_root)
            self._primary(record)

    def metadata(self, *, mark_save=True):
        if not self.config:
            return {}
        result = dict(training_ops_sha256=self.identity, stage_id=self.stage,
                      fixture=self.config.get("experiment", {}).get("fixture", False),
                      run_id=os.environ.get("NANOCHAT_RUN_ID"),
                      git_commit=os.environ.get("NANOCHAT_OPS_COMMIT"),
                      training_config_hash=os.environ.get("NANOCHAT_OPS_DIGEST", self.identity),
                      checkpoint_policy={"persistent": True, "check_finite": True,
                                         **self.config.get("checkpoint", {})})
        if self.timed:
            result["budget_state"] = self._primary(lambda: self.budget.snapshot())
            if self.window and mark_save:
                self.window.pending_save = True
        if self.health is not None:
            result["monitor_state"] = self.health.state_dict()
        return result

    def close(self):
        if self.config and self.timeout:
            import faulthandler
            faulthandler.cancel_dump_traceback_later()
        if self.timed:
            def finish():
                try:
                    if self.window:
                        self.window.report(self.budget, self.reason)
                finally:
                    self.budget.close()
            self._primary(finish)
