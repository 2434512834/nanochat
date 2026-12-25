"""Opt-in evidence for real, single-device Agent optimizer steps."""
from collections import Counter
import json
import math
import os
import statistics
import time
from threading import Lock

import torch

from .admission import parse_training_row
from .agent_examples import digest
from .agent_curriculum import read_curriculum


def add_arguments(parser, mode):
    if mode == "cpt":
        return
    from argparse import SUPPRESS
    from pathlib import Path
    parser.add_argument("--agent-audit", action="store_true", default=SUPPRESS)
    parser.add_argument("--agent-delta-samples", type=int, default=SUPPRESS,
                        help="Coordinates per parameter, 0 for full CPU snapshots")
    parser.add_argument("--agent-curriculum", type=Path, default=SUPPRESS)
    parser.add_argument("--agent-input-hashes", default=SUPPRESS, help="JSON object keyed by stage input name")
    if mode == "distill":
        parser.add_argument("--agent-token-mixture", action="store_true", default=SUPPRESS)
    if mode == "rlvr":
        parser.add_argument("--temperature", type=float, default=SUPPRESS)
        parser.add_argument("--agent-reward-config", default=SUPPRESS)
        for flag in ("max-tool-calls", "max-retries", "max-steps"):
            parser.add_argument("--"+flag, type=int, default=SUPPRESS)


def configure(args, mode, parser):
    if hasattr(args, "agent_delta_samples") and (args.agent_delta_samples < 0 or not getattr(args, "agent_audit", False)):
        parser.error("--agent-delta-samples needs a nonnegative size and --agent-audit")
    if hasattr(args, "agent_input_hashes"):
        args.agent_input_hashes = parse_training_row(args.agent_input_hashes)
        if not args.agent_input_hashes:
            parser.error("Expected nonempty agent input hashes")
    if mode == "rlvr":
        temp = getattr(args, "temperature", 1.)
        if not math.isfinite(temp) or temp <= 0:
            parser.error("Rollout temperature must be positive and finite")
        if hasattr(args, "agent_reward_config"):
            config = parse_training_row(args.agent_reward_config)
            weight = config.get("progress_weight", 0)
            if config.keys() - {"progress_weight"} or type(weight) not in (int, float) or not 0 <= weight <= .5:
                parser.error("Agent reward accepts progress_weight in [0,0.5]")
            args.agent_reward_config = config
        for name, minimum in (("max_tool_calls", 0), ("max_steps", 1), ("max_retries", 0)):
            if not minimum <= getattr(args, name, minimum) <= 256:
                parser.error(f"Invalid {name}")
    if hasattr(args, "agent_curriculum") or hasattr(args, "agent_token_mixture"):
        if (not getattr(args, "agent_audit", False) or args.sampler != "uniform"
                or getattr(args, "joint_policy", False) or getattr(args, "difficulty_start", 1) != 1
                or getattr(args, "adaptive_tasks", False)):
            parser.error("Agent scheduling needs --agent-audit and uniform sampling without other adaptive control")
    if hasattr(args, "agent_token_mixture") and not args.sampling_schedule:
        parser.error("--agent-token-mixture needs --sampling-schedule")
    if hasattr(args, "agent_curriculum"):
        args.agent_curriculum = read_curriculum(args.agent_curriculum, args.steps, mode)
    if getattr(args, "agent_audit", False):
        if (args.parallel != "single" or args.ffn_sharding or args.continual_config
                or getattr(args, "on_policy_fraction", 0) or (mode == "dpo" and args.online_reward)
                or getattr(args, "policy_epochs", 1) != 1):
            parser.error("Agent update evidence requires one unsharded device, one policy epoch and no auxiliary updates")


def rollout_limits(row, args):
    env = row.get("environment", {})
    keys = ("max_tool_calls", "max_retries", "max_steps")
    if env.get("protocol_version") != 2:
        if any(hasattr(args, k) for k in (*keys, "agent_reward_config")):
            raise ValueError("Agent tool limits and rewards require a v2 task")
        return row
    # The launcher may only tighten the task's own limits. The reference
    # must still pass under this policy; never silently train impossible tasks.
    env = dict(env)
    defaults = dict(max_steps=64, max_tool_calls=env.get("max_steps", 64)*4, max_retries=1)
    for key in keys:
        if hasattr(args, key):
            env[key] = min(env.get(key, defaults[key]), getattr(args, key))
    return dict(row, environment=env)


def _mean_std(values):
    return (statistics.fmean(values), statistics.pstdev(values)) if values else (0., 0.)


class AgentAudit:
    def __init__(self, args, mode, device):
        self.path = args.output_dir / "agent_updates.jsonl"
        self.mode, self.device = mode, device
        self.delta_samples = getattr(args, "agent_delta_samples", 0)
        self.state = dict(updates=0, split_tokens={}, family_totals={}, history_sha256="")
        self.lock = Lock()

    def open_log(self, completed):
        """Preserve an interrupted log. Never append a second attempt to its suffix."""
        if self.path.is_symlink():
            raise ValueError("Refusing a symlink as Agent update log")
        if self.path.exists():
            count, last = 0, None
            with self.path.open("rb") as stream:
                for raw in stream:
                    if count >= completed:
                        break
                    row = parse_training_row(raw)
                    if row.get("update") != count + 1 or row.get("optimizer_steps") != 1:
                        raise ValueError("Agent log disagrees with the committed update history")
                    count += 1
                    last = row.get("history_sha256")
                else:
                    if count == completed and (not count or last == self.state["history_sha256"]):
                        return
            if completed and (count != completed or last != self.state["history_sha256"]):
                raise ValueError("Agent update log has a different committed history")
            from uuid import uuid4
            archive = self.path.with_name(f"agent_attempt_{uuid4().hex}.jsonl")
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(dir=self.path.parent) as tmp:
                from pathlib import Path
                restored = Path(tmp)/"committed"
                with self.path.open("rb") as src, restored.open("xb") as dest:
                    for _ in range(completed):
                        dest.write(next(src))
                os.link(self.path, archive)
                os.replace(restored, self.path)
            print(json.dumps({"archived_uncommitted_attempt": str(archive)}), flush=True)
        elif completed:
            # Optimizer checkpoints are sufficient for exact resume, even
            # when diagnostic logs were stored separately.
            self.path = self.path.with_name(f"agent_updates_after_{completed:06d}.jsonl")
            if self.path.exists():
                raise FileExistsError(self.path)

    def begin(self, update):
        self.started = time.monotonic()
        self.update = update
        self.rollouts = []
        self.rewards, self.advantages = [], []
        self.groups, self.errors = Counter(), Counter()
        self.costs, self.failures, self.losses = [], [], []
        self.report = dict(mode=self.mode, update=update, optimizer_steps=0,
                           gradient_norm=None, parameter_delta=None, loss=None, supervised_tokens=0)
        self.provisional = self.state["split_tokens"].copy()

    def reserve(self, split, example):
        # Keep draws in the same accumulation window balanced as well.
        count = sum(t != -100 for _, labels in example for t in labels)
        self.provisional[split] = self.provisional.get(split, 0) + count
        return example

    def episode(self, record):
        with self.lock:
            self.rollouts.append(record)

    def group(self, rewards, verified, tokens, slot):
        values = rewards.tolist()
        self.rewards.extend(values)
        self.groups["successful_rollouts"] += verified
        self.groups["all_success_groups"] += int(verified == len(values))
        self.groups["all_failure_groups"] += int(verified == 0)
        active = min(values) != max(values)
        self.groups["nonconstant_reward_groups"] += int(active)
        if slot == len(self.costs):
            self.costs.append(0)
            self.failures.append(True)
        if active:
            self.costs[slot] += tokens
        self.failures[slot] &= verified == 0

    def policy(self, policy_loss=None, kl=None, tokens=0):
        rmean, rstd = _mean_std(self.rewards)
        amean, astd = _mean_std(self.advantages)
        records = sorted(self.rollouts, key=lambda r: (str(r["identity"]), r["seed"]))
        timing = Counter()
        diagnostics = Counter()
        for r in records:
            timing.update(r["seconds"])
            diagnostics.update({k: v for k, v in r["diagnostics"].items() if isinstance(v, (int, float))})
            self.errors.update(r["errors"])
        n = len(self.rewards)
        effective = len(self.advantages)
        self.report.update(self.groups, total_rollouts=n, failed_rollouts=n-self.groups["successful_rollouts"],
                           effective_trajectories=effective, reward_mean=rmean, reward_std=rstd,
                           advantage_mean=amean, advantage_std=astd, policy_loss=policy_loss,
                           kl_loss=kl, supervised_tokens=tokens, reward_sequence=self.rewards,
                           rollouts=records, diagnostics=dict(diagnostics), errors=dict(self.errors),
                           average_trajectory_length=sum(r["length"] for r in records)/max(len(records), 1),
                           effective_fraction=effective/max(n, 1), seconds=dict(timing))
        if not effective:
            self.report.update(reason="constant_rewards",
                               investigate=["JSON 与工具参数", "动作预算与上下文", "环境回放与奖励",
                                            "课程难度与 Agent SFT 冷启动"])
            self.write()

    def supervised(self, loss, weight, example):
        self.losses.append(loss.detach().double() * weight)
        self.costs.append(sum(t != -100 for _, labels in example for t in labels))

    @torch.no_grad()
    def before_step(self, model, norm, lr, examples, splits):
        self.report.update(gradient_norm=float(norm), lr=lr)
        if not math.isfinite(float(norm)) or norm <= 0:
            self.report.update(reason="zero_or_invalid_gradient")
            self.write()
            raise ValueError("No finite nonzero gradient, refusing decay-only update")
        if self.losses:
            losses = torch.stack(self.losses).tolist()
            self.report.update(loss=math.fsum(losses), supervised_tokens=sum(self.costs))
            self.failures = [v > statistics.fmean(losses) for v in losses]
        families = {}
        sequence = []
        self.pending = self.state["split_tokens"].copy()
        for ex, split, cost in zip(examples, splits, self.costs, strict=True):
            info = getattr(ex, "info", {})
            family = info.get("family", split)
            counts = families.setdefault(family, Counter())
            if self.mode != "rlvr":
                counts.update({k: v for k, v in info.get("stats", {}).items() if k != "supervised_tokens"})
            counts["samples"] += 1
            counts["supervised_tokens"] += cost
            seq = info.get("identity") or digest(ex)
            sequence.append(dict(split=split, family=family, sample_id=info.get("sample_id"), identity=seq))
            self.pending[split] = self.pending.get(split, 0) + cost
        self.report.update(samples=sequence, families=families)
        self.snapshot = []
        for p in model.parameters():
            if not p.requires_grad or p.grad is None or not p.numel():
                continue
            if self.delta_samples:
                if not p.is_contiguous():
                    raise ValueError("Parameter probes require contiguous model parameters")
                probe = p.detach().view(-1)[::math.ceil(p.numel()/self.delta_samples)]
                self.snapshot.append((probe, probe.clone()))
            else:
                self.snapshot.append((p, p.detach().to(device="cpu", copy=True)))
        self.report.update(parameter_delta_scope="sample" if self.delta_samples else "full",
                           parameter_coordinates=sum(p.numel() for p, _ in self.snapshot))

    @torch.no_grad()
    def commit(self):
        if self.delta_samples:
            deltas = [(p.double() - old.double()).square().sum() for p, old in self.snapshot]
            total = torch.stack(deltas).sum().item()
        else:
            total = 0.
            for p, previous in self.snapshot:
                flat = p.detach().reshape(-1)
                for offset in range(0, flat.numel(), 1 << 20):
                    chunk = slice(offset, offset+(1 << 20))
                    diff = flat[chunk].cpu().double() - previous.reshape(-1)[chunk].double()
                    total += diff.square().sum().item()
        del self.snapshot
        change = math.sqrt(total)
        if not math.isfinite(change) or change <= 0:
            self.report.update(reason="zero_or_invalid_parameter_delta")
            self.write()
            raise ValueError("Agent update has no finite parameter change; checkpoint refused")
        self.report.update(parameter_delta=change, optimizer_steps=1)
        self.state.update(updates=self.update, split_tokens=self.pending)
        del self.pending
        for family, stats in self.report["families"].items():
            counter = Counter(self.state["family_totals"].get(family, {}))
            counter.update(stats)
            self.state["family_totals"][family] = dict(counter)
        self.state["history_sha256"] = digest([self.state["history_sha256"], self.report["samples"],
                                               self.report.get("reward_sequence"), self.report["loss"]])
        self.report["history_sha256"] = self.state["history_sha256"]
        self.write()

    def write(self):
        import psutil
        elapsed = max(time.monotonic()-self.started, 1e-9)
        self.report.update(elapsed=elapsed, cpu_rss_bytes=psutil.Process(os.getpid()).memory_info().rss,
                           peak_cuda_bytes=torch.cuda.max_memory_allocated(self.device)
                           if self.device.type == "cuda" else None,
                           updates_per_second=self.report["optimizer_steps"]/elapsed,
                           supervised_tokens_per_second=self.report["supervised_tokens"]/elapsed,
                           rollouts_per_second=len(self.rewards)/elapsed)
        line = json.dumps(self.report, ensure_ascii=False, allow_nan=False)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line+"\n")
        print(json.dumps({k: v for k, v in self.report.items() if k not in {"rollouts", "samples", "reward_sequence"}},
                         ensure_ascii=False, allow_nan=False), flush=True)
