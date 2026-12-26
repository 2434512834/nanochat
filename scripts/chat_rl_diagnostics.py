"""Read-only diagnostics for GSM8K policy updates."""
from collections import Counter
import math

import torch
import torch.distributed as dist

from scripts.chat_rl_rollout import policy_logp
from scripts.chat_rl_state import policy_probe_mode
from eval.gsm8k import extract_answer


def validate_rank_settings(args):
    """Detect divergent collective schedules before any rollout."""
    keys = ("audit_logp", "audit_logp_update", "policy_probe_every", "policy_probe_examples", "examples_per_step",
            "device_batch_size", "num_samples", "num_epochs", "max_new_tokens", "tools",
            "advantage", "rl_active_only", "sampling_base_seed", "eval_every", "eval_samples", "eval_examples",
            "eval_max_new_tokens", "eval_temperature", "eval_top_k", "eval_tools", "eval_seed",
            "eval_context_len", "rollout_context_len", "save_every", "max_no_signal_windows", "resume_from_step",
            "embedding_lr", "unembedding_lr", "matrix_lr", "init_lr_frac", "weight_decay", "adamw_weight_decay")
    local = {key: getattr(args, key) for key in keys}
    settings = [None] * dist.get_world_size()
    dist.all_gather_object(settings, local)
    different = [key for key in keys if any(s[key] != local[key] for s in settings)]
    if different:
        raise ValueError(f"RL rank settings disagree: {', '.join(different)}")


def answer_status(text, reward):
    markers = text.count("####")
    if not markers:
        return "missing"
    if markers > 1:
        return "multiple"
    if extract_answer(text) is None:
        return "malformed"
    return "correct" if reward == 1 else "wrong"


def classify_failure(error):
    seen = set()
    while isinstance(error, RuntimeError) and error.__cause__ is not None and id(error) not in seen:
        seen.add(id(error))
        error = error.__cause__
    if isinstance(error, ValueError) and "reference" in str(error).lower():
        return "invalid_reference"
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return "oom"
    if isinstance(error, FloatingPointError):
        return "nonfinite"
    if isinstance(error, (ValueError, TypeError, AssertionError)):
        return "invalid_data"
    if isinstance(error, OSError):
        return "io"
    return "runtime"


def score_group(task, conversation, tokenizer, sequences, prefix_length, metadata, *, keep_text=False):
    """Use the production scorer unchanged. Never turn a scorer fault into a zero."""
    if len(sequences) != len(metadata) or not sequences:
        raise ValueError("incomplete rollout group")
    values = []
    for sequence, item in zip(sequences, metadata):
        text = tokenizer.decode(sequence[prefix_length:])
        reward = task.reward(conversation, text)
        if not math.isfinite(reward):
            raise FloatingPointError("non-finite reward")
        if reward not in (0., 1.):
            raise ValueError("GSM8K requires a binary reward")
        item["answer_status"] = answer_status(text, reward)
        item["raw_reward"] = reward
        item["answer_markers"] = text.count("####")
        if keep_text:
            item["response_text"] = text
        values.append(reward)
    return values


class WindowStats:
    """Fixed counter schema so even ranks without signal use identical collectives."""
    fields = ("rows", "correct", "generated", "length", "length_correct",
              "zero_action_rows", "near_limit", "near_limit_correct", "multiple_markers",
              "missing", "multiple", "malformed", "wrong", "correct_length", "wrong_length",
              "tool_calls", "tool_failures", "terminal_actions", "length_incomplete",
              "correct_with_multiple_markers", "tool_error", "tool_incomplete", "tool_budget_exceeded")

    def __init__(self):
        self.counts = Counter()
        self.lengths = []

    def add(self, metadata, budget):
        for row in metadata:
            count = row["generated_count"]
            self.lengths.append(count)
            correct = int(row["raw_reward"])
            c = self.counts
            c["rows"] += 1
            c["correct"] += correct
            c["generated"] += count
            c["correct_length" if correct else "wrong_length"] += count
            c["zero_action_rows"] += not any(row["generated_sample_masks"])
            if row["finish_reason"] == "length":
                c["length"] += 1
                c["length_correct"] += correct
                c["length_incomplete"] += row["answer_status"] in ("missing", "multiple", "malformed")
            else:
                c["terminal_actions"] += row["generated_sample_masks"][-1]
            if 10 * count >= 9 * budget:
                c["near_limit"] += 1
                c["near_limit_correct"] += correct
            if row["answer_status"] != "correct":
                c[row["answer_status"]] += 1
            c["multiple_markers"] += row["answer_markers"] > 1
            c["correct_with_multiple_markers"] += correct and row["answer_markers"] > 1
            for event in row.get("tool_events", ()):
                c["tool_calls"] += 1
                c["tool_failures"] += event["status"] != "success"
                c["tool_" + event["status"]] += 1

    def reduce(self, device, distributed):
        totals = torch.tensor([self.counts[key] for key in self.fields], device=device, dtype=torch.long)
        if distributed:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        c = dict(zip(self.fields, totals.tolist()))
        lengths = torch.tensor(self.lengths, device=device, dtype=torch.long)
        if distributed:
            # Each rank processes exactly examples_per_rank * num_samples rows.
            gathered = [torch.empty_like(lengths) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, lengths)
            lengths = torch.cat(gathered)
        ordered = sorted(lengths.tolist())
        n, correct, length = c["rows"], c["correct"], c["length"]
        def ratio(x, y):
            return x / y if y else None

        return {**{"trajectory_" + key: value for key, value in c.items()},
                "truncation_rate": ratio(length, n),
                "generated_length_p50": ordered[math.ceil(n * .50) - 1] if n else None,
                "generated_length_p95": ordered[math.ceil(n * .95) - 1] if n else None,
                "mean_generated_length": ratio(c["generated"], n),
                "truncated_accuracy": ratio(c["length_correct"], length),
                "completed_accuracy": ratio(correct - c["length_correct"], n - length),
                "near_limit_accuracy": ratio(c["near_limit_correct"], c["near_limit"]),
                "mean_generated_correct": ratio(c["correct_length"], correct),
                "mean_generated_wrong": ratio(c["wrong_length"], n - correct),
                "reward_population_variance": correct * (n - correct) / (n * n) if n else None}


class ActionTrace:
    """Keep sampled log-probabilities only. Forced and finished rows have no action."""
    def __init__(self, size):
        self.size = size
        self.frames = []

    def __call__(self, rows, logps):
        self.frames.append((tuple(rows), logps.detach()))

    def attach(self, metadata):
        if len(metadata) != self.size:
            raise ValueError("policy trace batch mismatch")
        values = [[] for _ in metadata]
        if self.frames:
            packed = torch.cat([frame for _, frame in self.frames]).tolist()
            if not all(map(math.isfinite, packed)):
                raise FloatingPointError("non-finite sampled action logp")
            offset = 0
            for rows, _ in self.frames:
                for row in rows:
                    values[row].append(packed[offset])
                    offset += 1
        for item, logps in zip(metadata, values):
            if len(logps) != sum(item["generated_sample_masks"]):
                raise ValueError("policy trace action count mismatch")
            item["sampled_logps"] = logps


class PolicyAudit:
    """Compare one mixed microbatch per rank, using identical action positions."""
    def __init__(self, *, replay=True):
        self.replay = replay
        self.batch = None

    def record(self, inputs, targets, train_logp, metadata, *, sampled_tokens=None):
        if self.batch is not None:
            return
        behavior = [p for row in metadata for p in row["sampled_logps"]]
        if sampled_tokens is not None and sampled_tokens != len(behavior):
            raise ValueError("sparse projection and rollout action counts differ")
        if not behavior:
            return
        taken = train_logp.detach()[targets >= 0].float()
        if len(behavior) != taken.numel():
            raise ValueError("rollout and training action counts differ")
        sampled = taken.new_tensor(behavior)
        gap = (taken - sampled).double()
        if not torch.isfinite(gap).all():
            raise FloatingPointError("non-finite action log-probability gap")
        summary = torch.stack([gap.new_tensor(gap.numel()), gap.abs().sum(), gap.sum(), gap.abs().max()])
        self.batch = (summary, inputs.clone(), targets.clone()) if self.replay else (summary,)
        # Standalone callers have the eval-mode rollout as their reference.
        # Training captures a matched full-sequence eval replay before stepping.
        if self.replay:
            self.before = sampled
            self.sampled_tokens = sampled_tokens

    def _replay_logp(self, model, device):
        _, inputs, targets = self.batch
        with policy_probe_mode(model, device):
            logp = policy_logp(model, inputs, targets, sampled_tokens=self.sampled_tokens)
            return logp[targets >= 0].float()

    def capture_before(self, model, device):
        """After backward, compare eval to eval independently of training dropout."""
        if self.replay and self.batch is not None:
            self.before = self._replay_logp(model, device)
            if not torch.isfinite(self.before).all():
                raise FloatingPointError("non-finite pre-update action log-probability probe")

    def measure(self, model, device):
        # Local work only. Caller synchronizes failures before reducing.
        if self.batch is None:
            return torch.zeros(7 if self.replay else 4, dtype=torch.float64, device=device)
        if not self.replay:
            return self.batch[0]
        summary = self.batch[0]
        update = (self._replay_logp(model, device) - self.before).double()
        result = torch.stack([*summary[:3], update.abs().sum(), update.sum(), summary[3], update.abs().max()])
        if not torch.isfinite(result).all():
            raise FloatingPointError("non-finite action log-probability probe")
        return result


def reduce_action_stats(values, distributed):
    values = values.clone()
    replay = values.numel() == 7
    offset = 5 if replay else 3
    if distributed:
        dist.all_reduce(values[:offset], op=dist.ReduceOp.SUM)
        dist.all_reduce(values[offset:], op=dist.ReduceOp.MAX)
    if replay:
        n, gap_abs, gap, change_abs, change, peak_gap, peak_change = values.tolist()
    else:
        n, gap_abs, gap, peak_gap = values.tolist()
    result = {"probe_sampled_actions": int(n)}
    if n:
        result.update(rollout_train_logp_mae=gap_abs / n, train_minus_rollout_logp=gap / n,
                      rollout_train_logp_max_abs=peak_gap)
        if replay:
            result.update(sampled_logp_update_mae=change_abs / n,
                          sampled_logp_after_minus_before=change / n,
                          sampled_logp_update_max_abs=peak_change)
    return result
