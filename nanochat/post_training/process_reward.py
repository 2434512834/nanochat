"""Process reward model contracts for step-level supervision."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.protocol.chatml import ALLOWED_ROLES
from nanochat.common import safe_torch_load
from nanochat.fingerprints import canonical_json_sha256
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from nanochat.model.value_head import last_valid_indices
from nanochat.post_training.preference import (
    AssistantResponseTooLong,
    pad_inputs_targets,
    render_assistant_branch,
)
from nanochat.post_training.reasoning import THINK_OPEN, parse_reasoning_trace
from nanochat.runtime.training_runtime import host_to_device_tensor

PRM_CHECKPOINT_SCHEMA = "nanochat.process_reward_model_checkpoint.v2"
PROCESS_SUPERVISION_SCHEMA = "nanochat.process_supervision.v1"
_STEP_BLOCK = re.compile(r"<step>(.*?)</step>", re.DOTALL)
_STEP_LABELS = {
    "introduces_error": 0.0,
    "propagates_error": 0.0,
    "detects_error": 1.0,
    "corrects_error": 1.0,
    "valid_step": 1.0,
    "unverifiable": None,
}


@dataclass(frozen=True)
class ProcessStepBatch:
    inputs: torch.Tensor
    targets: torch.Tensor
    labels: torch.Tensor
    token_counts: torch.Tensor
    truncated_response_count: int = 0
    example_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if self.inputs.ndim != 2 or self.targets.shape != self.inputs.shape:
            raise ValueError("inputs and targets must have matching shape (batch, time)")
        batch = self.inputs.size(0)
        if self.labels.ndim != 1 or self.labels.shape[0] != batch:
            raise ValueError("labels must have shape (batch,)")
        if self.token_counts.ndim != 1 or self.token_counts.shape[0] != batch:
            raise ValueError("token_counts must have shape (batch,)")
        if self.example_ids and len(self.example_ids) != batch:
            raise ValueError("example_ids length must match batch size")


@dataclass(frozen=True)
class ProcessRewardLossResult:
    loss: torch.Tensor
    logits: torch.Tensor
    probabilities: torch.Tensor
    accuracy: torch.Tensor


def build_process_head(n_embd, *, zero_init):
    head = nn.Linear(n_embd, 1, bias=True)
    if zero_init:
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    return head


class ProcessRewardModel(nn.Module):
    """GPT trunk plus a scalar step-correctness head."""

    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt
        self.process_head = build_process_head(gpt.config.n_embd, zero_init=True)

    @property
    def config(self):
        return self.gpt.config

    def forward(self, inputs, targets):
        valid = targets >= 0
        if valid.ndim != 2 or valid.shape != inputs.shape:
            raise ValueError("process reward targets must match inputs")
        last_indices = last_valid_indices(valid)
        hidden = self.gpt.hidden_states(inputs)
        batch_indices = torch.arange(inputs.size(0), device=inputs.device)
        pooled = hidden[batch_indices, last_indices]
        return self.process_head(pooled.float()).squeeze(-1)


def _normalize_label(value, *, source):
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = float(value)
        if 0.0 <= value <= 1.0:
            return value
    if isinstance(value, str):
        folded = value.strip().casefold()
        if folded in {"1", "true", "correct", "positive", "good", "+"}:
            return 1.0
        if folded in {"0", "false", "incorrect", "negative", "bad", "-"}:
            return 0.0
    raise ValueError(f"{source}: process label must be bool, [0,1], or correct/incorrect text")


def _messages_from_row(row, *, source, keep_reasoning_content=False):
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        normalized = []
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise ValueError(f"{source}: messages[{index}] must be an object")
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or role not in ALLOWED_ROLES:
                raise ValueError(f"{source}: messages[{index}].role is unsupported: {role!r}")
            if not isinstance(content, str):
                raise ValueError(f"{source}: messages[{index}].content must be a string")
            item = {"role": role, "content": content}
            if keep_reasoning_content and message.get("reasoning_content") is not None:
                reasoning = message["reasoning_content"]
                if role != "assistant" or not isinstance(reasoning, str):
                    raise ValueError(f"{source}: messages[{index}].reasoning_content needs assistant text")
                item["reasoning_content"] = reasoning
            normalized.append(item)
        if normalized[-1]["role"] == "assistant":
            normalized = normalized[:-1]
        if not normalized:
            raise ValueError(f"{source}: messages must include prompt context")
        return normalized
    prompt = row.get("prompt", row.get("question", row.get("problem")))
    if isinstance(prompt, str) and prompt.strip():
        return [{"role": "user", "content": prompt.strip()}]
    raise ValueError(f"{source}: process row needs messages or prompt/question/problem")


def _step_text(step, *, source):
    for key in ("text", "step", "content", "completion", "response"):
        value = step.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"{source}: process step needs text")


def _step_label(step, *, source):
    if "audit_label" in step:
        audit_label = step["audit_label"]
        if not isinstance(audit_label, str) or audit_label not in _STEP_LABELS:
            raise ValueError(f"{source}: unsupported audit_label")
        expected = _STEP_LABELS[audit_label]
        for key in ("label", "correct"):
            if expected is None:
                if step.get(key) is not None:
                    raise ValueError(f"{source}: {key} conflicts with audit_label=unverifiable")
                continue
            if key in step and _normalize_label(step[key], source=source) != expected:
                raise ValueError(f"{source}: {key} conflicts with audit_label")
        return expected
    if "label" in step:
        return _normalize_label(step["label"], source=source)
    if "correct" in step:
        return _normalize_label(step["correct"], source=source)
    raise ValueError(f"{source}: process step needs label or correct")


def _append_process_step(prefix, text):
    return f"{prefix.rstrip()}\n{text}" if prefix else text


def normalize_process_records(path):
    with open(path, encoding="utf-8") as handle:
        examples, _ = normalize_process_lines(handle, path=path)
    return examples


def _as_reasoning_blocks(text, *, source, allow_prefix=False):
    if not text:
        return ""
    blocks = text if "<step" in text or "</step" in text else f"<step>{text}</step>"
    try:
        parsed = split_process_steps(f"<think>{blocks}</think><answer>1</answer>")
    except ProcessStepParseError as error:
        raise ValueError(f"{source}: invalid process step text ({error})") from error
    if not allow_prefix and len(parsed) != 1:
        raise ValueError(f"{source}: a labeled step must contain exactly one step block")
    return blocks


def normalize_process_lines(lines, *, path, reasoning_steps=False, audit_counts=None):
    """Expand each labeled step with its causal prefix and count excluded labels."""
    examples = []
    unverifiable_steps = 0
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        source = f"{path}:{line_number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            if audit_counts is not None:
                audit_counts["invalid_records"] += 1
                continue
            raise ValueError(f"{source}: invalid process JSON") from error
        try:
            if not isinstance(row, Mapping):
                raise ValueError(f"{source}: row must be an object")
            messages = _messages_from_row(row, source=source, keep_reasoning_content=reasoning_steps)
            steps = row.get("steps")
            if steps is None:
                steps = [row]
            if not isinstance(steps, list) or not steps:
                raise ValueError(f"{source}: steps must be a non-empty list")
        except ValueError:
            if audit_counts is None:
                raise
            audit_counts["invalid_records"] += 1
            continue
        prefix = ""
        has_prior_unverifiable_step = False
        example_id = str(row.get("id", row.get("problem_id", f"{Path(path).stem}-{line_number}")))
        problem_id = row.get("problem_id", row.get("id"))
        for step_index, step in enumerate(steps):
            step_source = f"{source}: steps[{step_index}]"
            try:
                if not isinstance(step, Mapping):
                    raise ValueError(f"{step_source} must be an object")
                text = _step_text(step, source=step_source)
                explicit_prefix = step.get("prefix")
                if explicit_prefix is not None and not isinstance(explicit_prefix, str):
                    raise ValueError(f"{step_source}.prefix must be text")
                if reasoning_steps:
                    text = _as_reasoning_blocks(text, source=step_source)
                    if explicit_prefix is not None:
                        explicit_prefix = _as_reasoning_blocks(
                            explicit_prefix.strip(), source=step_source, allow_prefix=True,
                        )
            except ValueError:
                if audit_counts is None:
                    raise
                audit_counts["invalid_steps"] += 1
                has_prior_unverifiable_step = True
                continue
            step_prefix = prefix if explicit_prefix is None else explicit_prefix.strip()
            response = _append_process_step(step_prefix, text)
            prefix = response
            try:
                label = _step_label(step, source=step_source)
            except ValueError:
                if audit_counts is None:
                    raise
                category = "invalid_steps" if {"audit_label", "label", "correct"}.intersection(step) else "missing_steps"
                audit_counts[category] += 1
                has_prior_unverifiable_step = True
                continue
            if label is None:
                unverifiable_steps += 1
                has_prior_unverifiable_step = True
                continue
            example = {
                "id": f"{example_id}:step{step_index}",
                "messages": messages,
                "response": response,
                "label": label,
                "audit_label": step.get("audit_label"),
                "trajectory": line_number,
                "has_prior_unverifiable_step": has_prior_unverifiable_step,
            }
            if reasoning_steps and problem_id is not None:
                example["problem_id"] = str(problem_id).strip()
            examples.append(example)
            if step.get("audit_label") is None:
                has_prior_unverifiable_step = True
    if not examples and audit_counts is None:
        raise ValueError(f"{path}: no process reward examples")
    return examples, unverifiable_steps


def process_prompt_fingerprint(example):
    """Fingerprint one normalized PRM prompt without step text or label."""
    if not isinstance(example, Mapping) or not isinstance(example.get("messages"), list):
        raise ValueError("process example must contain normalized prompt messages")
    return canonical_json_sha256(example["messages"], ensure_ascii=False)


def require_disjoint_process_prompts(train_examples, val_examples):
    """Reject train/validation leakage at the normalized prompt level."""
    train_prompts = {process_prompt_fingerprint(example) for example in train_examples}
    val_prompts = {process_prompt_fingerprint(example) for example in val_examples}
    overlap = train_prompts.intersection(val_prompts)
    if overlap:
        raise ValueError(
            "PRM train/validation prompt leakage detected: "
            f"{len(overlap)} normalized prompts occur in both splits"
        )


def _problem_id_from_example(example, index):
    example_id = str(example.get("id", index))
    marker = ":step"
    if marker in example_id:
        return example_id.rsplit(marker, 1)[0]
    return example_id


def audit_process_examples(examples, *, allow_empty=False):
    """Summarize whether flattened step labels are useful for PRM training."""
    if not examples and not allow_empty:
        raise ValueError("process examples must be non-empty")
    groups = {}
    labels = []
    for index, example in enumerate(examples):
        if not isinstance(example, Mapping):
            raise ValueError(f"process example {index} must be an object")
        label = _normalize_label(example.get("label"), source=f"process example {index}")
        labels.append(label)
        problem_id = _problem_id_from_example(example, index)
        groups.setdefault(problem_id, []).append(label)

    positive = sum(label > 0.5 for label in labels)
    negative = sum(label < 0.5 for label in labels)
    soft = sum(label not in {0.0, 1.0} for label in labels)
    step_counts = [len(values) for values in groups.values()]
    all_positive = sorted(
        problem_id for problem_id, values in groups.items() if all(label > 0.5 for label in values)
    )
    all_negative = sorted(
        problem_id for problem_id, values in groups.items() if all(label < 0.5 for label in values)
    )
    one_step = sorted(problem_id for problem_id, values in groups.items() if len(values) == 1)
    warnings = []
    if positive == 0:
        warnings.append("no_positive_step_labels")
    if negative == 0:
        warnings.append("no_negative_step_labels")
    if all_positive:
        warnings.append("problems_with_only_positive_steps")
    if all_negative:
        warnings.append("problems_with_only_negative_steps")
    if one_step:
        warnings.append("problems_with_single_step_only")

    total = len(labels)
    return {
        "schema": PROCESS_SUPERVISION_SCHEMA,
        "examples": total,
        "problems": len(groups),
        "positive_examples": positive,
        "negative_examples": negative,
        "soft_label_examples": soft,
        "positive_rate": positive / total if total else None,
        "negative_rate": negative / total if total else None,
        "soft_label_rate": soft / total if total else None,
        "step_count_min": min(step_counts, default=None),
        "step_count_max": max(step_counts, default=None),
        "step_count_mean": sum(step_counts) / len(step_counts) if step_counts else None,
        "all_positive_problem_count": len(all_positive),
        "all_negative_problem_count": len(all_negative),
        "single_step_problem_count": len(one_step),
        "all_positive_problem_examples": all_positive[:20],
        "all_negative_problem_examples": all_negative[:20],
        "single_step_problem_examples": one_step[:20],
        "warnings": warnings,
        "status": "warning" if warnings else "ok",
    }


def audit_process_records(path):
    counts = {"missing_steps": 0, "invalid_steps": 0, "invalid_records": 0}
    with open(path, encoding="utf-8") as handle:
        examples, unverifiable_steps = normalize_process_lines(handle, path=path, audit_counts=counts)
    report = audit_process_examples(examples, allow_empty=True)
    report.update(counts)
    report["verifiable_steps"] = sum(example["label"] >= 0.5 for example in examples)
    report["incorrect_steps"] = report["negative_examples"]
    report["unverifiable_steps"] = unverifiable_steps
    if any(counts.values()):
        report["warnings"].append("missing_or_invalid_process_supervision")
        report["status"] = "warning"
    return report


def build_process_step_batch(
    tokenizer,
    examples,
    *,
    max_seq_len,
    device=None,
    pad_token_id=None,
    allow_response_truncation=False,
    pinned_host_transfer=False,
):
    if not examples:
        raise ValueError("examples must be non-empty")
    if max_seq_len < 4:
        raise ValueError("max_seq_len must be at least 4")
    if pad_token_id is None:
        pad_token_id = tokenizer.get_pad_token_id()
    rendered = []
    labels = []
    example_ids = []
    truncated = 0
    for index, example in enumerate(examples):
        if not isinstance(example, Mapping):
            raise ValueError(f"process example {index} must be an object")
        branch, was_truncated = render_assistant_branch(
            tokenizer,
            list(example["messages"]),
            str(example["response"]),
            max_seq_len,
            allow_response_truncation=allow_response_truncation,
        )
        rendered.append(branch)
        labels.append(_normalize_label(example["label"], source=f"process example {index}"))
        example_ids.append(str(example.get("id", index)))
        truncated += int(was_truncated)
    inputs, targets = zip(*rendered, strict=False)
    inputs_t, targets_t, token_counts_t = pad_inputs_targets(
        inputs,
        targets,
        pad_token_id=pad_token_id,
        device=device,
        pinned_host_transfer=pinned_host_transfer,
    )
    use_pinned_transfer = (
        device is not None and torch.device(device).type == "cuda" and pinned_host_transfer
    )
    return ProcessStepBatch(
        inputs=inputs_t,
        targets=targets_t,
        labels=host_to_device_tensor(
            labels,
            dtype=torch.float,
            device=device,
            pin_memory=use_pinned_transfer,
            non_blocking=use_pinned_transfer,
        ),
        token_counts=token_counts_t,
        truncated_response_count=truncated,
        example_ids=tuple(example_ids),
    )


def process_binary_loss(logits, labels, *, pos_weight=None, reduction="mean"):
    if pos_weight is not None:
        pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32, device=logits.device)
    return F.binary_cross_entropy_with_logits(
        logits.float(), labels.float(), pos_weight=pos_weight, reduction=reduction,
    )


def process_step_loss(model, batch, *, pos_weight=None):
    if not isinstance(batch, ProcessStepBatch):
        raise TypeError("batch must be ProcessStepBatch")
    logits = model(batch.inputs, batch.targets).float()
    labels = batch.labels.float()
    loss = process_binary_loss(logits, labels, pos_weight=pos_weight)
    probabilities = torch.sigmoid(logits.detach())
    predictions = (probabilities >= 0.5).float()
    accuracy = (predictions == (labels >= 0.5).float()).float()
    return ProcessRewardLossResult(loss, logits.detach(), probabilities, accuracy)


class ProcessStepParseError(ValueError):
    """A completion cannot be scored as a complete step sequence."""


def _parse_process_steps(completion):
    trace = parse_reasoning_trace(completion)
    text = trace.thinking
    if not trace.valid:
        raise ProcessStepParseError("invalid_reasoning_trace")
    start = completion.index(text, completion.index(THINK_OPEN) + len(THINK_OPEN))
    steps = []
    cursor = 0
    for match in _STEP_BLOCK.finditer(text):
        if text[cursor : match.start()].strip():
            raise ProcessStepParseError("text_outside_steps")
        step = match.group(1).strip()
        if not step:
            raise ProcessStepParseError("empty_step")
        if "<step" in step or "</step" in step:
            raise ProcessStepParseError("nested_or_malformed_step")
        steps.append((step, start + match.start(), start + match.end()))
        cursor = match.end()
    if "<step" in text[cursor:] or "</step" in text[cursor:]:
        raise ProcessStepParseError("incomplete_or_malformed_step")
    if text[cursor:].strip():
        raise ProcessStepParseError("text_outside_steps")
    if not steps:
        raise ProcessStepParseError("no_steps")
    if "<step" in trace.answer or "</step" in trace.answer:
        raise ProcessStepParseError("step_in_answer")
    return steps


def split_process_steps(completion):
    return [step for step, _, _ in _parse_process_steps(completion)]


def process_step_token_credits(
    tokenizer, generated_tokens, completion, step_scores, *, terminal_token_ids, weight, reference_mean,
):
    """Map each PRM score to sampled tokens inside its tagged step block."""
    steps = _parse_process_steps(completion)
    contributions = process_reward_contributions(step_scores, weight=weight, reference_mean=reference_mean)
    if len(steps) != len(contributions):
        raise ValueError("PRM must return one score per process step")
    # Thinking rollouts prefill the opening marker and its newline. The terminal
    # action remains in the policy loss, but has no step credit.
    prefill = f"{THINK_OPEN}\n"
    if not completion.startswith(prefill):
        return None
    stop = len(generated_tokens)
    if stop and generated_tokens[-1] in terminal_token_ids:
        stop -= 1
    token_bytes = [tokenizer.decode_single_token_bytes(token) for token in generated_tokens[:stop]]
    sampled_text = completion[len(prefill):]
    if b"".join(token_bytes) != sampled_text.encode("utf-8"):
        return None
    credits = [0.0] * len(generated_tokens)
    token_index = token_start = 0
    for (_, start, end), contribution in zip(steps, contributions, strict=True):
        step_start = len(completion[len(prefill):start].encode("utf-8"))
        step_end = len(completion[len(prefill):end].encode("utf-8"))
        step_has_tokens = False
        while token_index < stop:
            token_end = token_start + len(token_bytes[token_index])
            if token_end > step_end:
                break
            if token_start >= step_start:
                credits[token_index] = contribution
                step_has_tokens = True
            token_index += 1
            token_start = token_end
        if not step_has_tokens:
            return None
    return credits


def _unscored_process_completion(reason):
    return {
        "status": "unscored",
        "reason": reason,
        "mean_step_score": None,
        "min_step_score": None,
        "steps": 0,
        "step_scores": [],
    }


def process_reward_contributions(scores, *, weight, reference_mean):
    """Apply PRM only to groups whose candidates can all be scored."""
    if not 0 < weight <= 1 or not 0 <= reference_mean <= 1:
        raise ValueError("PRM weight must be in (0, 1] and reference mean in [0, 1]")
    if any(score is None for score in scores):
        return [0.0] * len(scores)
    if any(not 0 <= score <= 1 for score in scores):
        raise ValueError("PRM scores must be in [0, 1]")
    return [weight * (score - reference_mean) for score in scores]


@torch.no_grad()
def score_process_completion(
    model,
    tokenizer,
    conversation,
    completion,
    *,
    max_seq_len=None,
    device=None,
    generation_truncated=False,
):
    if generation_truncated:
        return _unscored_process_completion("generation_truncated")
    try:
        steps = split_process_steps(completion)
    except ProcessStepParseError as error:
        return _unscored_process_completion(str(error))
    messages = list(conversation.get("messages", []))
    if messages and messages[-1].get("role") == "assistant":
        messages = messages[:-1]
    if not messages:
        raise ValueError("conversation must contain prompt messages")
    max_seq_len = max_seq_len or model.config.sequence_len
    device = model.gpt.get_device() if device is None else device
    cumulative = ""
    examples = []
    for index, step in enumerate(steps):
        cumulative = _append_process_step(cumulative, step)
        examples.append(
            {
                "id": f"candidate:step{index}",
                "messages": messages,
                "response": cumulative,
                "label": 0.0,
            }
        )
    try:
        batch = build_process_step_batch(
            tokenizer,
            examples,
            max_seq_len=max_seq_len,
            device=device,
            allow_response_truncation=False,
        )
    except AssistantResponseTooLong:
        return _unscored_process_completion("prm_response_truncated")
    if batch.truncated_response_count:
        return _unscored_process_completion("prm_response_truncated")
    logits = model(batch.inputs, batch.targets).float()
    probabilities = torch.sigmoid(logits)
    return {
        "status": "scored",
        "reason": None,
        "mean_step_score": float(probabilities.mean().item()),
        "min_step_score": float(probabilities.min().item()),
        "steps": int(probabilities.numel()),
        "step_scores": [float(value) for value in probabilities.detach().cpu().tolist()],
    }


def load_process_reward_model_checkpoint(path, device):
    payload = safe_torch_load(path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("schema") != PRM_CHECKPOINT_SCHEMA:
        raise ValueError(f"{path}: unsupported process reward model checkpoint")
    payload.pop("optimizer_state_dict", None)
    payload.pop("training_state", None)
    config_payload = payload.get("model_config")
    if not isinstance(config_payload, dict):
        raise ValueError(f"{path}: PRM checkpoint has no model_config")
    gpt = GPT(GPTConfig(**config_payload))
    gpt.load_state_dict(payload["gpt_state_dict"], strict=True)
    model = ProcessRewardModel(gpt)
    model.process_head.load_state_dict(payload["process_head_state_dict"], strict=True)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model, payload


__all__ = [
    "PRM_CHECKPOINT_SCHEMA",
    "PROCESS_SUPERVISION_SCHEMA",
    "ProcessRewardLossResult",
    "ProcessRewardModel",
    "ProcessStepBatch",
    "audit_process_examples",
    "audit_process_records",
    "build_process_head",
    "build_process_step_batch",
    "load_process_reward_model_checkpoint",
    "normalize_process_records",
    "normalize_process_lines",
    "process_binary_loss",
    "process_prompt_fingerprint",
    "process_step_loss",
    "require_disjoint_process_prompts",
    "score_process_completion",
    "split_process_steps",
]
