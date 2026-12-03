"""
Functions for evaluating the CORE metric, as described in the DCLM paper.
https://arxiv.org/abs/2406.11794

Schema and language-model tasks score only explicitly delimited continuation
tokens and reject ambiguous token boundaries.
"""

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist
from jinja2 import Template

TOP_LABEL_CALIBRATION_SCHEMA = "nanochat.top_label_calibration.v1"


def _as_finite_vector(values, name: str) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().float().cpu().reshape(-1)
    elif isinstance(values, Iterable) and not isinstance(values, (str, bytes, Mapping)):
        tensor = torch.tensor(list(values), dtype=torch.float32)
    else:
        raise TypeError(f"{name} must be a tensor or numeric iterable")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _validate_probability_vector(values, name: str) -> torch.Tensor:
    tensor = _as_finite_vector(values, name)
    if not torch.all((0.0 <= tensor) & (tensor <= 1.0)):
        raise ValueError(f"{name} must be in [0, 1]")
    return tensor


def top_label_calibration_metrics(
    confidences,
    correctness,
    *,
    num_bins: int = 10,
    overconfidence_threshold: float = 0.9,
    selective_thresholds: Iterable[float] = (0.5, 0.8, 0.9),
) -> dict[str, object]:
    confidence = _validate_probability_vector(confidences, "confidences")
    target = _validate_probability_vector(correctness, "correctness")
    if target.shape != confidence.shape:
        raise ValueError("correctness must have the same shape as confidences")
    if not torch.all((target == 0.0) | (target == 1.0)):
        raise ValueError("correctness must contain only binary values")
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError("num_bins must be a positive integer")
    if (
        isinstance(overconfidence_threshold, bool)
        or not isinstance(overconfidence_threshold, (int, float))
        or not math.isfinite(float(overconfidence_threshold))
        or not 0.0 <= float(overconfidence_threshold) <= 1.0
    ):
        raise ValueError("overconfidence_threshold must be a finite number in [0, 1]")
    overconfidence_threshold = float(overconfidence_threshold)

    thresholds = []
    for index, threshold in enumerate(selective_thresholds):
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or not 0.0 <= float(threshold) <= 1.0
        ):
            raise ValueError(f"selective_thresholds[{index}] must be in [0, 1]")
        threshold = float(threshold)
        if threshold not in thresholds:
            thresholds.append(threshold)

    bin_edges = torch.linspace(0.0, 1.0, num_bins + 1)
    bins = []
    ece = torch.tensor(0.0)
    for index in range(num_bins):
        lower = bin_edges[index]
        upper = bin_edges[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if index == num_bins - 1 else confidence < upper
        )
        count = int(mask.sum().item())
        if count == 0:
            continue
        mean_confidence = confidence[mask].mean()
        accuracy = target[mask].mean()
        gap = torch.abs(mean_confidence - accuracy)
        ece = ece + mask.float().mean() * gap
        bins.append(
            {
                "lower": float(lower.item()),
                "upper": float(upper.item()),
                "count": count,
                "mean_confidence": float(mean_confidence.item()),
                "accuracy": float(accuracy.item()),
                "absolute_gap": float(gap.item()),
            }
        )

    brier = torch.mean((confidence - target) ** 2)
    order = torch.argsort(confidence, descending=True, stable=True)
    sorted_errors = 1.0 - target[order]
    prefix_count = torch.arange(1, confidence.numel() + 1, dtype=torch.float32)
    risk_by_coverage = torch.cumsum(sorted_errors, dim=0) / prefix_count
    overconfident_errors = (confidence >= overconfidence_threshold) & (target == 0.0)

    selective = {}
    for threshold in thresholds:
        mask = confidence >= threshold
        selected = int(mask.sum().item())
        selective[f"confidence_at_least_{threshold:g}"] = {
            "threshold": threshold,
            "selected_examples": selected,
            "coverage": selected / confidence.numel(),
            "accuracy": float(target[mask].mean().item()) if selected else None,
            "risk": float((1.0 - target[mask]).mean().item()) if selected else None,
        }

    return {
        "schema": TOP_LABEL_CALIBRATION_SCHEMA,
        "confidence_semantics": "caller_supplied_top_label_confidence",
        "examples": int(confidence.numel()),
        "num_bins": num_bins,
        "accuracy": float(target.mean().item()),
        "confidence_mean": float(confidence.mean().item()),
        "calibration_ece": float(ece.item()),
        "brier_score": float(brier.item()),
        "aurc": float(risk_by_coverage.mean().item()),
        "overconfidence_threshold": overconfidence_threshold,
        "overconfident_error_count": int(overconfident_errors.sum().item()),
        "overconfident_error_rate": float(overconfident_errors.float().mean().item()),
        "bins": bins,
        "selective": selective,
    }


# -----------------------------------------------------------------------------
# Prompt rendering utilities


def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a multiple choice question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        "fewshot_examples": fewshot_examples,
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }
    return [template.render(choice=choice, **context) for choice in item["choices"]]


def render_prompts_schema(
    item,
    continuation_delimiter,
    fewshot_examples=None,
    *,
    include_continuation=True,
):
    """Render complete prompts for a schema question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        "fewshot_examples": fewshot_examples,
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }
    return [
        template.render(
            context=context_option,
            include_continuation=include_continuation,
            **context,
        )
        for context_option in item["context_options"]
    ]


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    """
    Render complete prompt for a language modeling task.
    Notice that we manually trim the context in the template,
    which in some datasets seems to have trailing whitespace (which we don't want).
    """
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        "fewshot_examples": fewshot_examples,
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }
    # Return two prompts: without and with the continuation
    prompt_without = template.render(include_continuation=False, **context)
    prompt_with = template.render(include_continuation=True, **context)
    # Due to the way the data seems to be stored, I think I need to strip in the case of LM here.
    # Otherwise we may get trailing whitespaces in prompt_without (which get absorbed into the next
    # token in prompt_with), meaning we don't get a nice and clean prefix in the token space
    # to detect the final continuation. Tokenizers...
    prompt_without = prompt_without.strip()
    return [prompt_without, prompt_with]


def find_common_length(token_sequences, direction="left"):
    """
    Find the length of the common prefix or suffix across token sequences
    - direction: 'left' for prefix, 'right' for suffix
    """
    min_len = min(len(seq) for seq in token_sequences)
    indices = {"left": range(min_len), "right": range(-1, -min_len - 1, -1)}[direction]
    # Find the first position where the token sequences differ
    for i, idx in enumerate(indices):
        token = token_sequences[0][idx]
        if not all(seq[idx] == token for seq in token_sequences):
            return i
    return min_len


def stack_sequences(tokens, pad_token_id):
    """Stack up a list of token sequences, pad to longest on the right"""
    bsz, seq_len = len(tokens), max(len(x) for x in tokens)
    input_ids = torch.full((bsz, seq_len), pad_token_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        input_ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
    return input_ids


def model_context_length(model):
    """Return the model's configured context contract across native/wrapped models."""
    for candidate in (model, getattr(model, "module", None)):
        if candidate is None:
            continue
        config = getattr(candidate, "config", None)
        value = getattr(config, "sequence_len", None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        value = getattr(candidate, "max_seq_len", None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def truncate_scored_sequences(tokens, start_indices, end_indices, max_tokens):
    """Crop every candidate at one shared left boundary."""
    if len(tokens) != len(start_indices) or len(tokens) != len(end_indices):
        raise ValueError("tokens and score index lists must have the same length")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 2:
        raise ValueError(
            "model context length must be an integer >= 2 for autoregressive evaluation"
        )

    cropped_tokens = []
    cropped_starts = []
    cropped_ends = []
    shared_crop = max(0, max(len(sequence) for sequence in tokens) - max_tokens)
    for row, (sequence, start, end) in enumerate(
        zip(tokens, start_indices, end_indices, strict=False)
    ):
        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("score indices must be integers")
        if start < 1 or end <= start or end > len(sequence):
            raise ValueError(
                f"invalid score span for row {row}: start={start}, end={end}, "
                f"sequence_length={len(sequence)}"
            )
        if shared_crop >= len(sequence):
            raise ValueError(
                f"shared context truncation removes all tokens for row {row}: "
                f"crop={shared_crop}, sequence_length={len(sequence)}"
            )
        new_start = start - shared_crop
        new_end = end - shared_crop
        if new_start < 1:
            raise ValueError(
                f"context truncation removes the autoregressive prefix for row {row}: "
                f"start={start}, crop={shared_crop}, max_tokens={max_tokens}"
            )
        if new_end <= new_start:
            raise ValueError(
                f"context truncation removes the scored continuation for row {row}: "
                f"start={start}, end={end}, crop={shared_crop}"
            )
        cropped_tokens.append(sequence[shared_crop:])
        cropped_starts.append(new_start)
        cropped_ends.append(new_end)
    return cropped_tokens, cropped_starts, cropped_ends


def batch_sequences_mc(tokenizer, prompts):
    # In multiple choice, contexts are the same but the continuation is different (common prefix)
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    # figure out the start and end of each continuation
    answer_start_idx = find_common_length(tokens, direction="left")
    start_indices = [answer_start_idx] * len(prompts)
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


def batch_sequences_schema(tokenizer, prompts, context_prompts=None):
    # Tokenize each context independently and require it to remain an exact
    # token prefix after appending the continuation. Inferring the boundary
    # from a shared suffix can silently count context tokens as answer tokens.
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    if context_prompts is None:
        raise ValueError("schema scoring requires separately rendered context prompts")
    context_tokens = tokenizer(context_prompts, prepend=tokenizer.get_bos_token_id())
    if len(context_tokens) != len(tokens):
        raise ValueError("schema context/full prompt counts differ")
    start_indices = []
    for row, (context, full) in enumerate(zip(context_tokens, tokens, strict=False)):
        if len(context) >= len(full):
            raise ValueError(f"schema continuation must add tokens for row {row}")
        if context != full[: len(context)]:
            raise ValueError(
                f"schema context is not a token prefix after continuation for row {row}"
            )
        start_indices.append(len(context))
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


def batch_sequences_lm(tokenizer, prompts):
    # In LM tasks, we have two prompts: without and with continuation
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    tokens_without, tokens_with = tokens
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    if start_idx >= end_idx:
        raise ValueError("language-model continuation must add at least one token")
    if tokens_without != tokens_with[:start_idx]:
        raise ValueError("language-model prompt must be a token prefix of prompt plus continuation")
    # we only need the with continuation prompt in the LM task, i.e. batch size of 1
    return [tokens_with], [start_idx], [end_idx]


@torch.no_grad()
def forward_model(model, input_ids):
    """
    Take BxT tensor of token ids, return BxT tensor of losses and argmax predictions.
    The last column of losses is set to nan because we don't have autoregressive targets there.
    """
    batch_size, seq_len = input_ids.size()
    outputs = model(input_ids)
    # Roll the tensor to the left by one position to get the (autoregressive) target ids
    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    # Calculate cross entropy at all positions
    losses = torch.nn.functional.cross_entropy(
        outputs.view(batch_size * seq_len, -1),
        target_ids.view(batch_size * seq_len),
        reduction="none",
    ).view(batch_size, seq_len)
    # Set the last column to be nan because there is no autoregressive loss there
    losses[:, -1] = float("nan")
    # Get the argmax predictions at each position
    predictions = outputs.argmax(dim=-1)
    return losses, predictions


@torch.no_grad()
def evaluate_example(
    idx: int,
    model: Any,
    tokenizer: Any,
    data: Sequence[Mapping[str, Any]],
    device: torch.device | str,
    task_meta: Mapping[str, Any],
    *,
    return_details: bool = False,
) -> bool | dict[str, Any]:
    """Evaluate one example while preserving the historical boolean return by default."""
    item = data[idx]
    task_type = task_meta["task_type"]
    num_fewshot = task_meta["num_fewshot"]
    continuation_delimiter = task_meta["continuation_delimiter"]

    # Sample few-shot examples (excluding current item)
    fewshot_examples = []
    if num_fewshot > 0:
        if num_fewshot > len(data) - 1:
            raise ValueError(
                f"num_fewshot={num_fewshot} requires at least {num_fewshot + 1} task examples"
            )
        rng = random.Random(1234 + idx)
        available_indices = [i for i in range(len(data)) if i != idx]
        fewshot_indices = rng.sample(available_indices, num_fewshot)
        fewshot_examples = [data[i] for i in fewshot_indices]

    # Render prompts and batch sequences based on task type
    if task_type == "multiple_choice":
        prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_mc(tokenizer, prompts)
    elif task_type == "schema":
        prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        context_prompts = render_prompts_schema(
            item,
            continuation_delimiter,
            fewshot_examples,
            include_continuation=False,
        )
        tokens, start_idxs, end_idxs = batch_sequences_schema(
            tokenizer,
            prompts,
            context_prompts,
        )
    elif task_type == "language_modeling":
        prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    # Some models can't forward sequences beyond a certain length (e.g. GPT-2)
    # In these cases, we have to truncate sequences to max length and adjust the indices
    max_tokens = model_context_length(model)
    if max_tokens is not None:
        tokens, start_idxs, end_idxs = truncate_scored_sequences(
            tokens,
            start_idxs,
            end_idxs,
            max_tokens,
        )

    # Stack up all the sequences into a batch
    pad_token_id = tokenizer.get_pad_token_id()
    input_ids = stack_sequences(tokens, pad_token_id)
    input_ids = input_ids.to(device)

    # Forward the model, get the autoregressive loss and argmax prediction at each token
    losses, predictions = forward_model(model, input_ids)

    # See if the losses/predictions come out correctly
    if task_type == "language_modeling":
        # language modeling task is currently always batch size 1
        si = start_idxs[0]
        ei = end_idxs[0]
        # predictions[i] predict input_ids[i+1] autoregressively
        predicted_tokens = predictions[0, si - 1 : ei - 1]
        actual_tokens = input_ids[0, si:ei]
        is_correct = torch.all(predicted_tokens == actual_tokens).item()
        confidence = None
        predicted_index = None
    elif task_type in ["multiple_choice", "schema"]:
        # For MC/schema: find the option with lowest average loss
        mean_losses = torch.stack(
            [
                losses[i, si - 1 : ei - 1].mean()
                for i, (si, ei) in enumerate(zip(start_idxs, end_idxs, strict=False))
            ]
        )
        predicted_index = int(torch.argmin(mean_losses).item())
        option_probabilities = torch.softmax(-mean_losses.float(), dim=0)
        confidence = float(option_probabilities[predicted_index].item())
        is_correct = predicted_index == item["gold"]
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    if not return_details:
        return bool(is_correct)
    return {
        "correct": bool(is_correct),
        "confidence": confidence,
        "confidence_semantics": (
            "softmax_of_negative_mean_continuation_nll" if confidence is not None else None
        ),
        "predicted_index": predicted_index,
        "gold_index": item.get("gold"),
        "task_type": task_type,
    }


def evaluate_task(
    model: Any,
    tokenizer: Any,
    data: Sequence[Mapping[str, Any]],
    device: torch.device | str,
    task_meta: Mapping[str, Any],
    *,
    return_details: bool = False,
    calibration_bins: int = 10,
) -> float | dict[str, Any]:
    """
    This function is responsible for evaluating one task across many examples.
    It also handles dispatch to all processes if the script is run with torchrun.
    """
    if not data:
        raise ValueError("CORE task contains no examples; refusing to report NaN accuracy")
    num_fewshot = task_meta.get("num_fewshot")
    if isinstance(num_fewshot, bool) or not isinstance(num_fewshot, int) or num_fewshot < 0:
        raise ValueError("task num_fewshot must be a non-negative integer")
    if num_fewshot > len(data) - 1:
        raise ValueError(
            f"num_fewshot={num_fewshot} requires at least {num_fewshot + 1} task examples"
        )
    if (
        isinstance(calibration_bins, bool)
        or not isinstance(calibration_bins, int)
        or calibration_bins < 1
    ):
        raise ValueError("calibration_bins must be a positive integer")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    correct = torch.zeros(len(data), dtype=torch.float32, device=device)
    confidence = torch.zeros(len(data), dtype=torch.float32, device=device)
    confidence_supported = torch.zeros(len(data), dtype=torch.float32, device=device)
    # stride the examples to each rank
    for idx in range(rank, len(data), world_size):
        details = evaluate_example(
            idx,
            model,
            tokenizer,
            data,
            device,
            task_meta,
            return_details=True,
        )
        correct[idx] = float(details["correct"])
        if details["confidence"] is not None:
            confidence[idx] = details["confidence"]
            confidence_supported[idx] = 1.0
    # sync results across all the processes if running distributed
    if world_size > 1:
        dist.barrier()
        dist.all_reduce(correct, op=dist.ReduceOp.SUM)
        dist.all_reduce(confidence, op=dist.ReduceOp.SUM)
        dist.all_reduce(confidence_supported, op=dist.ReduceOp.SUM)
    accuracy = correct.mean().item()
    if not return_details:
        return accuracy
    supported_mask = confidence_supported > 0.0
    supported_examples = int(supported_mask.sum().item())
    calibration = None
    if supported_examples:
        calibration = top_label_calibration_metrics(
            confidence[supported_mask],
            correct[supported_mask],
            num_bins=calibration_bins,
        )
    return {
        "schema": "nanochat.core_task_eval.v2",
        "accuracy": accuracy,
        "examples": len(data),
        "confidence_supported_examples": supported_examples,
        "calibration": calibration,
    }
