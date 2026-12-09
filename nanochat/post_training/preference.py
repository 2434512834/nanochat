"""Preference-pair tensorization and DPO loss helpers."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nanochat.fingerprints import canonical_json_sha256
from nanochat.runtime.training_runtime import host_to_device_tensor


@dataclass
class PreferenceBatch:
    chosen_inputs: torch.Tensor
    chosen_targets: torch.Tensor
    rejected_inputs: torch.Tensor
    rejected_targets: torch.Tensor
    chosen_token_counts: torch.Tensor
    rejected_token_counts: torch.Tensor
    truncated_response_counts: torch.Tensor
    truncated_response_count: int
    example_fingerprints: tuple[str, ...] | None = None


@dataclass
class DPOResult:
    losses: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    policy_margin: torch.Tensor
    reference_margin: torch.Tensor
    accuracy: torch.Tensor

    @property
    def loss(self):
        return self.losses.mean()


def render_preference_pair(tokenizer, example, max_seq_len, *, allow_response_truncation=False):
    if max_seq_len < 4:
        raise ValueError("max_seq_len must be at least 4")
    prompt_messages = list(example["messages"])
    empty_ids, _empty_mask = tokenizer.render_conversation(
        {
            "messages": prompt_messages + [{"role": "assistant", "content": ""}],
            "sft_options": {"truncation": "error", "source": "preference prompt"},
        },
        max_tokens=None,
    )
    if len(empty_ids) == 0:
        raise ValueError("tokenizer rendered an empty preference prompt")
    if len(empty_ids) - 1 > max_seq_len:
        raise ValueError(
            f"preference prompt is too long for max_seq_len={max_seq_len}: "
            f"prompt_tokens={len(empty_ids) - 1}"
        )

    chosen, chosen_was_truncated = render_assistant_branch(
        tokenizer,
        prompt_messages,
        example["chosen"],
        max_seq_len,
        allow_response_truncation=allow_response_truncation,
    )
    rejected, rejected_was_truncated = render_assistant_branch(
        tokenizer,
        prompt_messages,
        example["rejected"],
        max_seq_len,
        allow_response_truncation=allow_response_truncation,
    )
    if chosen == rejected:
        raise ValueError(
            "chosen and rejected responses are token-identical after rendering/truncation; "
            "this preference pair would produce no DPO learning signal"
        )
    return {
        "chosen": chosen,
        "rejected": rejected,
        "truncated_response_count": int(chosen_was_truncated) + int(rejected_was_truncated),
    }


class AssistantResponseTooLong(ValueError):
    """The complete assistant branch exceeds the configured context window."""


def render_assistant_branch(
    tokenizer,
    prompt_messages,
    response,
    max_seq_len,
    *,
    allow_response_truncation,
):
    """Use the exact SFT assistant renderer and derive its response mask."""

    def render(content):
        ids, mask = tokenizer.render_conversation(
            {
                "messages": [
                    *prompt_messages,
                    {"role": "assistant", "content": content},
                ],
                "sft_options": {"truncation": "error", "source": "preference response"},
            },
            max_tokens=None,
        )
        return ids, mask

    ids, mask = render(response)
    if len(ids) == 0:
        raise ValueError("tokenizer rendered an empty preference response")
    truncated = len(ids) - 1 > max_seq_len
    if truncated and not allow_response_truncation:
        raise AssistantResponseTooLong(
            "preference response exceeds the context window; refusing silent truncation: "
            f"rendered_tokens={len(ids) - 1}, max_seq_len={max_seq_len}. "
            "Increase --max-seq-len or explicitly pass --allow-response-truncation."
        )
    if truncated:
        best = None
        # BPE length is not monotonic in the number of source characters:
        # appending text can merge an earlier boundary and reduce token count.
        # Scan longest-to-shortest so the first fit is provably the longest
        # valid rendered prefix, while the renderer rebuilds all ChatML control
        # tokens instead of slicing a serialized protocol.
        for end in range(len(response) - 1, -1, -1):
            candidate = render(response[:end])
            if len(candidate[0]) - 1 <= max_seq_len:
                best = candidate
                break
        if best is None:
            raise ValueError("preference prompt leaves no room for an assistant response")
        ids, mask = best
    inputs = list(ids[:-1])
    targets = [
        token if supervised else -1 for token, supervised in zip(ids[1:], mask[1:], strict=False)
    ]
    if not any(token >= 0 for token in targets):
        raise ValueError("preference response has no supervised assistant tokens")
    return (inputs, targets), truncated


def build_preference_batch(
    tokenizer,
    examples,
    max_seq_len,
    device=None,
    pad_token_id=None,
    *,
    allow_response_truncation=False,
    pinned_host_transfer=False,
):
    if not examples:
        raise ValueError("examples must be non-empty")
    if pad_token_id is None:
        pad_token_id = tokenizer.get_pad_token_id()
    rendered = [
        render_preference_pair(
            tokenizer,
            example,
            max_seq_len=max_seq_len,
            allow_response_truncation=allow_response_truncation,
        )
        for example in examples
    ]
    example_fingerprints = tuple(rendered_preference_fingerprint(row) for row in rendered)
    chosen_inputs, chosen_targets = zip(*(row["chosen"] for row in rendered), strict=False)
    rejected_inputs, rejected_targets = zip(*(row["rejected"] for row in rendered), strict=False)
    chosen_inputs_t, chosen_targets_t, chosen_counts_t = pad_inputs_targets(
        chosen_inputs,
        chosen_targets,
        pad_token_id=pad_token_id,
        device=device,
        pinned_host_transfer=pinned_host_transfer,
    )
    rejected_inputs_t, rejected_targets_t, rejected_counts_t = pad_inputs_targets(
        rejected_inputs,
        rejected_targets,
        pad_token_id=pad_token_id,
        device=device,
        pinned_host_transfer=pinned_host_transfer,
    )
    use_pinned_transfer = (
        device is not None and torch.device(device).type == "cuda" and pinned_host_transfer
    )
    return PreferenceBatch(
        chosen_inputs=chosen_inputs_t,
        chosen_targets=chosen_targets_t,
        rejected_inputs=rejected_inputs_t,
        rejected_targets=rejected_targets_t,
        chosen_token_counts=chosen_counts_t,
        rejected_token_counts=rejected_counts_t,
        truncated_response_counts=host_to_device_tensor(
            [row["truncated_response_count"] for row in rendered],
            dtype=torch.long,
            device=device,
            pin_memory=use_pinned_transfer,
            non_blocking=use_pinned_transfer,
        ),
        truncated_response_count=sum(row["truncated_response_count"] for row in rendered),
        example_fingerprints=example_fingerprints,
    )


def rendered_preference_fingerprint(rendered):
    """Hash the exact rendered DPO tensors a reference-logprob cache binds to."""
    return canonical_json_sha256(
        {
            "schema": "nanochat.rendered_preference_pair.v1",
            "chosen": {
                "inputs": list(rendered["chosen"][0]),
                "targets": list(rendered["chosen"][1]),
            },
            "rejected": {
                "inputs": list(rendered["rejected"][0]),
                "targets": list(rendered["rejected"][1]),
            },
            "truncated_response_count": int(rendered["truncated_response_count"]),
        },
        ensure_ascii=False,
    )


def shard_indices(total, rank, world_size):
    """Return a non-overlapping strided shard of ``range(total)``."""
    for name, value in (("total", total), ("rank", rank), ("world_size", world_size)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if total < 0:
        raise ValueError("total must be non-negative")
    if world_size < 1:
        raise ValueError("world_size must be positive")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    return list(range(rank, total, world_size))


def pad_inputs_targets(
    inputs_rows,
    targets_rows,
    pad_token_id,
    device=None,
    *,
    pinned_host_transfer=False,
):
    max_len = max(len(row) for row in inputs_rows)
    padded_inputs = []
    padded_targets = []
    counts = []
    for inputs, targets in zip(inputs_rows, targets_rows, strict=False):
        if len(inputs) != len(targets):
            raise ValueError("inputs and targets must have the same length")
        pad_len = max_len - len(inputs)
        padded_inputs.append(list(inputs) + [pad_token_id] * pad_len)
        padded_targets.append(list(targets) + [-1] * pad_len)
        counts.append(sum(1 for token in targets if token >= 0))
    use_pinned_transfer = (
        device is not None and torch.device(device).type == "cuda" and pinned_host_transfer
    )
    return (
        host_to_device_tensor(
            padded_inputs,
            dtype=torch.long,
            device=device,
            pin_memory=use_pinned_transfer,
            non_blocking=use_pinned_transfer,
        ),
        host_to_device_tensor(
            padded_targets,
            dtype=torch.long,
            device=device,
            pin_memory=use_pinned_transfer,
            non_blocking=use_pinned_transfer,
        ),
        host_to_device_tensor(
            counts,
            dtype=torch.float,
            device=device,
            pin_memory=use_pinned_transfer,
            non_blocking=use_pinned_transfer,
        ),
    )


def sequence_logps(
    model,
    inputs,
    targets,
    length_normalize=False,
    loss_impl="valid_only",
    loss_chunk_size=1024,
):
    loss = model(
        inputs,
        targets,
        loss_reduction="none",
        loss_impl=loss_impl,
        loss_chunk_size=loss_chunk_size,
    ).view_as(inputs)
    valid_mask = targets >= 0
    token_counts = valid_mask.sum(dim=1).clamp(min=1)
    logps = (-loss * valid_mask).sum(dim=1)
    if length_normalize:
        logps = logps / token_counts
    return logps


def dpo_loss_from_logps(
    policy_chosen_logps,
    policy_rejected_logps,
    reference_chosen_logps,
    reference_rejected_logps,
    beta=0.1,
    label_smoothing=0.0,
):
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    if not math.isfinite(label_smoothing) or label_smoothing < 0 or label_smoothing >= 0.5:
        raise ValueError("label_smoothing must be in [0, 0.5)")
    dtype = torch.promote_types(policy_chosen_logps.dtype, reference_chosen_logps.dtype)
    work_dtype = dtype if policy_chosen_logps.device.type == "mps" else torch.float64
    pc, pr, rc, rr = (value.to(dtype=work_dtype) for value in (
        policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps,
    ))
    policy_margin = pc - pr
    reference_margin = rc - rr
    logits = beta * (policy_margin - reference_margin)
    losses = -F.logsigmoid(logits)
    if label_smoothing:
        losses = (1.0 - label_smoothing) * losses - label_smoothing * F.logsigmoid(-logits)
    chosen_margin, rejected_margin = (pc - rc).detach(), (pr - rr).detach()
    accuracy = (chosen_margin > rejected_margin).float()
    return DPOResult(
        losses=losses.to(dtype),
        chosen_rewards=(beta * chosen_margin).to(dtype),
        rejected_rewards=(beta * rejected_margin).to(dtype),
        policy_margin=policy_margin.detach().to(dtype),
        reference_margin=reference_margin.detach().to(dtype),
        accuracy=accuracy,
    )


def compute_dpo_loss(
    model,
    reference_model,
    batch,
    beta=0.1,
    length_normalize=False,
    loss_impl="valid_only",
    loss_chunk_size=1024,
    label_smoothing=0.0,
    reference_chosen_logps=None,
    reference_rejected_logps=None,
):
    policy_chosen = sequence_logps(
        model,
        batch.chosen_inputs,
        batch.chosen_targets,
        length_normalize=length_normalize,
        loss_impl=loss_impl,
        loss_chunk_size=loss_chunk_size,
    )
    policy_rejected = sequence_logps(
        model,
        batch.rejected_inputs,
        batch.rejected_targets,
        length_normalize=length_normalize,
        loss_impl=loss_impl,
        loss_chunk_size=loss_chunk_size,
    )
    if (reference_chosen_logps is None) != (reference_rejected_logps is None):
        raise ValueError("cached reference logps must provide both chosen and rejected values")
    if reference_chosen_logps is None:
        if reference_model is None:
            raise ValueError("reference_model is required when cached reference logps are absent")
        with torch.no_grad():
            reference_chosen = sequence_logps(
                reference_model,
                batch.chosen_inputs,
                batch.chosen_targets,
                length_normalize=length_normalize,
                loss_impl=loss_impl,
                loss_chunk_size=loss_chunk_size,
            )
            reference_rejected = sequence_logps(
                reference_model,
                batch.rejected_inputs,
                batch.rejected_targets,
                length_normalize=length_normalize,
                loss_impl=loss_impl,
                loss_chunk_size=loss_chunk_size,
            )
    else:
        reference_chosen = torch.as_tensor(
            reference_chosen_logps,
            dtype=policy_chosen.dtype,
            device=policy_chosen.device,
        )
        reference_rejected = torch.as_tensor(
            reference_rejected_logps,
            dtype=policy_rejected.dtype,
            device=policy_rejected.device,
        )
        if (
            reference_chosen.shape != policy_chosen.shape
            or reference_rejected.shape != policy_rejected.shape
        ):
            raise ValueError(
                "cached reference logps must have one chosen/rejected value per preference row"
            )
    return dpo_loss_from_logps(
        policy_chosen,
        policy_rejected,
        reference_chosen,
        reference_rejected,
        beta=beta,
        label_smoothing=label_smoothing,
    )
