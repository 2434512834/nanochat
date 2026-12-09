"""Step-supervision data and objectives for the Instruction SFT loop."""

import random
from dataclasses import dataclass
from functools import lru_cache

import torch

from nanochat.fingerprints import canonical_json_sha256, stable_file_snapshot
from nanochat.post_training.process_reward import (
    audit_process_examples,
    normalize_process_lines,
    process_binary_loss,
)
from tasks.prm.prm_eval import process_reward_metrics

PROCESS_SFT_PROTOCOL = "nanochat.sft.thinking_step_prefix.v1"
PROCESS_SFT_STATE = "sft_process_state"


@dataclass(frozen=True)
class LabeledProcessPrefix:
    tokens: tuple[int, ...]
    label: float


@dataclass(frozen=True)
class ProcessSFTData:
    steps: tuple[LabeledProcessPrefix, ...]
    split_keys: frozenset
    identity: dict
    audit: dict


def _split_keys(messages, problem_id):
    keys = {("messages", canonical_json_sha256(messages, ensure_ascii=False))}
    if problem_id:
        keys.add(("problem", problem_id))
    # A system instruction can change with the CoT format. Preserve an exact
    # match of the user's question for single-turn prompts.
    if messages and messages[-1]["role"] == "user" and all(
        message["role"] == "system" for message in messages[:-1]
    ):
        prompt = " ".join(messages[-1]["content"].casefold().split())
        keys.add(("user", prompt))
    return keys


def load_process_sft_data(path, tokenizer, *, max_seq_len, require_both_classes=False):
    source, identity = stable_file_snapshot(path)
    examples, unverifiable = normalize_process_lines(
        source.decode("utf-8-sig").split("\n"), path=path, reasoning_steps=True,
    )
    audit = audit_process_examples(examples)
    audit["unverifiable_steps"] = unverifiable
    if require_both_classes and not (audit["positive_examples"] and audit["negative_examples"]):
        raise ValueError(f"{path}: joint SFT requires positive and negative process labels")

    steps = []
    seen = {}
    split_keys = set()
    for item in examples:
        messages = item["messages"]
        prompt_key = canonical_json_sha256(messages, ensure_ascii=False)
        duplicate_key = (prompt_key, item["response"])
        label = item["label"]
        if duplicate_key in seen:
            reason = "conflicting labels" if seen[duplicate_key] != label else "duplicate labeled prefix"
            raise ValueError(f"{path}: {item['id']}: {reason}")
        seen[duplicate_key] = label
        split_keys.update(_split_keys(messages, item.get("problem_id")))
        tokens = tokenizer.render_for_completion(
            {"messages": messages}, assistant_prefill_mode="thinking",
        )
        tokens = tuple(tokens) + tuple(tokenizer.encode_ordinary(item["response"]))
        if len(tokens) > max_seq_len:
            raise ValueError(
                f"{path}: {item['id']}: process prefix has {len(tokens)} tokens, "
                f"exceeding max_seq_len={max_seq_len}"
            )
        steps.append(LabeledProcessPrefix(tokens, label))
    return ProcessSFTData(tuple(steps), frozenset(split_keys), identity, audit)


def _sft_dataset_keys(dataset):
    keys = set()
    visited = set()
    for task in getattr(dataset, "tasks", (dataset,)):
        if id(task) in visited:
            continue
        visited.add(id(task))
        for index in range(len(task)):
            row = task[index]
            messages = row["messages"]
            keys.update(_split_keys(messages[:-1], row.get("sft_options", {}).get("problem_id")))
    return keys


def require_disjoint_joint_splits(sft_train, sft_val, process_train, process_val):
    train_keys = _sft_dataset_keys(sft_train) | process_train.split_keys
    val_keys = _sft_dataset_keys(sft_val) | process_val.split_keys
    overlap = train_keys & val_keys
    if overlap:
        raise ValueError(f"joint SFT train/validation leakage: {len(overlap)} shared prompt or problem keys")


class ProcessStepSampler:
    def __init__(self, data, *, seed):
        self.steps = data.steps
        self.seed = seed

    @lru_cache(maxsize=4)
    def _permutation(self, epoch):
        order = list(range(len(self.steps)))
        random.Random(f"sft-process:{self.seed}:{epoch}").shuffle(order)
        return order

    def batch(self, cursor, size):
        rows = []
        for draw in range(cursor, cursor + size):
            epoch, position = divmod(draw, len(self.steps))
            rows.append(self.steps[self._permutation(epoch)[position]])
        return rows


def _process_tensors(rows, *, sequence_len, pad_token_id, device, dtype):
    positions = [len(row.tokens) - 1 for row in rows]
    padded = [row.tokens + (pad_token_id,) * (sequence_len - len(row.tokens)) for row in rows]
    inputs = torch.tensor(padded, dtype=dtype, device=device)
    positions = torch.tensor(positions, dtype=torch.long, device=device)
    labels = torch.tensor([row.label for row in rows], dtype=torch.float32, device=device)
    return inputs, positions, labels


def joint_sft_loss_sums(model, head, inputs, targets, steps, *, pad_token_id, pos_weight, **loss_options):
    """Return independent CE and BCE numerators from one GPT trunk forward."""
    process_inputs, positions, labels = _process_tensors(
        steps, sequence_len=inputs.shape[1], pad_token_id=pad_token_id,
        device=inputs.device, dtype=inputs.dtype,
    )
    mixed_inputs = torch.cat((inputs, process_inputs))
    ignored = targets.new_full(process_inputs.shape, -1)
    mixed_targets = torch.cat((targets, ignored))
    token_weights = loss_options.pop("token_weights", None)
    if token_weights is not None:
        token_weights = torch.cat((token_weights, token_weights.new_ones(process_inputs.shape)))
    token_sum, states = model(
        mixed_inputs, mixed_targets, trailing_hidden_positions=positions,
        loss_reduction="sum", token_weights=token_weights, **loss_options,
    )
    logits = head(states.float()).squeeze(-1)
    process_sum = process_binary_loss(logits, labels, pos_weight=pos_weight, reduction="sum")
    return token_sum, process_sum, (logits.detach() >= 0) == (labels >= 0.5)


@torch.no_grad()
def evaluate_sft_process(model, head, data, *, batch_size, pad_token_id, pos_weight):
    probabilities, labels = [], []
    loss_sum = 0.0
    for start in range(0, len(data.steps), batch_size):
        rows = data.steps[start:start + batch_size]
        inputs, positions, targets = _process_tensors(
            rows, sequence_len=max(len(row.tokens) for row in rows), pad_token_id=pad_token_id,
            device=model.get_device(), dtype=torch.long,
        )
        hidden = model.hidden_states(inputs)
        logits = head(hidden[torch.arange(len(rows), device=inputs.device), positions].float()).squeeze(-1)
        loss_sum += process_binary_loss(logits, targets, pos_weight=pos_weight, reduction="sum").item()
        probabilities.extend(logits.sigmoid().tolist())
        labels.extend(targets.tolist())
    metrics = process_reward_metrics(probabilities, labels)
    ranking = metrics["ranking"]
    precision, recall = ranking["precision"], ranking["recall"]
    if precision is None or recall is None:
        ranking["f1"] = None
    else:
        ranking["f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics["loss"] = loss_sum / len(labels)
    metrics["accuracy"] = sum((p >= 0.5) == (y >= 0.5) for p, y in zip(probabilities, labels)) / len(labels)
    metrics["unverifiable_steps"] = data.audit["unverifiable_steps"]
    return metrics


def add_process_head_group(optimizer, head, *, lr):
    params = list(head.parameters())
    existing = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    if any(id(parameter) in existing for parameter in params):
        raise ValueError("process head parameters are already in the SFT optimizer")
    optimizer.add_param_group({
        "params": params, "kind": "adamw", "lr": lr, "initial_lr": lr,
        "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0, "sft_process_head": True,
    })


def gpt_optimizer_warm_start(state):
    """Strip a source joint checkpoint down to its original GPT optimizer groups."""
    if PROCESS_SFT_STATE not in state:
        return state
    groups = state["param_groups"]
    if not groups or groups[-1].get("sft_process_head") is not True:
        raise ValueError("joint SFT optimizer checkpoint has no final process head group")
    head_ids = set(groups[-1]["params"])
    return {
        "param_groups": groups[:-1],
        "state": {key: value for key, value in state["state"].items() if key not in head_ids},
    }


def capture_process_sft_state(head, *, cursor, step, device, scaler):
    return {
        "protocol": PROCESS_SFT_PROTOCOL,
        "head": head.state_dict(),
        "cursor": cursor,
        "step": step,
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "scaler": None if scaler is None else scaler.state_dict(),
    }


def restore_process_sft_state(state, head, *, cursor, step, device, scaler):
    expected = {"protocol", "head", "cursor", "step", "python_rng", "torch_rng", "cuda_rng", "scaler"}
    if not isinstance(state, dict) or set(state) != expected or state["protocol"] != PROCESS_SFT_PROTOCOL:
        raise ValueError("exact joint SFT resume requires matching authenticated process head and sampler state")
    if state["cursor"] != cursor or state["step"] != step:
        raise ValueError("joint SFT checkpoint process cursor or optimizer step differs from SFT progress")
    if (scaler is None) != (state["scaler"] is None):
        raise ValueError("joint SFT checkpoint GradScaler state does not match the runtime precision")
    if (device.type == "cuda") != (state["cuda_rng"] is not None):
        raise ValueError("joint SFT checkpoint CUDA RNG state does not match the runtime device")
    head.load_state_dict(state["head"], strict=True)
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device=device)
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
