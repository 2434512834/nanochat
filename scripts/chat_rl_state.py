"""Import-safe state and diagnostics for the GSM8K policy-gradient run."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from nanochat.chat_protocol import RL_RESUME_VERSION, SFT_RESUME_VERSION
from scripts.chat_sft_core import capture_training_rng, restore_training_rng


ROLLOUT_SEED_MODULUS = 2**31


def stage_provenance(source, binding):
    """Carry only the SFT holdout evidence and intervening chat datasets."""
    from nanochat.chat_protocol import require_training_chat_binding

    state = source.get("sft_resume")
    if isinstance(state, dict) and state.get("config", {}).get("validation_partition"):
        require_training_chat_binding(source, "sft_resume", binding["chat_binding"]["tokenizer_sha256"])
        root = {key: state.get(key) for key in ("format_version", "data_fingerprint")}
        root["config"] = {"validation_partition": state["config"]["validation_partition"]}
        history = []
    else:
        previous = source.get("stage_training", {}).get("rl_provenance")
        if not previous:
            return None
        require_training_chat_binding(source, "stage_training", binding["chat_binding"]["tokenizer_sha256"])
        root, history = previous["sft_resume"], previous["datasets"]
    current = [dict(info, objective=binding["objective"])
               for name, info in binding["inputs"].items() if name != "schedule"]
    return {"sft_resume": root, "datasets": history + current}


def verify_stage_partition(meta, family, expected, dev):
    from nanochat.training_routes.admission import distill_messages, prompt_key, questions as user_keys
    stage = meta["stage_training"]
    allowed = {"dpo": ("dpo", "ipo", "simpo"), "distill": ("response_ce", "logits_kd")}
    proof = stage.get("rl_provenance")
    if (stage.get("objective") not in allowed[family] or not isinstance(proof, dict)
            or not proof.get("datasets")):
        raise ValueError("Missing matching post-training SFT provenance for RL")
    partition = verify_sft_validation_partition(proof, expected)
    questions = {prompt_key(dev[i]["messages"][0]["content"]) for i in range(len(dev))}
    for info in proof["datasets"]:
        digest = hashlib.sha256()
        with Path(info["path"]).open("rb") as stream:
            for line in stream:
                digest.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                messages = row["prompt"] if info["objective"] in allowed["dpo"] else row.get("messages")
                if messages is None:
                    messages = distill_messages(row)
                keys = set(user_keys(messages))
                if not keys or keys & questions:
                    raise ValueError("Unverifiable prompt or GSM8K dev overlap in post-training data")
        if digest.hexdigest() != info["sha256"]:
            raise ValueError("Post-training data fingerprint changed")
    return partition


def partition_view_fingerprint(source_fingerprint: str, partition: dict, view: str) -> str:
    """Bind a logical train/dev view to both source bytes and its index range."""
    if (not isinstance(source_fingerprint, str) or len(source_fingerprint) != 64
            or not isinstance(partition, dict) or view not in ("train", "dev")):
        raise ValueError("RL partition fingerprint needs source bytes, protocol and view")
    payload = json.dumps({"source_fingerprint": source_fingerprint,
                          "partition": partition, "view": view},
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _matching_sft_validation_partition(record: dict, expected: dict) -> dict:
    if (not isinstance(record, dict) or record.get("version") != expected.get("version")
            or record.get("shuffle_seed") != expected.get("shuffle_seed")
            or record.get("holdout_fraction") != expected.get("holdout_fraction")
            or record.get("gsm8k") != expected.get("gsm8k")):
        raise ValueError("SFT checkpoint does not prove the matching GSM8K train/dev holdout")
    return record


def verify_sft_validation_partition(metadata: dict, expected: dict) -> dict:
    """Require a complete SFT v3 source with the matching held-out GSM8K rows."""
    sft_resume = metadata.get("sft_resume") if isinstance(metadata, dict) else None
    if (not isinstance(sft_resume, dict) or sft_resume.get("format_version") != SFT_RESUME_VERSION
            or not isinstance(sft_resume.get("data_fingerprint"), str)
            or not sft_resume["data_fingerprint"].strip()):
        raise ValueError("SFT checkpoint lacks v3 resume data identity for RL dev provenance")
    config = sft_resume.get("config")
    record = config.get("validation_partition") if isinstance(config, dict) else None
    if isinstance(record, dict) and "local_overlap_check" in record:
        audit = record["local_overlap_check"]
        if (not isinstance(audit, dict) or audit.get("method") != "nfkc-whitespace-v1"
                or audit.get("data_fingerprint") != sft_resume["data_fingerprint"]
                or not isinstance(audit.get("rows"), dict) or not audit["rows"].get("train")):
            raise ValueError("Local SFT holdout evidence does not match the training data")
    return _matching_sft_validation_partition(record, expected)


def parse_resume_launch_hint(metadata: object) -> tuple[dict, dict]:
    """Check metadata shape before using unverified launch policy hints."""
    if not isinstance(metadata, dict):
        raise ValueError("RL resume metadata must be a JSON object")
    precision = metadata.get("precision_policy")
    rl_resume = metadata.get("rl_resume")
    if not isinstance(precision, dict) or not isinstance(rl_resume, dict):
        raise ValueError("RL resume precision_policy and rl_resume must be JSON objects")
    return precision, rl_resume


def derive_rollout_seed(base_seed: int, attempt_step: int,
                        example_idx: int, sampling_step: int) -> int:
    """Stable integer-only seed protocol, independent of Python hash details."""
    values = (base_seed, attempt_step, example_idx, sampling_step)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("RL rollout seed inputs must be nonnegative integers")
    return (base_seed + attempt_step * 1_000_003 + example_idx * 9_176
            + sampling_step * 37) % ROLLOUT_SEED_MODULUS


def example_index(rank: int, world_size: int, task_size: int,
                  local_cursor: int, *, fair=False) -> int:
    """Map a checkpointed per-rank cursor to the next logical task example."""
    if (type(rank) is not int or type(world_size) is not int or
            type(task_size) is not int or type(local_cursor) is not int or
            world_size < 1 or task_size < world_size or
            not 0 <= rank < world_size or local_cursor < 0):
        raise ValueError("invalid RL data cursor or distributed task layout")
    if fair:
        return (local_cursor * world_size + rank) % task_size
    local_count = len(range(rank, task_size, world_size))
    return rank + (local_cursor % local_count) * world_size


def update_decision(global_valid_targets: int, global_mixed_reward_groups: int) -> str | None:
    """Return a collective skip reason, or None when every rank must update."""
    if (type(global_valid_targets) is not int or global_valid_targets < 0 or
            type(global_mixed_reward_groups) is not int or global_mixed_reward_groups < 0):
        raise ValueError("RL global update counters must be nonnegative integers")
    if global_valid_targets == 0:
        return "zero_valid_targets"
    if global_mixed_reward_groups == 0:
        return "no_mixed_reward_group"
    return None


def validate_resume_state(state: dict, *, step: int, world_size: int,
                          num_attempts: int, examples_per_rank: int,
                          data_fingerprint: str,
                          eval_data_fingerprint: str,
                          validation_partition: dict) -> bool:
    """Validate an exact-resume boundary under the isolated dev protocol."""
    if not isinstance(state, dict) or state.get("format_version") != RL_RESUME_VERSION:
        raise ValueError("RL checkpoint predates the isolated train/dev protocol and cannot resume exactly")
    if state.get("validation_partition") != validation_partition:
        raise ValueError("RL checkpoint train/dev partition differs from this launch")
    _matching_sft_validation_partition(state.get("source_sft_partition"),
                                       validation_partition)
    attempt = state.get("attempt_step")
    successful = state.get("successful_update_step")
    if (type(attempt) is not int or type(successful) is not int or
            not 0 <= successful <= attempt <= num_attempts or attempt != step or
            state.get("step") != step):
        raise ValueError("RL checkpoint attempt and successful-update counters disagree")
    if state.get("num_attempts") != num_attempts:
        raise ValueError("RL checkpoint attempt budget differs from this launch")
    if state.get("data_fingerprint") != data_fingerprint:
        raise ValueError("RL training data fingerprint differs from checkpoint")
    base_seed = state.get("base_seed")
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("RL checkpoint sampling base seed is invalid")
    rank_states = state.get("rank_states")
    if not isinstance(rank_states, list) or len(rank_states) != world_size:
        raise ValueError("RL checkpoint rank states do not match world size")
    for rank, item in enumerate(rank_states):
        if (not isinstance(item, dict) or item.get("rank") != rank or
                item.get("local_example_cursor") != attempt * examples_per_rank or
                not isinstance(item.get("rng"), dict)):
            raise ValueError(f"RL checkpoint data/RNG state is invalid for rank {rank}")
    if not isinstance(eval_data_fingerprint, str) or not eval_data_fingerprint:
        raise ValueError("RL validation data fingerprint is invalid")
    saved_eval = state.get("eval_data_fingerprint")
    if not isinstance(saved_eval, str) or not saved_eval:
        raise ValueError("RL checkpoint has no validation data fingerprint")
    if saved_eval != eval_data_fingerprint:
        raise ValueError("RL validation data fingerprint differs from checkpoint")
    if state.get("eval_fingerprint_lineage_verified") is not True:
        raise ValueError("RL checkpoint evaluation fingerprint lineage marker must be verified")
    return True


def policy_probe_hash(probes: list[list[int]]) -> str:
    if not probes or any(not probe or any(type(token) is not int for token in probe)
                         for probe in probes):
        raise ValueError("RL fixed-policy probes must contain token IDs")
    payload = json.dumps(probes, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def full_policy_kl(before_logits: torch.Tensor,
                   after_logits: torch.Tensor) -> float:
    """Mean KL(P_before || P_after) over fixed prompt positions and full vocab."""
    if (before_logits.shape != after_logits.shape or before_logits.ndim != 2 or
            before_logits.numel() == 0):
        raise ValueError("RL policy probe logits have incompatible shapes")
    old = before_logits.float()
    new = after_logits.float()
    if not torch.isfinite(old).all() or not torch.isfinite(new).all():
        raise ValueError("RL policy probe logits are non-finite")
    old_logp = F.log_softmax(old, dim=-1)
    new_logp = F.log_softmax(new, dim=-1)
    value = (old_logp.exp() * (old_logp - new_logp)).sum(dim=-1).mean()
    if not torch.isfinite(value):
        raise ValueError("RL policy KL is non-finite")
    return max(0.0, float(value.item()))


def capture_parameter_samples(model, *, max_elements_per_tensor: int = 1024):
    """Clone fixed, bounded samples from embedding, trunk and output parameters."""
    if max_elements_per_tensor < 1:
        raise ValueError("max_elements_per_tensor must be positive")
    named = list(model.named_parameters())
    selected = []
    for prefix in ("transformer.wte.", "transformer.h.", "lm_head."):
        matching = next(((name, param) for name, param in named
                         if name.startswith(prefix) and param.numel()), None)
        if matching is not None:
            name, param = matching
            selected.append((name, param.detach().reshape(-1)[:max_elements_per_tensor]
                             .float().clone()))
    if not selected:
        raise ValueError("RL model has no representative parameters for update probe")
    return selected


def parameter_sample_update_ratio(model, before_samples) -> dict:
    parameters = dict(model.named_parameters())
    before_norm_sq = 0.0
    delta_norm_sq = 0.0
    elements = 0
    for name, before in before_samples:
        after_param = parameters.get(name)
        if after_param is None or after_param.numel() < before.numel():
            raise ValueError(f"RL parameter probe {name} is missing or changed shape")
        after = after_param.detach().reshape(-1)[:before.numel()].float()
        before_norm_sq += float(torch.sum(before.double().square()).item())
        delta_norm_sq += float(torch.sum((after.double() - before.double()).square()).item())
        elements += before.numel()
    ratio = math.sqrt(delta_norm_sq) / max(math.sqrt(before_norm_sq), 1e-12)
    if not math.isfinite(ratio):
        raise ValueError("RL parameter update ratio is non-finite")
    return {"sampled_parameter_update_ratio": ratio,
            "sampled_parameter_elements": elements,
            "sampled_parameter_names": [name for name, _ in before_samples]}


@contextmanager
def policy_probe_mode(model, device):
    """Run a read-only probe without changing the next training forward."""
    modes = [(module, module.training) for module in model.modules()]
    rng = capture_training_rng(device)
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        # model.train() would overwrite intentionally different child modes.
        for module, training in modes:
            module.training = training
        restore_training_rng(rng, device)


def capture_policy_logits(model, probes: list[list[int]], device) -> torch.Tensor:
    """Evaluate only the last position of each fixed prefix; preserve RNG/mode."""
    outputs = []
    with policy_probe_mode(model, device):
        for tokens in probes:
            ids = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
            outputs.append(model(ids, logits_mode="last")[0, -1].float().detach())
    return torch.stack(outputs)
