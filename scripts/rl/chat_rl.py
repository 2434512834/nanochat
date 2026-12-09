"""
RLVR on answer-verifiable tasks with one-pass group-relative REINFORCE.

1) --kl-coef optionally adds a reference-model KL penalty, and --adaptive-kl
   can adjust it toward a target sampled KL.
2) Every sampled rollout is consumed exactly once before one optimizer update.
   No PPO epoch or clipping option is exposed because those operations require
   a different update/resume contract.
3) Advantages are group-relative. Rewards can optionally be centered/z-scored
   before advantage and critic targets.

1 GPU:
python -m scripts.rl.chat_rl

8 GPUs:
torchrun --standalone --nproc_per_node=8 -m scripts.rl.chat_rl -- --run=default
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from functools import lru_cache

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import random
import sys

import torch
import torch.distributed as dist
import wandb

from nanochat.runtime.checkpoint_identity import PARENT_CHECKPOINT_KEY
from nanochat.runtime.checkpoint_manager import (
    CHECKPOINT_SHA256_KEY,
    RESOLVED_BEST_VERSION_KEY,
    RESOLVED_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    checkpoint_family_directory,
    load_model,
    load_optimizer_state,
    parse_checkpoint_step,
    preflight_training_checkpoint_dir,
    require_latest_resume_checkpoint,
    resolve_training_output_model_tag,
    restore_optimizer_state,
    save_checkpoint,
)
from nanochat.runtime.checkpoint_metadata import (
    serialize_gpt_config,
    validate_model_config_compatibility,
)
from nanochat.common import (
    COMPUTE_DTYPE,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    print0,
    safe_torch_load,
)
from nanochat.data_quality.data_integrity import (
    local_data_content_identity,
    validate_local_data_content_identity,
)
from chat.engine import Engine
from nanochat.fingerprints import sha256_file
from nanochat.model.flash_attention import resolve_attention_backend
from nanochat.model.gpt_optimizer import (
    adamw_decay_overrides, add_adamw_decay_arguments,
    build_adamw_optimizer, build_muon_optimizer, inherit_adamw_decay_overrides,
)
from nanochat.runtime.training_runtime import (
    HARDWARE_PRESETS,
    apply_post_training_hardware_defaults,
    apply_post_training_optimizer_defaults,
)
from nanochat.data_quality.multidomain import (
    PROCESS_REWARD_MODES,
    require_held_out_split,
    reward_for_verification,
)
from nanochat.model.optimizer_config import resolve_muon_compile, resolve_optimizer_selection
from nanochat.runtime.paths import get_base_dir
from nanochat.post_training.reasoning import (
    decode_rollout_completion,
    extract_final_answer,
    reasoning_reward,
    rollout_assistant_prefill_mode,
    with_reasoning_instruction,
)
from nanochat.post_training.reward_model import load_reward_model_checkpoint
from nanochat.post_training.process_reward import (
    load_process_reward_model_checkpoint,
    process_reward_contributions,
    process_step_token_credits,
    score_process_completion,
)
from nanochat.fingerprints import sha256_file
from nanochat.runtime.checkpoint_manager import validate_tokenizer_fingerprint
from tasks.reward_model_eval import RewardOveroptimizationMonitor, reward_overoptimization_report
from nanochat.post_training.rl_context import validate_rollout_context
from nanochat.post_training.rl_objective import (
    adaptive_kl_update,
    add_process_token_credits,
    build_rl_generation_sampling_contract,
    has_effective_policy_signal,
    kl_regularized_advantages,
    normalize_group_advantages,
    normalize_rewards,
    returns_and_advantages_from_values,
    token_level_approximate_kl,
    token_level_policy_gradient_sum,
    update_best_pass1_state,
    validate_reward_model_weight,
    value_loss,
)
from nanochat.post_training.rollout_buffer import RolloutBatch, RolloutBuffer
from nanochat.runtime.schedules import apply_lr_multiplier, warmup_decay_multiplier
from nanochat.runtime.training_contract import build_training_contract, validate_training_contract
from nanochat.runtime.training_random_state import (
    TRAINING_RANDOM_STATE_KEY,
    capture_training_random_state,
    restore_training_random_state,
)
from nanochat.runtime.training_profile import JsonlProfileWriter, resolve_profile_path
from nanochat.runtime.training_runtime import (
    GRADIENT_SYNC_MODES,
    average_gradients,
    host_to_device_tensor,
    clip_grad_norm_and_check_,
    nonfinite_grad_flag,
    require_mapping,
    require_matching,
    require_resume_cursor,
)
from nanochat.runtime.training_stability import all_ranks_nonfinite
from nanochat.runtime.training_validation import (
    require_positive_int,
    validate_finite_nonnegative_fields,
    validate_learning_rates,
)
from nanochat.model.value_head import ValueHead
from tasks.rl.policy_eval import evaluate_policy as evaluate_rl_policy
from tasks.rl.verifier_acceptance import load_verifier_acceptance, verifier_acceptance_binding
from tasks.multidomain import MultiDomainTask

RL_METHOD = "rlvr_reinforce_v1"
RL_PROFILE_SCHEMA = "nanochat.rlvr_experiment_profile.v2"
RL_POLICY_OPTIMIZER_SCHEMA = "nanochat.rl_policy_optimizer.v1"
RL_SAMPLER_SCHEMA = "nanochat.rl_global_epoch_permutation.v3"
RL_COUNTER_SCHEMA = "nanochat.rl_training_counters.v2"
RL_VALUE_HEAD_SCHEMA = "nanochat.rl_value_head_checkpoint.v2"


def canonical_sha256(value):
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def save_torch_sidecar_atomic(directory, stem, payload):
    """Serialize, hash, and atomically publish one content-addressed sidecar."""
    os.makedirs(directory, exist_ok=True)
    tmp_path = os.path.join(directory, f".{stem}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        digest = sha256_file(tmp_path)
        filename = f"{stem}_{digest[:16]}.pt"
        final_path = os.path.join(directory, filename)
        os.replace(tmp_path, final_path)
        return {
            "rank": payload["rank"],
            "filename": filename,
            "sha256": digest,
            "bytes": os.path.getsize(final_path),
        }
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def load_torch_sidecar_verified(
    directory,
    descriptor,
    *,
    expected_metadata,
    device,
):
    """Authenticate a sidecar descriptor and its embedded checkpoint identity."""
    if not isinstance(descriptor, dict):
        raise ValueError("RL critic sidecar descriptor must be an object")
    filename = descriptor.get("filename")
    if not isinstance(filename, str) or not filename or filename != os.path.basename(filename):
        raise ValueError("RL critic sidecar filename is unsafe")
    path = os.path.join(directory, filename)
    if not os.path.isfile(path):
        raise ValueError(f"RL resume with critic requires {path}")
    expected_bytes = descriptor.get("bytes")
    if (
        isinstance(expected_bytes, bool)
        or not isinstance(expected_bytes, int)
        or expected_bytes < 1
        or os.path.getsize(path) != expected_bytes
    ):
        raise ValueError("RL resume critic sidecar size differs from metadata")
    expected_sha256 = descriptor.get("sha256")
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or sha256_file(path) != expected_sha256
    ):
        raise ValueError("RL resume critic sidecar hash differs from metadata")
    payload = safe_torch_load(path, map_location=device)
    if not isinstance(payload, dict):
        raise ValueError("RL resume critic sidecar must contain an object")
    for field, expected in expected_metadata.items():
        if payload.get(field) != expected:
            raise ValueError(
                "RL resume critic sidecar metadata mismatch: "
                f"{field}={payload.get(field)!r}, expected={expected!r}"
            )
    return payload


# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="RLVR on answer-verifiable tasks")
# Logging
parser.add_argument(
    "--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)"
)
parser.add_argument(
    "--profile-jsonl",
    type=str,
    default="auto",
    help="JSONL experiment record path; 'auto' writes under NANOCHAT_BASE_DIR/profiles",
)
parser.add_argument(
    "--profile-every",
    type=int,
    default=1,
    help="record every N updates; zero disables periodic update records",
)
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument(
    "--hardware-preset",
    default="off",
    choices=HARDWARE_PRESETS,
    help="explicit GPU optimization preset; auto detects supported CUDA devices by name",
)
parser.add_argument(
    "--gradient-sync",
    choices=GRADIENT_SYNC_MODES,
    default="per_param",
    help="replicated gradient averaging policy before clipping",
)
parser.add_argument(
    "--gradient-sync-bucket-mb",
    type=float,
    default=25.0,
    help="bucket size for --gradient-sync=bucketed",
)
parser.add_argument(
    "--pinned-host-transfer",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="stage CPU-built rollout tensors in pinned memory before CUDA transfer",
)
parser.add_argument("--seed", type=int, default=42, help="global training and rollout seed")
# Model loading
parser.add_argument(
    "--model-source",
    type=str,
    default="sft",
    choices=["sft", "dpo", "rl"],
    help="policy checkpoint family to optimize",
)
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument(
    "--model-step",
    type=parse_checkpoint_step,
    default=None,
    help="model step to load from (or 'best')",
)
parser.add_argument(
    "--output-model-tag",
    type=str,
    default=None,
    help="output RL tag; cross-family runs reuse the source tag, same-family new runs derive a distinct continuation tag, and resume must match the source tag",
)
# Task
parser.add_argument(
    "--task",
    type=str,
    default="multidomain",
    choices=["multidomain"],
    help="answer-verifiable rollout task",
)
parser.add_argument("--task-train", type=str, default="", help="multidomain JSONL or RL Parquet train set")
parser.add_argument("--task-val", type=str, default="", help="multidomain JSONL or RL Parquet validation set")
# Training horizon
parser.add_argument(
    "--num-epochs", type=int, default=1, help="number of epochs over the training task"
)
# Batch sizes / sampling
parser.add_argument(
    "--device-batch-size", type=int, default=8, help="max batch size per forward pass"
)
parser.add_argument(
    "--examples-per-step",
    type=int,
    default=16,
    help="total examples per optimization step across all ranks",
)
parser.add_argument(
    "--num-samples", type=int, default=16, help="number of samples per example/question"
)
# Generation
parser.add_argument(
    "--max-new-tokens", type=int, default=256, help="max tokens to generate per sample"
)
parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
parser.add_argument(
    "--top-k",
    type=int,
    default=0,
    help="training rollout top-k; exact on-policy training requires 0",
)
parser.add_argument(
    "--reasoning-mode",
    action="store_true",
    help="experimental tagged-output format; this does not establish improved reasoning",
)
parser.add_argument(
    "--inject-reasoning-instruction",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="inject nanochat's generic reasoning system prompt during rollouts",
)
parser.add_argument(
    "--reasoning-format-bonus",
    type=float,
    default=0.1,
    help="experimental format-only bonus for a valid tagged trace, not a reasoning-quality reward",
)
parser.add_argument(
    "--reasoning-max-chars",
    type=int,
    default=0,
    help="soft maximum scratch-work characters (0 disables)",
)
parser.add_argument(
    "--reasoning-overlong-penalty",
    type=float,
    default=0.05,
    help="maximum penalty beyond --reasoning-max-chars",
)
parser.add_argument(
    "--process-reward-weight",
    type=float,
    default=0.2,
    help="bounded process-verifier reward weight",
)
parser.add_argument(
    "--process-reward-mode",
    choices=sorted(PROCESS_REWARD_MODES),
    default="correct_only",
    help="correct_only is the safe default; dense also requires --verifier-acceptance-report",
)
parser.add_argument(
    "--verifier-acceptance-report",
    default="",
    help="audited nanochat.verifier_acceptance.v2 JSON required before enabling dense process reward",
)
parser.add_argument(
    "--reward-source",
    choices=["verifier", "reward_model", "hybrid"],
    default="verifier",
    help="rollout reward source; hybrid adds verifier reward and weighted RM score",
)
parser.add_argument(
    "--process-step-prompt", action="store_true",
    help="request explicit step blocks for either A/B arm",
)
parser.add_argument(
    "--process-reward-model-checkpoint", default="",
    help="frozen step-level PRM used as a verifier reward bonus",
)
parser.add_argument("--prm-weight", type=float, default=None, help="frozen PRM mixing weight")
parser.add_argument(
    "--prm-credit-assignment", choices=("trajectory", "step"), default="trajectory",
    help="apply the PRM mean to the whole trajectory or each step score to its sampled tokens",
)
parser.add_argument(
    "--prm-reference-mean", type=float, default=None,
    help="mean PRM score measured on frozen development rollouts",
)
parser.add_argument(
    "--reward-model-checkpoint",
    default="",
    help="nanochat reward model checkpoint used by --reward-source reward_model|hybrid",
)
parser.add_argument(
    "--reward-model-weight",
    type=float,
    default=1.0,
    help="positive multiplier for RM scores in reward_model/hybrid modes",
)
parser.add_argument(
    "--reward-model-center",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "center RM scores within each prompt group before mixing; group-relative "
        "actor advantages are invariant, so this only changes unnormalized critic targets"
    ),
)
parser.add_argument(
    "--reward-overoptimization-window",
    type=int,
    default=8,
    help="rollout updates used by RM overoptimization trend detection",
)
parser.add_argument(
    "--reward-overoptimization-reward-gain-warn",
    type=float,
    default=0.2,
    help="raw RM reward gain that enables overoptimization warnings",
)
parser.add_argument(
    "--reward-overoptimization-quality-drop-warn",
    type=float,
    default=0.05,
    help="independent quality drop that enables overoptimization warnings",
)
parser.add_argument(
    "--reward-overoptimization-length-increase-warn",
    type=float,
    default=0.5,
    help="relative completion-length increase warning threshold when RM reward rises",
)
parser.add_argument(
    "--fail-on-reward-overoptimization",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="stop RL when the RM overoptimization trend gate recommends stopping",
)
parser.add_argument(
    "--dynamic-sampling-retries", type=int, default=0,
    help="experimental extra groups per rollout slot after tied rewards; 0 disables",
)
parser.add_argument(
    "--max-consecutive-zero-signal-batches",
    type=int,
    default=100,
    help="fail after this many consecutive rollout batches with no policy-gradient signal",
)
# Optimization
parser.add_argument(
    "--embedding-lr", type=float, default=0.2, help="learning rate for embedding parameters (Adam)"
)
parser.add_argument(
    "--unembedding-lr",
    type=float,
    default=0.004,
    help="learning rate for unembedding parameters (Adam)",
)
parser.add_argument(
    "--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)"
)
parser.add_argument(
    "--optimizer-impl",
    choices=["muon", "adamw"],
    default=None,
    help="full-parameter policy optimizer; default inherits the policy checkpoint",
)
parser.add_argument(
    "--adamw-lr",
    type=float,
    default=None,
    help="global policy AdamW LR; required or inherited when --optimizer-impl=adamw",
)
add_adamw_decay_arguments(parser)
parser.add_argument(
    "--adamw-fused",
    choices=["off", "on", "auto"],
    default=None,
    help="standard policy AdamW fused CUDA policy; default inherits AdamW sources, otherwise off",
)
parser.add_argument(
    "--weight-decay", type=float, default=0.0, help="weight decay for all policy parameter groups"
)
parser.add_argument(
    "--compile-optimizer", action=argparse.BooleanOptionalAction, default=None,
    help="compile Muon optimizer updates; default is off for new runs",
)
parser.add_argument(
    "--init-lr-frac", type=float, default=0.05, help="initial LR as fraction of base LR"
)
parser.add_argument(
    "--warmup-frac",
    type=float,
    default=0.05,
    help="fraction of training steps used to warm up from init-lr-frac to base LR",
)
parser.add_argument(
    "--final-lr-frac", type=float, default=0.0, help="final LR as fraction of base LR"
)
parser.add_argument(
    "--grad-clip-norm",
    type=float,
    default=1.0,
    help="clip global grad norm before optimizer step (0 = disabled)",
)
parser.add_argument(
    "--activation-checkpointing",
    action="store_true",
    help="checkpoint each policy Transformer block during training",
)
parser.add_argument(
    "--loss-impl",
    type=str,
    default="valid_only",
    choices=["valid_only", "chunked_valid_only"],
    help="token NLL implementation; chunked_valid_only filters ignored tokens and recomputes bounded LM-head+CE chunks",
)
parser.add_argument(
    "--loss-chunk-size", type=int, default=1024, help="maximum valid token rows projected per chunk"
)
parser.add_argument(
    "--kl-coef",
    type=float,
    default=0.0,
    help="optional token-level KL penalty coefficient to a frozen reference model",
)
parser.add_argument(
    "--adaptive-kl",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="adapt KL coefficient toward --target-kl after each update",
)
parser.add_argument(
    "--target-kl", type=float, default=0.01, help="target sampled token KL for --adaptive-kl"
)
parser.add_argument(
    "--kl-horizon",
    type=int,
    default=1000,
    help="larger values make --adaptive-kl change more slowly",
)
parser.add_argument(
    "--min-kl-coef", type=float, default=0.0, help="minimum KL coefficient for --adaptive-kl"
)
parser.add_argument(
    "--max-kl-coef", type=float, default=10.0, help="maximum KL coefficient for --adaptive-kl"
)
parser.add_argument(
    "--advantage-normalization",
    choices=["center", "zscore"],
    default="center",
    help="group-relative reward normalization before policy loss",
)
parser.add_argument(
    "--reward-normalization",
    choices=["none", "center", "zscore"],
    default="none",
    help="normalize mixed rewards before advantage/critic targets",
)
parser.add_argument(
    "--rollout-minibatch-size",
    type=int,
    default=0,
    help="sequence minibatch size for the one-pass rollout update; 0 uses --device-batch-size",
)
parser.add_argument(
    "--value-loss-coef",
    type=float,
    default=0.0,
    help="critic value loss coefficient; 0 disables critic training",
)
parser.add_argument(
    "--value-lr", type=float, default=0.004, help="AdamW learning rate for the critic value head"
)
parser.add_argument(
    "--reference-model-source",
    type=str,
    default="sft",
    choices=["base", "mid", "sft", "dpo", "rl"],
    help="checkpoint family used as KL reference when --kl-coef > 0",
)
parser.add_argument(
    "--reference-model-tag",
    type=str,
    default=None,
    help="model tag for KL reference; default resolves from policy lineage when possible",
)
parser.add_argument(
    "--reference-model-step",
    type=parse_checkpoint_step,
    default=None,
    help="checkpoint step for KL reference; default resolves from policy lineage when possible",
)
# Evaluation / checkpointing
parser.add_argument("--eval-every", type=int, default=60, help="evaluate pass@k every N steps")
parser.add_argument(
    "--eval-examples", type=int, default=400, help="number of examples for pass@k evaluation"
)
parser.add_argument(
    "--eval-temperature",
    type=float,
    default=None,
    help="evaluation sampling temperature; default inherits --temperature",
)
parser.add_argument(
    "--eval-top-k", type=int, default=None, help="evaluation top-k; default inherits --top-k"
)
parser.add_argument(
    "--eval-num-samples",
    type=int,
    default=None,
    help=(
        "samples per evaluation problem; default inherits --num-samples, "
        "while --device-batch-size fixes deterministic sampling chunks"
    ),
)
parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")
parser.add_argument(
    "--resume",
    action="store_true",
    help="resume loop/optimizer state from --model-source=rl --model-step",
)
def summarize_sampling_logprob_audit(diff_sum, diff_max, nonfinite, token_count, *, ddp):
    if ddp:
        dist.all_reduce(diff_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(diff_max, op=dist.ReduceOp.MAX)
        dist.all_reduce(nonfinite, op=dist.ReduceOp.SUM)
    nonfinite_count = int(nonfinite.item())
    return {
        "sampling_logprob_max_abs_diff": None if nonfinite_count else diff_max.item(),
        "sampling_logprob_mean_abs_diff": None if nonfinite_count else diff_sum.item() / token_count,
        "sampling_logprob_count": token_count,
        "sampling_logprob_nonfinite_count": nonfinite_count,
    }


def main(resources):
    args = parser.parse_args()
    cli_flags = {token.split("=", 1)[0] for token in sys.argv[1:] if token.startswith("--")}
    provisional_device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    hardware_defaults = apply_post_training_hardware_defaults(
        args,
        cli_flags=cli_flags,
        device_type=provisional_device_type,
        supports_pinned_transfer=True,
    )
    if args.eval_temperature is None:
        args.eval_temperature = args.temperature
    if args.eval_top_k is None:
        args.eval_top_k = args.top_k
    if args.eval_num_samples is None:
        args.eval_num_samples = args.num_samples
    user_config = vars(args).copy()
    user_config["rl_method"] = RL_METHOD
    user_config["hardware_preset_requested"] = hardware_defaults.requested
    user_config["hardware_preset_resolved"] = hardware_defaults.resolved
    user_config["hardware_preset_applied_defaults"] = hardware_defaults.applied
    # -----------------------------------------------------------------------------


    def stable_seed(*values):
        payload = ":".join(map(str, values)).encode("utf-8")
        return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little") & 0x7FFFFFFF


    def validate_args():
        def require(condition, message):
            if not condition:
                parser.error(message)

        require(args.num_epochs > 0, "--num-epochs must be positive")
        require(args.device_batch_size > 0, "--device-batch-size must be positive")
        require(args.examples_per_step > 0, "--examples-per-step must be positive")
        require(0 <= args.dynamic_sampling_retries <= 32, "--dynamic-sampling-retries must be in [0, 32]")
        require(
            not args.dynamic_sampling_retries or args.num_samples > 1,
            "dynamic sampling requires more than one sample per group",
        )
        require(
            args.num_samples >= 2,
            "--num-samples must be at least 2; one sample always has zero group-relative advantage",
        )
        require(args.profile_every >= 0, "--profile-every must be non-negative")
        require(args.max_new_tokens > 0, "--max-new-tokens must be positive")
        require(
            math.isfinite(args.temperature) and args.temperature >= 0.0,
            "--temperature must be finite and non-negative",
        )
        require(args.top_k >= 0, "--top-k must be non-negative")
        require(
            args.top_k == 0,
            "on-policy RL requires --top-k=0; truncated sampling needs importance correction",
        )
        require(
            args.temperature == 1.0,
            "on-policy RL requires --temperature=1.0; tempered sampling needs importance correction",
        )
        nonnegative_fields = (
            ("--reasoning-format-bonus", args.reasoning_format_bonus),
            ("--reasoning-overlong-penalty", args.reasoning_overlong_penalty),
            ("--weight-decay", args.weight_decay),
            ("--init-lr-frac", args.init_lr_frac),
            ("--final-lr-frac", args.final_lr_frac),
            ("--grad-clip-norm", args.grad_clip_norm),
            ("--kl-coef", args.kl_coef),
        )
        learning_rates = (
            ("--embedding-lr", args.embedding_lr),
            ("--unembedding-lr", args.unembedding_lr),
            ("--matrix-lr", args.matrix_lr),
        )
        try:
            validate_finite_nonnegative_fields(nonnegative_fields)
            validate_learning_rates(learning_rates)
        except ValueError as exc:
            parser.error(str(exc))
        if args.adamw_lr is not None and (not math.isfinite(args.adamw_lr) or args.adamw_lr <= 0.0):
            parser.error("--adamw-lr must be positive and finite")
        if args.optimizer_impl == "muon" and args.adamw_lr is not None:
            parser.error("--adamw-lr is only valid with --optimizer-impl=adamw")
        if args.optimizer_impl == "muon" and args.adamw_fused not in {None, "off"}:
            parser.error("--adamw-fused is only valid with --optimizer-impl=adamw")
        require(args.reasoning_max_chars >= 0, "--reasoning-max-chars must be non-negative")
        require(
            args.max_consecutive_zero_signal_batches > 0,
            "--max-consecutive-zero-signal-batches must be positive",
        )
        require(
            math.isfinite(args.process_reward_weight) and 0.0 <= args.process_reward_weight <= 1.0,
            "--process-reward-weight must be in [0, 1]",
        )
        require(
            args.process_reward_mode in PROCESS_REWARD_MODES, "--process-reward-mode is unsupported"
        )
        require(
            args.reward_source in {"verifier", "reward_model", "hybrid"},
            "--reward-source is unsupported",
        )
        require(
            args.reward_source == "verifier" or args.reward_model_checkpoint,
            "--reward-model-checkpoint is required for this --reward-source",
        )
        try:
            validate_reward_model_weight(args.reward_source, args.reward_model_weight)
        except ValueError as exc:
            parser.error(f"--reward-model-weight: {exc}")
        require(
            args.reward_overoptimization_window >= 2,
            "--reward-overoptimization-window must be at least 2",
        )
        require(
            math.isfinite(args.reward_overoptimization_reward_gain_warn)
            and args.reward_overoptimization_reward_gain_warn >= 0.0,
            "--reward-overoptimization-reward-gain-warn must be finite and non-negative",
        )
        require(
            math.isfinite(args.reward_overoptimization_quality_drop_warn)
            and args.reward_overoptimization_quality_drop_warn >= 0.0,
            "--reward-overoptimization-quality-drop-warn must be finite and non-negative",
        )
        require(
            math.isfinite(args.reward_overoptimization_length_increase_warn)
            and args.reward_overoptimization_length_increase_warn >= 0.0,
            "--reward-overoptimization-length-increase-warn must be finite and non-negative",
        )
        require(
            math.isfinite(args.warmup_frac) and 0.0 <= args.warmup_frac < 1.0,
            "--warmup-frac must be in [0, 1)",
        )
        require(
            args.reward_normalization in {"none", "center", "zscore"},
            "--reward-normalization is unsupported",
        )
        require(
            math.isfinite(args.target_kl) and args.target_kl > 0.0,
            "--target-kl must be finite and positive",
        )
        require(args.kl_horizon > 0, "--kl-horizon must be positive")
        require(
            math.isfinite(args.min_kl_coef) and args.min_kl_coef >= 0.0,
            "--min-kl-coef must be finite and non-negative",
        )
        require(
            math.isfinite(args.max_kl_coef) and args.max_kl_coef >= args.min_kl_coef,
            "--max-kl-coef must be finite and >= --min-kl-coef",
        )
        require(not args.adaptive_kl or args.kl_coef > 0.0, "--adaptive-kl requires --kl-coef > 0")
        require(args.rollout_minibatch_size >= 0, "--rollout-minibatch-size must be non-negative")
        require(
            math.isfinite(args.value_loss_coef) and args.value_loss_coef >= 0.0,
            "--value-loss-coef must be finite and non-negative",
        )
        require(
            math.isfinite(args.value_lr) and args.value_lr > 0.0,
            "--value-lr must be finite and positive",
        )
        try:
            require_positive_int(args.loss_chunk_size, "--loss-chunk-size")
        except ValueError as exc:
            parser.error(str(exc))
        require(args.eval_every > 0, "--eval-every must be positive")
        require(args.eval_examples > 0, "--eval-examples must be positive")
        require(
            math.isfinite(args.eval_temperature) and args.eval_temperature >= 0.0,
            "--eval-temperature must be finite and non-negative",
        )
        require(args.eval_top_k >= 0, "--eval-top-k must be non-negative")
        require(args.eval_num_samples > 0, "--eval-num-samples must be positive")
        require(args.save_every > 0, "--save-every must be positive")
        require(not args.resume or args.model_source == "rl", "--resume requires --model-source=rl")
        if args.task == "multidomain":
            require(args.task_train, f"--task-train is required for {args.task}")
            require(args.task_val, f"--task-val is required for {args.task}")
            require(os.path.isfile(args.task_train), f"Task train file not found: {args.task_train}")
            require(os.path.isfile(args.task_val), f"Task val file not found: {args.task_val}")


    if args.fail_on_reward_overoptimization and args.reward_source == "verifier":
        parser.error("--fail-on-reward-overoptimization requires --reward-source=reward_model or hybrid")
    if args.reward_source == "reward_model" and args.process_reward_mode == "dense":
        parser.error("dense process rewards require --reward-source=verifier or hybrid")
    if args.process_reward_mode == "dense" and not args.verifier_acceptance_report:
        parser.error("--process-reward-mode=dense requires --verifier-acceptance-report")
    if args.process_reward_mode != "dense" and args.verifier_acceptance_report:
        parser.error("--verifier-acceptance-report is only valid with --process-reward-mode=dense")
    validate_args()


    task_train_path = os.path.realpath(args.task_train) if args.task == "multidomain" else ""
    task_val_path = os.path.realpath(args.task_val) if args.task == "multidomain" else ""
    task_data_identity_before_load = (
        {
            "train": local_data_content_identity(task_train_path, allowed_suffixes=(".jsonl", ".parquet")),
            "val": local_data_content_identity(task_val_path, allowed_suffixes=(".jsonl", ".parquet")),
        }
        if args.task == "multidomain"
        else None
    )

    # Init compute/precision
    device_type = provisional_device_type
    ddp, ddp_rank, _, ddp_world_size, device = compute_init(device_type, seed=args.seed)
    resources.callback(compute_cleanup)
    if COMPUTE_DTYPE == torch.float16:
        raise SystemExit(
            "float16 RL training is unsupported without GradScaler; use bfloat16 or float32"
        )
    master_process = ddp_rank == 0  # this process will do logging, checkpointing etc.
    print0(
        "Hardware preset: "
        f"requested={hardware_defaults.requested} resolved={hardware_defaults.resolved} "
        f"applied={hardware_defaults.applied}"
    )
    if hardware_defaults.required_extra:
        print0(f"Hardware dependency extra: uv sync --extra {hardware_defaults.required_extra}")
    if args.examples_per_step % ddp_world_size != 0:
        raise ValueError("Desired examples per step must be divisible by the number of ranks")
    examples_per_rank = args.examples_per_step // ddp_world_size
    if examples_per_rank <= 0:
        raise ValueError("Each rank must receive at least one example per step")

    train_task = MultiDomainTask(args.task_train)
    val_task = MultiDomainTask(args.task_val)
    task_data_identity = {
        "train": local_data_content_identity(task_train_path, allowed_suffixes=(".jsonl", ".parquet")),
        "val": local_data_content_identity(task_val_path, allowed_suffixes=(".jsonl", ".parquet")),
    }
    if task_data_identity != task_data_identity_before_load:
        raise RuntimeError(
            "RL task data changed while loading; refusing to bind checkpoint "
            "metadata to a different byte snapshot"
        )
    verifier_acceptance = None
    if args.process_reward_mode == "dense":
        try:
            binding = verifier_acceptance_binding(
                train_task.rows, val_task.rows,
                train_sha256=train_task.data_identity["sha256"],
                validation_sha256=val_task.data_identity["sha256"],
            )
            verifier_acceptance = load_verifier_acceptance(args.verifier_acceptance_report, binding)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        require_held_out_split(train_task.rows, val_task.rows)
    user_config["verifier_acceptance"] = verifier_acceptance

    # Init model and tokenizer
    model, tokenizer, meta = load_model(
        args.model_source, device, phase="eval", model_tag=args.model_tag, step=args.model_step
    )
    source_user_config = meta.get("user_config")
    if not isinstance(source_user_config, dict):
        source_user_config = {}
    requested_optimizer_impl = args.optimizer_impl
    optimizer_selection = resolve_optimizer_selection(
        optimizer_impl=args.optimizer_impl,
        adamw_lr=args.adamw_lr,
        adamw_fused=args.adamw_fused,
        source_user_config=source_user_config,
        stage="RL",
    )
    args.optimizer_impl = optimizer_selection["optimizer_impl"]
    args.adamw_lr = optimizer_selection["adamw_lr"]
    args.adamw_fused = optimizer_selection["adamw_fused"]
    if args.resume:
        inherit_adamw_decay_overrides(args, source_user_config)
    apply_post_training_optimizer_defaults(
        args,
        hardware_defaults,
        cli_flags=cli_flags,
        device_type=device_type,
    )
    if requested_optimizer_impl is None:
        print0(
            f"Inherited optimizer_impl={args.optimizer_impl} from {args.model_source} policy checkpoint"
        )
    else:
        print0(f"Using policy optimizer_impl={args.optimizer_impl}")
    parent_checkpoint = dict(meta[RESOLVED_CHECKPOINT_KEY])
    policy_tag = parent_checkpoint["model_tag"]
    output_dirname = resolve_training_output_model_tag(
        output_family="rl",
        source_family=args.model_source,
        source_model_tag=policy_tag,
        requested_output_model_tag=args.output_model_tag,
        resume=args.resume,
    )
    base_dir = get_base_dir()
    checkpoint_dir = checkpoint_family_directory(
        "rl",
        output_dirname,
        base_dir=base_dir,
    )
    preflight_training_checkpoint_dir(checkpoint_dir, resume=args.resume)
    if args.resume:
        require_latest_resume_checkpoint(checkpoint_dir, parent_checkpoint["step"])
    args.output_model_tag = output_dirname
    user_config.update(vars(args))
    user_config["output_model_tag"] = output_dirname
    user_config["hardware_preset_applied_defaults"] = hardware_defaults.applied
    model.configure_activation_checkpointing("full" if args.activation_checkpointing else "none")
    if args.activation_checkpointing:
        print0("Activation checkpointing: enabled per policy Transformer block")
    if args.loss_impl == "chunked_valid_only":
        print0(
            "Checkpoint-recomputed chunked valid-only cross entropy: enabled with "
            f"{args.loss_chunk_size} token rows/chunk (not a Triton fused kernel)"
        )
    engine = Engine(model, tokenizer)
    reference_model = None
    resolved_reference = None
    if args.kl_coef > 0:
        reference_model_tag = args.reference_model_tag
        reference_model_step = args.reference_model_step
        if reference_model_tag is None or reference_model_step is None:
            reference_default = None
            if args.reference_model_source == parent_checkpoint["source"]:
                reference_default = parent_checkpoint
            else:
                policy_parent = meta.get(PARENT_CHECKPOINT_KEY)
                if (
                    isinstance(policy_parent, dict)
                    and policy_parent.get("source") == args.reference_model_source
                ):
                    reference_default = policy_parent
            if reference_default is not None:
                if reference_model_tag is None:
                    reference_model_tag = reference_default["model_tag"]
                if reference_model_step is None and args.reference_model_tag is None:
                    reference_model_step = reference_default["step"]
        reference_model, _reference_tokenizer, _reference_meta = load_model(
            args.reference_model_source,
            device,
            phase="eval",
            model_tag=reference_model_tag,
            step=reference_model_step,
            optimize_for_inference=True,
        )
        validate_model_config_compatibility(
            model.config,
            reference_model.config,
            source="RL policy/reference models",
        )
        if meta.get(TOKENIZER_FINGERPRINT_KEY) != _reference_meta.get(TOKENIZER_FINGERPRINT_KEY):
            raise ValueError(
                "RL policy/reference tokenizer mismatch: "
                f"policy={meta.get(TOKENIZER_FINGERPRINT_KEY)!r}, "
                f"reference={_reference_meta.get(TOKENIZER_FINGERPRINT_KEY)!r}"
            )
        for param in reference_model.parameters():
            param.requires_grad_(False)
        resolved_reference = _reference_meta[RESOLVED_CHECKPOINT_KEY]
        print0(
            "KL reference enabled: "
            f"source={resolved_reference['source']} tag={resolved_reference['model_tag']} "
            f"step={resolved_reference['step']} coef={args.kl_coef}"
        )
    saved_reference = meta.get("reference_checkpoint") if args.resume else None
    if saved_reference is not None and args.kl_coef <= 0:
        raise ValueError("RL resume checkpoint used a KL reference; --kl-coef must remain enabled")
    if args.resume and saved_reference != resolved_reference:
        raise ValueError(
            "RL resume KL reference differs from the immutable checkpoint reference: "
            f"checkpoint={saved_reference!r}, runtime={resolved_reference!r}"
        )
    reward_model = None
    reward_model_reference = None
    prm = None
    prm_reference = None
    step_prm_credit = args.prm_credit_assignment == "step"
    if args.process_step_prompt and not (args.reasoning_mode and args.inject_reasoning_instruction):
        parser.error("--process-step-prompt requires reasoning mode and instruction injection")
    if args.process_reward_model_checkpoint:
        if not args.process_step_prompt or args.reward_source != "verifier":
            parser.error("PRM requires --process-step-prompt and --reward-source verifier")
        if (
            args.prm_weight is None or not 0 < args.prm_weight <= 1
            or args.prm_reference_mean is None or not 0 <= args.prm_reference_mean <= 1
        ):
            parser.error("PRM requires --prm-weight in (0, 1] and --prm-reference-mean in [0, 1]")
        prm_path = os.path.realpath(args.process_reward_model_checkpoint)
        digest = sha256_file(prm_path)
        prm, prm_payload = load_process_reward_model_checkpoint(prm_path, device)
        if sha256_file(prm_path) != digest:
            raise ValueError("PRM checkpoint changed during loading")
        validate_tokenizer_fingerprint(
            prm_payload.get(TOKENIZER_FINGERPRINT_KEY), meta[TOKENIZER_FINGERPRINT_KEY], prm_path
        )
        del prm_payload
        prm_reference = {
            "sha256": digest,
            "reward_rule": "complete_group_step_tokens_v1" if step_prm_credit else "complete_group_v1",
        }
    elif args.prm_weight is not None or args.prm_reference_mean is not None or step_prm_credit:
        parser.error("PRM reward arguments require --process-reward-model-checkpoint")
    if args.reward_source in {"reward_model", "hybrid"}:
        reward_model, _reward_model_payload, reward_model_reference = load_reward_model_checkpoint(
            args.reward_model_checkpoint,
            device,
            include_reference=True,
        )
        rm_tokenizer_fingerprint = _reward_model_payload.get(TOKENIZER_FINGERPRINT_KEY)
        if rm_tokenizer_fingerprint != meta[TOKENIZER_FINGERPRINT_KEY]:
            raise ValueError("RL policy/reward model tokenizer fingerprint mismatch")
        del _reward_model_payload
        if args.reward_source == "reward_model" and args.reasoning_mode:
            print0("Pure reward-model training uses verifier and reasoning rewards for diagnostics only.")
        validate_model_config_compatibility(
            model.config,
            reward_model.config,
            source="RL policy/reward model",
        )
        print0(
            "Reward model enabled: "
            f"source={args.reward_model_checkpoint} "
            f"weight={args.reward_model_weight} center={args.reward_model_center} "
            f"mode={args.reward_source}"
        )
    saved_reward_model_reference = meta.get("reward_model_reference") if args.resume else None
    if args.resume and saved_reward_model_reference != reward_model_reference:
        raise ValueError(
            "RL resume reward model reference differs from the immutable checkpoint "
            "reference: "
            f"checkpoint={saved_reward_model_reference!r}, "
            f"runtime={reward_model_reference!r}"
        )

    value_head = None
    value_optimizer = None
    if args.value_loss_coef > 0:
        # Keep FP32 master parameters and optimizer state. ValueHead.Linear casts
        # weights to the activation dtype only for the matmul.
        value_head = ValueHead(model.config.n_embd).to(device=device)
        value_optimizer = torch.optim.AdamW(
            value_head.parameters(),
            lr=args.value_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=args.weight_decay,
        )
        print0(f"RL critic enabled: value_loss_coef={args.value_loss_coef} value_lr={args.value_lr}")

    # -----------------------------------------------------------------------------
    # Rollout / sampling generator loop that yields batches of examples for training

    def prepare_rollout_conversation(conversation):
        if args.reasoning_mode and args.inject_reasoning_instruction:
            return with_reasoning_instruction(conversation, process_steps=args.process_step_prompt)
        return conversation

    assistant_prefill_mode = rollout_assistant_prefill_mode(args.reasoning_mode)

    def render_rollout_prompt(conversation):
        return tokenizer.render_for_completion(
            prepare_rollout_conversation(conversation), assistant_prefill_mode=assistant_prefill_mode
        )

    # Check both splits before evaluating or applying any optimizer updates.
    # Never silently change the immutable generation sampling contract.
    for split, task in (("train", train_task), ("val", val_task)):
        for index in range(len(task)):
            validate_rollout_context(
                len(render_rollout_prompt(task[index])),
                args.max_new_tokens,
                model.config.sequence_len,
                source=f"RL {split}[{index}]",
            )
    requested_example_draws = len(train_task) * args.num_epochs
    num_steps = math.ceil(requested_example_draws / args.examples_per_step)
    if num_steps <= 0:
        raise ValueError(
            "Training horizon is empty; reduce --examples-per-step or increase --num-epochs"
        )
    minimum_example_draws = num_steps * args.examples_per_step
    train_generation_sampling_contract = build_rl_generation_sampling_contract(
        phase="train",
        temperature=args.temperature,
        top_k=args.top_k,
        num_samples=args.num_samples,
        device_batch_size=args.device_batch_size,
        max_new_tokens=args.max_new_tokens,
        include_terminal_tokens=True,
        seed_identity=(
            "stable_seed(global_seed,'train',global_draw_index,"
            "example_index,sampling_chunk_index,device_batch_size,"
            "current_chunk_size)"
        ),
    )
    evaluation_generation_sampling_contract = build_rl_generation_sampling_contract(
        phase="eval",
        temperature=args.eval_temperature,
        top_k=args.eval_top_k,
        num_samples=args.eval_num_samples,
        device_batch_size=args.device_batch_size,
        max_new_tokens=args.max_new_tokens,
        include_terminal_tokens=False,
        seed_identity=(
            "stable_seed(global_seed,'eval',validation_index,"
            "sampling_chunk_index,rank,device_batch_size,current_chunk_size)"
        ),
    )
    sampler_contract = {
        "schema": RL_SAMPLER_SCHEMA,
        "seed": args.seed,
        "dataset_size": len(train_task),
        "examples_per_step": args.examples_per_step,
        "examples_per_rank": examples_per_rank,
        "world_size": ddp_world_size,
        "requested_example_draws": requested_example_draws,
        "target_optimizer_updates": num_steps,
        "seed_identity": "global_absolute_draw_index",
        "train_generation": train_generation_sampling_contract,
        "evaluation_generation": evaluation_generation_sampling_contract,
    }
    print0(
        f"Calculated number of steps: {num_steps} "
        f"({requested_example_draws} requested example draws, {minimum_example_draws} minimum; "
        f"{minimum_example_draws - requested_example_draws} deterministic wraparound draws, "
        "plus any zero-signal retries)"
    )


    @lru_cache(maxsize=8)
    def epoch_permutation(epoch):
        indices = list(range(len(train_task)))
        random.Random(f"nanochat-rl:{args.seed}:{epoch}").shuffle(indices)
        return tuple(indices)


    @torch.no_grad()
    def get_rollout(global_draw_index):
        if isinstance(global_draw_index, bool) or not isinstance(global_draw_index, int):
            raise TypeError("global_draw_index must be an integer")
        if global_draw_index < 0:
            raise ValueError("global_draw_index must be non-negative")
        pad_token_id = (
            tokenizer.get_pad_token_id()
        )  # padding only; targets at these positions are ignored
        terminal_token_ids = set(tokenizer.get_stop_token_ids())
        eos_id = tokenizer.get_eos_token_id()
        eot_id = tokenizer.get_endoftext_token_id()
        eos_count = eot_count = max_tokens_count = other_stop_count = truncated_pass_count = 0
        epoch, position = divmod(global_draw_index, len(train_task))
        example_idx = epoch_permutation(epoch)[position]

        # First get the full conversation of both user and assistant messages
        conversation = train_task[example_idx]
        tokens = render_rollout_prompt(conversation)
        prefix_length = len(tokens)
        generated_token_sequences = []
        masks = []
        sampled_logprobs = []
        sampling_step = 0
        remaining_samples = args.num_samples
        while remaining_samples > 0:
            current_batch_size = min(args.device_batch_size, remaining_samples)
            seed = stable_seed(
                args.seed,
                "train",
                global_draw_index,
                example_idx,
                sampling_step,
                args.device_batch_size,
                current_batch_size,
            )
            generation_kwargs = {
                "num_samples": current_batch_size,
                "max_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_k": args.top_k,
                "seed": seed,
            }
            generated_batch, masks_batch, logprobs_batch = engine.generate_batch(
                tokens,
                include_terminal_tokens=True,
                return_logprobs=True,
                **generation_kwargs,
            )
            generated_token_sequences.extend(generated_batch)
            masks.extend(masks_batch)
            sampled_logprobs.extend(logprobs_batch)
            remaining_samples -= current_batch_size
            sampling_step += 1

        verifier_rewards = []
        prm_scores = []
        prm_failures = {}
        step_credit_rows = []
        prm_conversation = prepare_rollout_conversation(conversation) if prm is not None else None
        process_scores = []
        outcome_scores = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            last_token = generated_tokens[-1] if generated_tokens else None
            reached_limit = last_token not in terminal_token_ids and len(generated_tokens) == args.max_new_tokens
            if last_token == eos_id:
                eos_count += 1
            elif last_token == eot_id:
                eot_count += 1
            elif reached_limit:
                max_tokens_count += 1
            else:
                other_stop_count += 1
            # The sampled terminal action stays in policy targets but is protocol
            # control, so it must not reach the task verifier as answer text.
            generated_text = decode_rollout_completion(
                tokenizer, generated_tokens,
                reasoning_mode=args.reasoning_mode, terminal_token_ids=terminal_token_ids,
            )
            if prm is not None:
                prm_result = score_process_completion(
                    prm, tokenizer, prm_conversation, generated_text,
                    device=device, generation_truncated=reached_limit,
                )
                prm_scores.append(prm_result["mean_step_score"])
                reason = prm_result["reason"]
                if step_prm_credit:
                    credits = None
                    if reason is None:
                        credits = process_step_token_credits(
                            tokenizer, generated_tokens, generated_text, prm_result["step_scores"],
                            terminal_token_ids=terminal_token_ids, weight=args.prm_weight,
                            reference_mean=args.prm_reference_mean,
                        )
                        if credits is None:
                            reason = "prm_step_token_alignment"
                    step_credit_rows.append(credits)
                if reason is not None:
                    prm_failures[reason] = prm_failures.get(reason, 0) + 1
            detail = (
                train_task.evaluate_detail(conversation, generated_text)
                if hasattr(train_task, "evaluate_detail")
                else None
            )
            if detail is not None:
                correct = detail.correct
            else:
                scored_text = (
                    extract_final_answer(generated_text) if args.reasoning_mode else generated_text
                )
                correct = train_task.evaluate(conversation, scored_text)
            process_score = detail.process_score if detail is not None else 0.0
            if args.reasoning_mode:
                reward = reasoning_reward(
                    generated_text,
                    correct=correct,
                    format_bonus=args.reasoning_format_bonus,
                    max_thinking_chars=args.reasoning_max_chars,
                    overlong_penalty=args.reasoning_overlong_penalty,
                    process_score=process_score,
                    process_bonus=args.process_reward_weight,
                    process_reward_on_incorrect=args.process_reward_mode == "dense",
                )
            elif detail is not None:
                reward = reward_for_verification(
                    detail,
                    process_reward_weight=args.process_reward_weight,
                    process_reward_mode=args.process_reward_mode,
                )
            else:
                if args.process_reward_mode == "dense":
                    reward = float(correct) + args.process_reward_weight * process_score
                else:
                    reward = float(correct) * (1.0 + args.process_reward_weight * process_score)
            verifier_rewards.append(float(reward))
            process_scores.append(process_score)
            outcome_scores.append(float(correct))
            truncated_pass_count += int(reached_limit and correct)

        max_length = max(len(sequence) for sequence in generated_token_sequences)
        padded_sequences = [
            sequence + [pad_token_id] * (max_length - len(sequence))
            for sequence in generated_token_sequences
        ]
        padded_masks = [mask + [0] * (max_length - len(mask)) for mask in masks]
        ids = host_to_device_tensor(
            padded_sequences,
            dtype=torch.long,
            device=device,
            pin_memory=args.pinned_host_transfer,
            non_blocking=args.pinned_host_transfer,
        )
        mask_ids = host_to_device_tensor(
            padded_masks,
            dtype=torch.bool,
            device=device,
            pin_memory=args.pinned_host_transfer,
            non_blocking=args.pinned_host_transfer,
        )
        inputs = ids[:, :-1]
        targets = ids[:, 1:].clone()
        targets[~mask_ids[:, 1:]] = -1
        padded_logprobs = [
            row + [0.0] * (max_length - len(row)) for row in sampled_logprobs
        ]
        sampling_logprobs = host_to_device_tensor(
            padded_logprobs,
            dtype=torch.float32,
            device=device,
            pin_memory=args.pinned_host_transfer,
            non_blocking=args.pinned_host_transfer,
        )[:, 1:]
        sampling_logprobs.masked_fill_(~mask_ids[:, 1:], 0.0)
        verifier_rewards_tensor = host_to_device_tensor(
            verifier_rewards,
            dtype=torch.float,
            device=device,
            pin_memory=args.pinned_host_transfer,
            non_blocking=args.pinned_host_transfer,
        )
        rm_rewards_tensor = None
        raw_rm_rewards_tensor = None
        if reward_model is not None:
            with torch.no_grad():
                raw_rm_rewards_tensor = reward_model(inputs, targets).float()
            rm_rewards_tensor = raw_rm_rewards_tensor
            if args.reward_model_center:
                rm_rewards_tensor = rm_rewards_tensor - rm_rewards_tensor.mean()
        if args.reward_source == "reward_model":
            if rm_rewards_tensor is None:
                raise RuntimeError("reward_source=reward_model requires a loaded reward model")
            rewards_tensor = args.reward_model_weight * rm_rewards_tensor
        elif args.reward_source == "hybrid":
            if rm_rewards_tensor is None:
                raise RuntimeError("reward_source=hybrid requires a loaded reward model")
            rewards_tensor = verifier_rewards_tensor + args.reward_model_weight * rm_rewards_tensor
        else:
            rewards_tensor = verifier_rewards_tensor
        process_token_credits = None
        if step_prm_credit:
            applied = all(row is not None for row in step_credit_rows)
            if applied:
                padded_credits = [
                    [0.0] * prefix_length + row + [0.0] * (max_length - prefix_length - len(row))
                    for row in step_credit_rows
                ]
                process_token_credits = host_to_device_tensor(
                    padded_credits, dtype=torch.float32, device=device,
                    pin_memory=args.pinned_host_transfer, non_blocking=args.pinned_host_transfer,
                )[:, 1:]
                process_token_credits.masked_fill_(~mask_ids[:, 1:], 0.0)
            else:
                process_token_credits = torch.zeros_like(sampling_logprobs)
            profile.write(
                "prm_rollout",
                global_draw_index=global_draw_index,
                credit_assignment="step",
                candidates=len(step_credit_rows),
                scored=sum(row is not None for row in step_credit_rows),
                failures=prm_failures,
                applied=applied,
            )
        elif prm is not None:
            contributions = process_reward_contributions(
                prm_scores, weight=args.prm_weight, reference_mean=args.prm_reference_mean
            )
            rewards_tensor = rewards_tensor + rewards_tensor.new_tensor(contributions)
            profile.write(
                "prm_rollout",
                global_draw_index=global_draw_index,
                candidates=len(prm_scores),
                scored=sum(score is not None for score in prm_scores),
                failures=prm_failures,
                contribution_mean=sum(contributions) / len(contributions),
                contribution_abs_mean=sum(map(abs, contributions)) / len(contributions),
            )
        mixed_rewards_pre_normalization = rewards_tensor
        training_rewards_tensor = normalize_rewards(
            mixed_rewards_pre_normalization,
            mode=args.reward_normalization,
        )
        advantages = normalize_group_advantages(
            training_rewards_tensor,
            mode=args.advantage_normalization,
        )
        has_advantage_signal = (
            ((add_process_token_credits(advantages, process_token_credits) != 0)
             & mask_ids[:, 1:]).any()
            if step_prm_credit else (advantages != 0).any()
        )
        rm_stats = (
            (rm_rewards_tensor.mean(), raw_rm_rewards_tensor.mean())
            if rm_rewards_tensor is not None else ()
        )
        mixed_mean, training_mean, verifier_mean, has_signal, *rm_means = torch.stack((
            mixed_rewards_pre_normalization.mean(),
            training_rewards_tensor.mean(),
            verifier_rewards_tensor.mean(),
            has_advantage_signal.float(),
            *rm_stats,
        )).tolist()
        return (
            inputs,
            targets,
            training_rewards_tensor,
            advantages,
            sampling_logprobs,
            process_token_credits,
            {
                "mean_mixed_reward_pre_normalization": mixed_mean,
                "mean_training_reward": training_mean,
                "mean_process_score": sum(process_scores) / len(process_scores),
                "mean_outcome_score": sum(outcome_scores) / len(outcome_scores),
                "mean_verifier_reward": verifier_mean,
                "mean_reward_model_score_used_for_mixing": rm_means[0] if rm_means else None,
                "mean_raw_reward_model_score": rm_means[1] if rm_means else None,
                "mean_sequence_tokens": (
                    sum(len(sequence) for sequence in generated_token_sequences)
                    / len(generated_token_sequences)
                ),
                "mean_completion_tokens": (
                    sum(len(sequence) - prefix_length for sequence in generated_token_sequences)
                    / len(generated_token_sequences)
                ),
                "has_advantage_signal": bool(has_signal),
                "trajectory_counts": (
                    eos_count, eot_count, max_tokens_count, other_stop_count, truncated_pass_count,
                ),
            },
        )


    # -----------------------------------------------------------------------------
    # Generic answer-verifiable pass@k evaluation loop.
    # -----------------------------------------------------------------------------
    # Training loop

    optimizer_compile = resolve_muon_compile(
        args.compile_optimizer,
        checkpoint_configuration=(meta.get("training_contract") or {}).get("configuration", {})
        if args.resume else None,
    )
    user_config["compile_optimizer"] = args.optimizer_impl == "muon" and optimizer_compile
    # Resolve the concrete policy optimizer before freezing the exact-resume
    # contract. ``adamw_fused=auto`` is a policy setting; the runtime boolean records
    # whether this PyTorch/device combination actually enabled the fused kernel.
    adamw_group_decay = adamw_decay_overrides(args)
    if args.optimizer_impl == "adamw":
        optimizer = build_adamw_optimizer(
            model,
            lr=args.adamw_lr,
            group_weight_decay=adamw_group_decay,
            weight_decay=args.weight_decay,
            fused=args.adamw_fused,
        )
    else:
        optimizer = build_muon_optimizer(
            model,
            unembedding_lr=args.unembedding_lr,
            embedding_lr=args.embedding_lr,
            matrix_lr=args.matrix_lr,
            matrix_weight_decay=args.weight_decay,
            non_matrix_weight_decay=args.weight_decay,
            compile_optimizer=optimizer_compile,
        )
    policy_optimizer_contract = {
        "schema": RL_POLICY_OPTIMIZER_SCHEMA,
        "optimizer_impl": args.optimizer_impl,
        "adamw_lr": args.adamw_lr,
        "adamw_fused": args.adamw_fused,
        "adamw_fused_resolved": bool(getattr(optimizer, "nanochat_fused", False)),
    }

    _rl_mutable_resume_fields = {
        "run",
        "device_type",
        "model_source",
        "model_tag",
        "model_step",
        "output_model_tag",
        "reference_model_source",
        "reference_model_tag",
        "reference_model_step",
        "task_train",
        "task_val",
        "save_every",
        "resume",
    }
    rl_configuration = vars(args).copy()
    if not args.dynamic_sampling_retries:
        del rl_configuration["dynamic_sampling_retries"]
    if not args.process_step_prompt:
        del rl_configuration["process_step_prompt"]
    if not step_prm_credit:
        del rl_configuration["prm_credit_assignment"]
    if prm_reference is None:
        for key in ("process_reward_model_checkpoint", "prm_weight", "prm_reference_mean"):
            del rl_configuration[key]
    else:
        rl_configuration["process_reward_model_checkpoint"] = prm_path
        rl_configuration["prm_reference"] = prm_reference
    rl_configuration["compile_optimizer"] = user_config["compile_optimizer"]
    rl_training_contract = build_training_contract(
        "chat_rl",
        rl_configuration,
        runtime={
            "rl_method": RL_METHOD,
            **({"assistant_prefill_mode": assistant_prefill_mode} if args.reasoning_mode else {}),
            "reasoning_evidence_level": "experimental_format_reward_not_capability_evidence",
            "advantage_normalization": args.advantage_normalization,
            "reward_normalization": args.reward_normalization,
            "adaptive_kl": args.adaptive_kl,
            "target_kl": args.target_kl,
            "kl_horizon": args.kl_horizon,
            "min_kl_coef": args.min_kl_coef,
            "max_kl_coef": args.max_kl_coef,
            "rollout_minibatch_size": args.rollout_minibatch_size,
            "value_loss_coef": args.value_loss_coef,
            "value_lr": args.value_lr,
            "policy_optimizer": policy_optimizer_contract,
            "process_reward_mode": args.process_reward_mode,
            "reward_source": args.reward_source,
            "reward_model_checkpoint": os.path.realpath(args.reward_model_checkpoint)
            if args.reward_model_checkpoint
            else "",
            "reward_model_weight": args.reward_model_weight,
            "reward_model_center": args.reward_model_center,
            "reward_model_reference": reward_model_reference,
            "verifier_acceptance": verifier_acceptance,
            "compute_dtype": str(COMPUTE_DTYPE),
            "device_type": device_type,
            "world_size": ddp_world_size,
            "num_steps": num_steps,
            "policy_sequence_len": model.config.sequence_len,
            "reference_checkpoint": resolved_reference,
            "task_data_identity": task_data_identity,
            "train_examples": len(train_task),
            "validation_examples": len(val_task),
            "requested_example_draws": requested_example_draws,
            "minimum_example_draws": minimum_example_draws,
            "sampler_contract": sampler_contract,
            "train_generation_sampling_contract": train_generation_sampling_contract,
            "evaluation_generation_sampling_contract": (evaluation_generation_sampling_contract),
            "counter_schema": RL_COUNTER_SCHEMA,
            "attention_backend": resolve_attention_backend(
                device=device,
                dtype=COMPUTE_DTYPE,
                head_dim=model.config.n_embd // model.config.n_head,
            ),
        },
        mutable_fields=_rl_mutable_resume_fields,
    )

    # Store the base learning rates before scheduling.
    for group in optimizer.param_groups:
        group["base_lr"] = group["lr"]
    if value_optimizer is not None:
        for group in value_optimizer.param_groups:
            group["base_lr"] = group["lr"]

    start_step = 0
    rollout_batches_consumed = 0
    total_training_tokens_seen = 0
    total_training_examples_seen = 0
    total_sampled_response_tokens_seen = 0
    consecutive_zero_signal_batches = 0
    current_kl_coef = float(args.kl_coef)
    saved_reward_overoptimization_monitor_state = None
    if args.resume:
        validate_training_contract(
            meta.get("training_contract"),
            rl_training_contract,
            ignored_paths=(
                "configuration.reasoning_budget_forcing",
                "configuration.reasoning_thinking_budget_tokens",
            ),
        )
        require_matching(
            meta.get("policy_optimizer"),
            policy_optimizer_contract,
            "RL resume policy_optimizer",
        )
        require_matching(
            meta.get("train_generation_sampling_contract"),
            train_generation_sampling_contract,
            "RL resume train_generation_sampling_contract",
        )
        require_matching(
            meta.get("evaluation_generation_sampling_contract"),
            evaluation_generation_sampling_contract,
            "RL resume evaluation_generation_sampling_contract",
        )
        if meta.get("checkpoint_kind") == "best":
            require_matching(
                meta.get("selection_sampling_contract"),
                evaluation_generation_sampling_contract,
                "RL resume selection_sampling_contract",
            )
        start_step = require_resume_cursor(
            meta.get("completed_updates"),
            "RL resume completed_updates",
        )
        for cursor_source, cursor_value in (
            ("RL metadata step", meta.get("step")),
            ("RL resolved checkpoint step", parent_checkpoint.get("step")),
        ):
            if require_resume_cursor(cursor_value, cursor_source) != start_step:
                raise ValueError(f"{cursor_source} does not match completed_updates")
        saved_config = meta.get("user_config", {})
        if not isinstance(saved_config, dict):
            raise ValueError("RL resume checkpoint has no valid user_config")
        if saved_config.get("seed", 42) != args.seed:
            raise ValueError("RL resume requires the checkpoint seed")
        if meta.get("compute_dtype") != str(COMPUTE_DTYPE):
            raise ValueError(
                "RL exact resume requires the same recorded compute dtype: "
                f"checkpoint={meta.get('compute_dtype')!r}, runtime={str(COMPUTE_DTYPE)!r}"
            )
        if meta.get("task") != args.task:
            raise ValueError("RL resume task differs from the checkpoint")
        validate_local_data_content_identity(
            meta.get("task_data_identity"),
            task_data_identity,
            source="RL task data",
        )
        saved_optimizer = load_optimizer_state(
            "rl",
            device,
            ddp_rank,
            model_tag=policy_tag,
            step=parent_checkpoint["step"],
            resolved_best_version=meta.get(RESOLVED_BEST_VERSION_KEY),
            require_contract=True,
            expected_checkpoint_sha256=meta.get(CHECKPOINT_SHA256_KEY),
        )
        if saved_optimizer is None or not restore_optimizer_state(optimizer, saved_optimizer):
            raise ValueError("RL resume requires a compatible optimizer checkpoint")
        saved_value_meta = require_mapping(meta.get("value_head"), "RL resume value_head")
        saved_value_enabled = saved_value_meta.get("enabled")
        if not isinstance(saved_value_enabled, bool):
            raise ValueError("RL resume value_head.enabled must be boolean")
        if saved_value_enabled != (value_head is not None):
            raise ValueError("RL resume critic enablement differs from the checkpoint")
        if value_head is not None:
            sidecars = saved_value_meta.get("sidecars")
            if not isinstance(sidecars, list) or len(sidecars) != ddp_world_size:
                raise ValueError("RL resume critic metadata must authenticate one sidecar per rank")
            rank_zero_descriptors = [
                descriptor
                for descriptor in sidecars
                if isinstance(descriptor, dict) and descriptor.get("rank") == 0
            ]
            if len(rank_zero_descriptors) != 1 or saved_value_meta.get(
                "state_sidecar"
            ) != rank_zero_descriptors[0].get("filename"):
                raise ValueError("RL resume critic state_sidecar does not match rank-0 metadata")
            rank_descriptors = [
                descriptor
                for descriptor in sidecars
                if isinstance(descriptor, dict) and descriptor.get("rank") == ddp_rank
            ]
            if len(rank_descriptors) != 1:
                raise ValueError(f"RL resume critic metadata has no unique sidecar for rank {ddp_rank}")
            descriptor = rank_descriptors[0]
            expected_value_metadata = {
                "schema": RL_VALUE_HEAD_SCHEMA,
                "step": start_step,
                "rank": ddp_rank,
                "world_size": ddp_world_size,
                "policy_model_tag": output_dirname,
                "model_config_sha256": canonical_sha256(serialize_gpt_config(model.config)),
            }
            value_state = load_torch_sidecar_verified(
                checkpoint_dir,
                descriptor,
                expected_metadata=expected_value_metadata,
                device=device,
            )
            if not isinstance(value_state.get("value_head_state_dict"), dict):
                raise ValueError("RL resume critic sidecar has no value-head state")
            if not isinstance(value_state.get("value_optimizer_state_dict"), dict):
                raise ValueError("RL resume critic sidecar has no optimizer state")
            value_head.load_state_dict(value_state["value_head_state_dict"], strict=True)
            value_optimizer.load_state_dict(value_state["value_optimizer_state_dict"])
        loop_state = require_mapping(meta.get("loop_state"), "RL resume loop_state")
        saved_reward_overoptimization_monitor_state = require_mapping(
            loop_state.get("reward_overoptimization_monitor"),
            "RL resume loop_state.reward_overoptimization_monitor",
        )
        dataloader_state = require_mapping(
            meta.get("dataloader_state_dict"), "RL resume dataloader_state_dict"
        )
        if (
            require_resume_cursor(
                loop_state.get("completed_updates"),
                "RL resume loop_state.completed_updates",
            )
            != start_step
        ):
            raise ValueError("RL resume loop_state.completed_updates does not match metadata")
        counter_names = (
            "rollout_batches_consumed",
            "total_training_tokens_seen",
            "total_training_examples_seen",
            "total_sampled_response_tokens_seen",
            "consecutive_zero_signal_batches",
        )
        for counter_name in counter_names:
            counter_value = loop_state.get(counter_name)
            if (
                isinstance(counter_value, bool)
                or not isinstance(counter_value, int)
                or counter_value < 0
            ):
                raise ValueError(f"RL resume loop_state.{counter_name} must be a non-negative integer")
        rollout_batches_consumed = loop_state["rollout_batches_consumed"]
        total_training_tokens_seen = loop_state["total_training_tokens_seen"]
        total_training_examples_seen = loop_state["total_training_examples_seen"]
        total_sampled_response_tokens_seen = loop_state["total_sampled_response_tokens_seen"]
        consecutive_zero_signal_batches = loop_state["consecutive_zero_signal_batches"]
        saved_current_kl_coef = loop_state.get("current_kl_coef", args.kl_coef)
        if (
            isinstance(saved_current_kl_coef, bool)
            or not isinstance(saved_current_kl_coef, (int, float))
            or not math.isfinite(float(saved_current_kl_coef))
            or float(saved_current_kl_coef) < 0.0
        ):
            raise ValueError(
                "RL resume loop_state.current_kl_coef must be a finite non-negative number"
            )
        current_kl_coef = float(saved_current_kl_coef)
        if total_training_examples_seen != start_step * args.examples_per_step:
            raise ValueError("RL resume total_training_examples_seen does not match completed updates")
        if rollout_batches_consumed < start_step:
            raise ValueError("RL resume rollout cursor precedes the optimizer update cursor")
        if total_sampled_response_tokens_seen < total_training_tokens_seen:
            raise ValueError("RL resume sampled-token counter is below trained-token counter")
        if dataloader_state.get("sampler_contract") != sampler_contract:
            raise ValueError("RL resume sampler contract differs from the checkpoint")
        require_matching(
            dataloader_state.get("resume_mode"),
            "deterministic_replay",
            "RL resume dataloader_state_dict.resume_mode",
            runtime_source="supported resume mode",
        )
        if dataloader_state.get("batch_size") != args.examples_per_step:
            raise ValueError("RL resume dataloader batch_size differs from runtime")
        if dataloader_state.get("sequence_len") != model.config.sequence_len:
            raise ValueError("RL resume dataloader sequence_len differs from the policy model")
        expected_dataloader_counters = {
            "yield_index": rollout_batches_consumed,
            "rollout_batches_consumed": rollout_batches_consumed,
            "trained_tokens": total_training_tokens_seen,
            "trained_examples": total_training_examples_seen,
            "sampled_response_tokens": total_sampled_response_tokens_seen,
        }
        for counter_name, expected_value in expected_dataloader_counters.items():
            if dataloader_state.get(counter_name) != expected_value:
                raise ValueError(
                    "RL resume counter mismatch between dataloader_state_dict and loop_state: "
                    f"{counter_name}={dataloader_state.get(counter_name)!r}, expected={expected_value}"
                )
        print0(f"Resuming RL from completed update {start_step}")
    if start_step >= num_steps:
        raise ValueError(f"RL resume step {start_step} must be below total step horizon {num_steps}")

    model_config_kwargs = serialize_gpt_config(model.config)
    profile_path = resolve_profile_path(args.profile_jsonl, base_dir, "chat_rl", output_dirname)
    profile = JsonlProfileWriter(
        profile_path,
        rank=ddp_rank,
        metadata={
            "schema": RL_PROFILE_SCHEMA,
            "phase": "chat_rl",
            "rl_method": RL_METHOD,
            "reasoning_evidence_level": "experimental_format_reward_not_capability_evidence",
            "advantage_normalization": args.advantage_normalization,
            "reward_normalization": args.reward_normalization,
            "adaptive_kl": args.adaptive_kl,
            "target_kl": args.target_kl,
            "kl_horizon": args.kl_horizon,
            "min_kl_coef": args.min_kl_coef,
            "max_kl_coef": args.max_kl_coef,
            "rollout_minibatch_size": args.rollout_minibatch_size,
            "value_loss_coef": args.value_loss_coef,
            "value_lr": args.value_lr,
            "policy_optimizer": policy_optimizer_contract,
            "process_reward_mode": args.process_reward_mode,
            "reward_source": args.reward_source,
            "reward_model_checkpoint": os.path.realpath(args.reward_model_checkpoint)
            if args.reward_model_checkpoint
            else "",
            "reward_model_weight": args.reward_model_weight,
            "reward_model_center": args.reward_model_center,
            "reward_model_reference": reward_model_reference,
            "verifier_acceptance": verifier_acceptance,
            "device_type": device_type,
            "world_size": ddp_world_size,
            "seed": args.seed,
            "model_source": args.model_source,
            "model_tag": output_dirname,
            "model_config": model_config_kwargs,
            "parent_checkpoint": parent_checkpoint,
            "task_data_identity": task_data_identity,
            "task": args.task,
            "num_steps": num_steps,
            "train_generation_sampling_contract": train_generation_sampling_contract,
            "evaluation_generation_sampling_contract": (evaluation_generation_sampling_contract),
            "resume": args.resume,
            "start_step": start_step,
            "current_kl_coef": current_kl_coef,
        },
    )
    profile_final_metrics = {}
    resources.callback(lambda: profile.close(**profile_final_metrics))
    print0(
        f"RL method: {RL_METHOD} | policy_optimizer={args.optimizer_impl} | "
        f"advantage_normalization={args.advantage_normalization} | "
        f"process_reward_mode={args.process_reward_mode} | "
        f"profile={profile_path or 'disabled'}"
    )
    if args.reasoning_mode:
        print0(
            "Experimental reasoning format enabled: tagged-format rewards are not "
            "evidence of improved reasoning or semantic generalization."
        )


    # Learning rate scheduler: warm up from init-lr-frac, then ramp down to final-lr-frac.
    def get_lr_multiplier(it):
        return warmup_decay_multiplier(
            it,
            num_steps,
            args.init_lr_frac,
            args.warmup_frac,
            args.final_lr_frac,
        )


    def average_policy_and_critic_gradients():
        """Average replicated policy/critic gradients exactly once across ranks."""
        parameters = list(model.parameters())
        if value_head is not None:
            parameters.extend(value_head.parameters())
        return average_gradients(
            parameters,
            world_size=ddp_world_size,
            enabled=ddp,
            strategy=args.gradient_sync,
            bucket_size_mb=args.gradient_sync_bucket_mb,
        )


    def has_nonfinite_grad():
        parameters = list(model.parameters())
        if value_head is not None:
            parameters.extend(value_head.parameters())
        return nonfinite_grad_flag(parameters, device=device)


    def has_nonzero_grad():
        flag = torch.zeros((), dtype=torch.bool, device=device)
        for parameter in trainable_parameters():
            grad = parameter.grad
            if grad is None:
                continue
            if hasattr(grad, "to_local"):
                grad = grad.to_local()
            flag.logical_or_(torch.any(grad != 0))
        return flag


    def trainable_parameters():
        parameters = list(model.parameters())
        if value_head is not None:
            parameters.extend(value_head.parameters())
        return parameters


    def sequence_values(inputs, valid_mask):
        if value_head is None:
            return None
        hidden = model.hidden_states(inputs)
        return value_head(hidden, valid_mask)


    # Calculate the number of examples each rank handles per rollout batch.
    print0(f"Total sequences per step: {args.examples_per_step * args.num_samples}")
    print0(f"Calculated examples per rank: {examples_per_rank}")


    def evaluate_policy(completed_updates):
        metrics = evaluate_rl_policy(
            model, val_task, tokenizer, engine,
            args=args, device=device, ddp=ddp, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size,
            render_rollout_prompt=render_rollout_prompt, stable_seed=stable_seed,
            evaluation_generation_sampling_contract=evaluation_generation_sampling_contract,
        )
        if metrics is None:
            print0(f"Updates {completed_updates} | Skipping eval because no records were assigned")
            return None
        print_passk = [
            f"Pass@{k}: {metrics[f'pass@{k}']:.4f}" for k in range(1, args.eval_num_samples + 1)
        ]
        print0(f"Updates {completed_updates} | {', '.join(print_passk)}")
        if "reasoning_format_rate" in metrics:
            print0(
                f"Updates {completed_updates} | Reasoning format: {metrics['reasoning_format_rate']:.4f} | "
                f"Mean thinking chars: {metrics['reasoning_mean_thinking_chars']:.1f}"
            )
        wandb_log({"step": completed_updates, **metrics})
        if profile.should_log(completed_updates, args.profile_every):
            profile.write("evaluation", step=completed_updates, **metrics)
        return metrics

    saved_best_pass1 = meta.get("loop_state", {}).get("best_pass1") if args.resume else None
    saved_best_pass1_step = meta.get("loop_state", {}).get("best_pass1_step") if args.resume else None
    if (saved_best_pass1 is None) != (saved_best_pass1_step is None):
        raise ValueError(
            "RL resume loop_state.best_pass1 and best_pass1_step must both be set or both be null"
        )
    if saved_best_pass1 is None:
        best_pass1 = None
        best_pass1_step = None
    else:
        best_pass1, best_pass1_step, _ = update_best_pass1_state(
            saved_best_pass1,
            start_step,
            best_score=saved_best_pass1,
            best_step=saved_best_pass1_step,
        )


    def save_rl_checkpoint(
        selector, completed_updates, checkpoint_kind, *, selection_metrics=None, stop_reason=None
    ):
        value_sidecars = []
        if value_head is not None:
            local_descriptor = None
            local_sidecar_error = None
            try:
                local_descriptor = save_torch_sidecar_atomic(
                    checkpoint_dir,
                    f"value_head_{int(completed_updates):06d}_rank{int(ddp_rank)}",
                    {
                        "schema": RL_VALUE_HEAD_SCHEMA,
                        "step": int(completed_updates),
                        "rank": int(ddp_rank),
                        "world_size": int(ddp_world_size),
                        "policy_model_tag": output_dirname,
                        "model_config_sha256": canonical_sha256(model_config_kwargs),
                        "value_head_state_dict": value_head.state_dict(),
                        "value_optimizer_state_dict": value_optimizer.state_dict(),
                    },
                )
            except Exception as exc:
                local_sidecar_error = f"{type(exc).__name__}: {exc}"
            if ddp:
                gathered_results = [None] * ddp_world_size
                dist.all_gather_object(
                    gathered_results,
                    {
                        "rank": ddp_rank,
                        "descriptor": local_descriptor,
                        "error": local_sidecar_error,
                    },
                )
                sidecar_errors = [
                    f"rank {result['rank']}: {result['error']}"
                    for result in gathered_results
                    if result["error"] is not None
                ]
                if sidecar_errors:
                    raise RuntimeError(
                        "RL critic sidecar publication failed: " + "; ".join(sidecar_errors)
                    )
                value_sidecars = sorted(
                    [result["descriptor"] for result in gathered_results],
                    key=lambda descriptor: descriptor["rank"],
                )
            else:
                if local_sidecar_error is not None:
                    raise RuntimeError("RL critic sidecar publication failed: " + local_sidecar_error)
                value_sidecars = [local_descriptor]
            expected_ranks = list(range(ddp_world_size))
            if [descriptor.get("rank") for descriptor in value_sidecars] != expected_ranks:
                raise RuntimeError("RL critic sidecar descriptors do not cover all ranks")
        rank_sidecar = (
            next(
                descriptor["filename"]
                for descriptor in value_sidecars
                if descriptor["rank"] == ddp_rank
            )
            if value_sidecars
            else None
        )
        checkpoint_meta = {
            TRAINING_RANDOM_STATE_KEY: capture_training_random_state(step=completed_updates, device=device),
            "step": completed_updates,
            "phase": "chat_rl",
            "completed_updates": completed_updates,
            "checkpoint_kind": checkpoint_kind,
            "compute_dtype": str(COMPUTE_DTYPE),
            "rl_method": RL_METHOD,
            "policy_optimizer": policy_optimizer_contract,
            "process_reward_mode": args.process_reward_mode,
            "reward_source": args.reward_source,
            "reward_model_checkpoint": os.path.realpath(args.reward_model_checkpoint)
            if args.reward_model_checkpoint
            else "",
            "reward_model_weight": args.reward_model_weight,
            "reward_model_center": args.reward_model_center,
            "reward_model_reference": reward_model_reference,
            "sampler_contract": sampler_contract,
            "train_generation_sampling_contract": train_generation_sampling_contract,
            "evaluation_generation_sampling_contract": (evaluation_generation_sampling_contract),
            "value_head": {
                "enabled": value_head is not None,
                "value_loss_coef": args.value_loss_coef,
                "value_lr": args.value_lr,
                "state_sidecar": rank_sidecar,
                "sidecars": value_sidecars,
            },
            "model_config": model_config_kwargs,
            TOKENIZER_FINGERPRINT_KEY: meta[TOKENIZER_FINGERPRINT_KEY],
            "parent_checkpoint": parent_checkpoint,
            "reference_checkpoint": resolved_reference,
            "conversion_method": RL_METHOD,
            "training_contract": rl_training_contract,
            "task": args.task,
            "task_train": task_train_path,
            "task_val": task_val_path,
            "task_data_identity": task_data_identity,
            "user_config": user_config,
            "dataloader_state_dict": {
                "yield_index": rollout_batches_consumed,
                "resume_mode": "deterministic_replay",
                "batch_size": args.examples_per_step,
                "sequence_len": model.config.sequence_len,
                "sampler_contract": sampler_contract,
                "rollout_batches_consumed": rollout_batches_consumed,
                "trained_tokens": total_training_tokens_seen,
                "trained_examples": total_training_examples_seen,
                "sampled_response_tokens": total_sampled_response_tokens_seen,
            },
            "loop_state": {
                "completed_updates": completed_updates,
                "best_pass1": best_pass1,
                "best_pass1_step": best_pass1_step,
                "rollout_batches_consumed": rollout_batches_consumed,
                "total_training_tokens_seen": total_training_tokens_seen,
                "total_training_examples_seen": total_training_examples_seen,
                "total_sampled_response_tokens_seen": total_sampled_response_tokens_seen,
                "consecutive_zero_signal_batches": consecutive_zero_signal_batches,
                "current_kl_coef": current_kl_coef,
                "reward_overoptimization_monitor": (reward_overoptimization_monitor.state_dict()),
            },
            "early_stop": {
                "enabled": False,
                "patience": -1,
                "min_delta": 0.0,
                "bad_evals": 0,
                "triggered": stop_reason is not None,
                "stop_reason": stop_reason,
            },
        }
        if selection_metrics is not None:
            checkpoint_meta.update(
                {
                    "selection_metric": "pass@1",
                    "selection_value": float(selection_metrics["pass@1"]),
                    "selection_metrics": selection_metrics,
                    "selection_sampling_contract": (evaluation_generation_sampling_contract),
                }
            )
        save_checkpoint(
            checkpoint_dir,
            selector,
            model.state_dict(),
            optimizer.state_dict(),
            checkpoint_meta,
            rank=ddp_rank,
        )


    def maybe_save_best(metrics, completed_updates):
        """Persist the best policy, including the fresh step-zero baseline."""
        nonlocal best_pass1, best_pass1_step
        if metrics is None:
            return False
        score, selected_step, improved = update_best_pass1_state(
            metrics["pass@1"],
            completed_updates,
            best_score=best_pass1,
            best_step=best_pass1_step,
        )
        if not improved:
            return False
        best_pass1 = score
        best_pass1_step = selected_step
        save_rl_checkpoint(
            "best",
            completed_updates,
            "best",
            selection_metrics=metrics,
        )
        print0(
            f"Saved new RL best checkpoint at {completed_updates} updates "
            f"(held-out pass@1={score:.4f}) to {checkpoint_dir}"
        )
        return True


    wandb_run = (
        None
        if args.run == "dummy" or not master_process
        else wandb.init(project="nanochat-rl", name=args.run, config=user_config)
    )

    if wandb_run is not None:
        resources.callback(wandb_run.finish)

    def wandb_log(payload):
        if wandb_run is not None:
            wandb_run.log(payload)

    # A rollout batch can legitimately contain no reward contrast (for example, a
    # weak policy may answer every sparse-reward sample incorrectly). Such a
    # batch advances only the deterministic rollout cursor; it must never advance
    # an optimizer with momentum.
    completed_updates = start_step
    rollout_batch_index = rollout_batches_consumed
    last_evaluated_update = None
    last_numeric_checkpoint = start_step if args.resume else None
    reward_overoptimization_monitor = RewardOveroptimizationMonitor(
        window=args.reward_overoptimization_window,
        reward_gain_warn=args.reward_overoptimization_reward_gain_warn,
        quality_drop_warn=args.reward_overoptimization_quality_drop_warn,
        length_increase_warn=args.reward_overoptimization_length_increase_warn,
    )
    if saved_reward_overoptimization_monitor_state is not None:
        reward_overoptimization_monitor.load_state_dict(saved_reward_overoptimization_monitor_state)
    if args.resume and restore_training_random_state(meta, device=device):
        if meta.get("checkpoint_kind") == "best":
            last_evaluated_update = start_step
    while completed_updates < num_steps:
        update_index = completed_updates
        if update_index % args.eval_every == 0 and last_evaluated_update != update_index:
            maybe_save_best(evaluate_policy(update_index), update_index)
            last_evaluated_update = update_index

        rollout_batch_index = rollout_batches_consumed
        model.zero_grad(set_to_none=True)
        if value_optimizer is not None:
            value_optimizer.zero_grad(set_to_none=True)
        mixed_rewards_pre_normalization = []
        training_rewards_list = []
        outcome_scores = []
        process_scores = []
        verifier_reward_scores = []
        reward_model_scores_used_for_mixing = []
        raw_reward_model_scores = []
        sequence_lengths = []
        completion_lengths = []
        trajectory_counts = [0] * 5
        informative_groups = 0
        effective_signal_groups = 0
        extra_rollout_groups = 0
        exhausted_dynamic_slots = 0
        local_valid_tokens = torch.zeros((), dtype=torch.long, device=device)
        local_replay_valid_tokens = torch.zeros((), dtype=torch.long, device=device)
        local_sampled_log_ratio_sum = torch.zeros((), dtype=torch.float, device=device)
        local_approximate_kl_sum = torch.zeros((), dtype=torch.float, device=device)
        local_value_loss_sum = torch.zeros((), dtype=torch.float, device=device)
        local_value_loss_count = torch.zeros((), dtype=torch.long, device=device)
        rollout_buffer = RolloutBuffer()
        model.eval()
        for example_step in range(examples_per_rank):
            global_draw_index = (
                rollout_batch_index * args.examples_per_step
                + ddp_rank * examples_per_rank
                + example_step
            )
            draw_start = global_draw_index * (args.dynamic_sampling_retries + 1)
            for retry in range(args.dynamic_sampling_retries + 1):
                rollout = get_rollout(draw_start + retry)
                if rollout[-1]["has_advantage_signal"]:
                    break
            extra_rollout_groups += retry
            exhausted_dynamic_slots += int(
                args.dynamic_sampling_retries > 0 and not rollout[-1]["has_advantage_signal"]
            )
            (
                inputs_all,
                targets_all,
                rewards_all,
                advantages_all,
                sampling_logprobs_all,
                process_token_credits_all,
                rollout_quality,
            ) = rollout
            valid_mask_all = targets_all >= 0
            with torch.no_grad():
                if value_head is not None:
                    baseline_values_all = sequence_values(inputs_all, valid_mask_all).float()
                    returns_all, advantages_all = returns_and_advantages_from_values(
                        rewards_all.float(),
                        baseline_values_all,
                        mode=args.advantage_normalization,
                    )
                else:
                    returns_all = rewards_all.detach()
            rollout_buffer.append(
                RolloutBatch(
                    inputs=inputs_all,
                    targets=targets_all,
                    rewards=rewards_all,
                    advantages=advantages_all,
                    valid_mask=valid_mask_all,
                    returns=returns_all.detach(),
                    sampling_logprobs=sampling_logprobs_all,
                    process_token_credits=process_token_credits_all,
                )
            )
            local_valid_tokens += valid_mask_all.sum().detach()
            example_has_effective_signal = has_effective_policy_signal(
                add_process_token_credits(advantages_all, process_token_credits_all),
                valid_mask_all,
            )
            mixed_rewards_pre_normalization.append(
                rollout_quality["mean_mixed_reward_pre_normalization"]
            )
            training_rewards_list.append(rollout_quality["mean_training_reward"])
            outcome_scores.append(rollout_quality["mean_outcome_score"])
            process_scores.append(rollout_quality["mean_process_score"])
            verifier_reward_scores.append(rollout_quality["mean_verifier_reward"])
            if rollout_quality["mean_reward_model_score_used_for_mixing"] is not None:
                reward_model_scores_used_for_mixing.append(
                    rollout_quality["mean_reward_model_score_used_for_mixing"]
                )
            if rollout_quality["mean_raw_reward_model_score"] is not None:
                raw_reward_model_scores.append(rollout_quality["mean_raw_reward_model_score"])
            sequence_lengths.append(rollout_quality["mean_sequence_tokens"])
            completion_lengths.append(rollout_quality["mean_completion_tokens"])
            trajectory_counts = [
                total + count
                for total, count in zip(trajectory_counts, rollout_quality["trajectory_counts"])
            ]
            informative_groups += int(rollout_quality["has_advantage_signal"])
            effective_signal_groups += int(example_has_effective_signal)

        global_valid_tokens = local_valid_tokens.clone()
        global_replay_sequences = torch.tensor(
            len(rollout_buffer),
            dtype=torch.long,
            device=device,
        )
        if ddp:
            dist.all_reduce(global_valid_tokens, op=dist.ReduceOp.SUM)
            dist.all_reduce(global_replay_sequences, op=dist.ReduceOp.SUM)
        global_valid_token_count = int(global_valid_tokens.item())
        if global_valid_token_count <= 0:
            raise RuntimeError("RL rollout has no supervised response tokens")
        if global_replay_sequences.item() <= 0:
            raise RuntimeError("RL rollout buffer has no replay sequences")
        # Pre-normalize the token-level policy and sequence-level critic objectives
        # by their own global denominators. Both replicated policy backends and the
        # separate critic then share one explicit cross-rank gradient average.
        policy_gradient_scale = ddp_world_size / global_valid_token_count
        critic_gradient_scale = ddp_world_size / int(global_replay_sequences.item())
        replay_minibatch_size = args.rollout_minibatch_size or args.device_batch_size
        model.train()
        if value_head is not None:
            value_head.train()
        local_policy_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        loss_nonfinite = torch.zeros((), dtype=torch.bool, device=device)
        logprob_diff_sum = torch.zeros((), device=device, dtype=torch.float32)
        logprob_diff_max = torch.zeros_like(logprob_diff_sum)
        nonfinite_logprobs = torch.zeros((), device=device, dtype=torch.long)
        for batch in rollout_buffer.minibatches(replay_minibatch_size):
            logp = -model(
                batch.inputs,
                batch.targets,
                loss_reduction="none",
                loss_impl=args.loss_impl,
                loss_chunk_size=args.loss_chunk_size,
            ).view_as(batch.inputs)
            abs_diff = (logp.detach().float() - batch.sampling_logprobs).abs()
            finite = torch.isfinite(abs_diff)
            nonfinite_logprobs += (batch.valid_mask & ~finite).sum()
            abs_diff.masked_fill_(~(batch.valid_mask & finite), 0.0)
            logprob_diff_sum += abs_diff.sum()
            logprob_diff_max = torch.maximum(logprob_diff_max, abs_diff.amax())
            sampled_log_ratio = None
            approximate_kl = None
            effective_advantages = batch.advantages
            if reference_model is not None:
                reference_model.eval()
                with torch.no_grad():
                    ref_logp = -reference_model(
                        batch.inputs,
                        batch.targets,
                        loss_reduction="none",
                        loss_impl=args.loss_impl,
                        loss_chunk_size=args.loss_chunk_size,
                    ).view_as(batch.inputs)
                effective_advantages, sampled_log_ratio = kl_regularized_advantages(
                    batch.advantages,
                    logp,
                    ref_logp,
                    batch.valid_mask,
                    current_kl_coef,
                )
                approximate_kl = token_level_approximate_kl(
                    logp,
                    ref_logp,
                    batch.valid_mask,
                )
            pg_obj, num_valid = token_level_policy_gradient_sum(
                logp,
                add_process_token_credits(effective_advantages, batch.process_token_credits),
                batch.valid_mask,
            )
            loss = -pg_obj * policy_gradient_scale
            value_loss_value = None
            if value_head is not None:
                values = sequence_values(batch.inputs, batch.valid_mask).float()
                value_loss_value = value_loss(values, batch.returns.float())
                loss = loss + args.value_loss_coef * value_loss_value * batch.size * critic_gradient_scale
                local_value_loss_sum += value_loss_value.detach().float() * batch.size
                local_value_loss_count += batch.size
            local_replay_valid_tokens += num_valid.detach()
            if sampled_log_ratio is not None:
                local_sampled_log_ratio_sum += (
                    sampled_log_ratio.detach().float() * num_valid.detach().float()
                )
                local_approximate_kl_sum += (
                    approximate_kl.detach().float() * num_valid.detach().float()
                )
            loss_nonfinite.logical_or_(~torch.isfinite(loss.detach()))
            loss.backward()
            local_policy_loss_sum -= pg_obj.detach().float()

        audit_metrics = summarize_sampling_logprob_audit(
            logprob_diff_sum, logprob_diff_max, nonfinite_logprobs, global_valid_token_count, ddp=ddp
        )
        nonfinite_count = audit_metrics["sampling_logprob_nonfinite_count"]
        profile.write(
            "sampling_logprob_audit",
            step=update_index,
            rollout_batch=rollout_batch_index,
            **audit_metrics,
        )
        if nonfinite_count:
            wandb_log({"step": update_index, "rollout_batch": rollout_batch_index, **audit_metrics})
            raise RuntimeError(
                f"RL sampling log probability audit found {nonfinite_count} non-finite token positions"
            )
        audit_summary = (
            f" | Sampling logprob diff max={audit_metrics['sampling_logprob_max_abs_diff']:.3g}"
            f" mean={audit_metrics['sampling_logprob_mean_abs_diff']:.3g}"
            f" tokens={global_valid_token_count}"
        )

        global_replay_valid_tokens = local_replay_valid_tokens.clone()
        global_informative_groups = torch.tensor(informative_groups, dtype=torch.long, device=device)
        global_effective_signal_groups = torch.tensor(
            effective_signal_groups,
            dtype=torch.long,
            device=device,
        )
        global_sampled_log_ratio_sum = local_sampled_log_ratio_sum.clone()
        global_approximate_kl_sum = local_approximate_kl_sum.clone()
        global_value_loss_sum = local_value_loss_sum.clone()
        global_value_loss_count = local_value_loss_count.clone()
        if ddp:
            dist.all_reduce(global_replay_valid_tokens, op=dist.ReduceOp.SUM)
            dist.all_reduce(global_informative_groups, op=dist.ReduceOp.SUM)
            dist.all_reduce(global_effective_signal_groups, op=dist.ReduceOp.SUM)
            if reference_model is not None:
                dist.all_reduce(global_sampled_log_ratio_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(global_approximate_kl_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(global_value_loss_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(global_value_loss_count, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_policy_loss_sum, op=dist.ReduceOp.SUM)

        rollout_batches_consumed += 1
        total_sampled_response_tokens_seen += global_valid_token_count
        if all_ranks_nonfinite(
            loss_nonfinite
            | ~torch.isfinite(local_policy_loss_sum)
            | ~torch.isfinite(global_value_loss_sum)
            | has_nonfinite_grad(),
            device=device,
            distributed=ddp,
        ):
            raise FloatingPointError(
                f"non-finite RL loss/gradient synchronized at update {update_index}"
            )
        # Standard AdamW has no implicit collective, and the critic always uses a
        # separate AdamW. Average both policy and critic gradients explicitly. Muon
        # receives the returned flag so its step does not reduce them a second time.
        gradients_are_synchronized = average_policy_and_critic_gradients()
        global_training_signal = has_nonzero_grad().to(dtype=torch.long)
        if ddp:
            dist.all_reduce(global_training_signal, op=dist.ReduceOp.MAX)
        global_replay_valid_token_count = int(global_replay_valid_tokens.item())
        if global_replay_valid_token_count <= 0:
            raise RuntimeError("RL update produced no replay tokens")
        if global_replay_valid_token_count != global_valid_token_count:
            raise RuntimeError("one-pass update token count differs from the sampled rollout")
        mean_policy_loss = (local_policy_loss_sum / global_replay_valid_tokens).item()
        mean_kl = (
            (global_approximate_kl_sum / global_replay_valid_tokens).item()
            if reference_model is not None
            else None
        )
        mean_sampled_log_ratio = (
            (global_sampled_log_ratio_sum / global_replay_valid_tokens).item()
            if reference_model is not None
            else None
        )
        mean_value_loss = (
            (global_value_loss_sum / global_value_loss_count).item()
            if global_value_loss_count.item() > 0
            else None
        )

        mean_mixed_reward_pre_normalization = sum(mixed_rewards_pre_normalization) / len(
            mixed_rewards_pre_normalization
        )
        mean_training_reward = sum(training_rewards_list) / len(training_rewards_list)
        mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
        mean_completion_length = sum(completion_lengths) / len(completion_lengths)
        mean_outcome_score = sum(outcome_scores) / len(outcome_scores)
        mean_process_score = sum(process_scores) / len(process_scores)
        mean_verifier_reward = sum(verifier_reward_scores) / len(verifier_reward_scores)
        mean_reward_model_score_used_for_mixing = (
            sum(reward_model_scores_used_for_mixing) / len(reward_model_scores_used_for_mixing)
            if reward_model_scores_used_for_mixing
            else None
        )
        mean_raw_reward_model_score = (
            sum(raw_reward_model_scores) / len(raw_reward_model_scores)
            if raw_reward_model_scores
            else None
        )
        dynamic_counts = torch.tensor(
            [extra_rollout_groups, exhausted_dynamic_slots], dtype=torch.long, device=device,
        )
        if ddp and args.dynamic_sampling_retries:
            dist.all_reduce(dynamic_counts, op=dist.ReduceOp.SUM)
        extra_rollout_groups, exhausted_dynamic_slots = dynamic_counts.tolist()
        advantage_signal_rate = global_informative_groups.item() / args.examples_per_step
        effective_signal_rate = global_effective_signal_groups.item() / args.examples_per_step
        if ddp:
            means = torch.tensor(
                [
                    mean_mixed_reward_pre_normalization,
                    mean_training_reward,
                    mean_sequence_length,
                    mean_completion_length,
                    mean_outcome_score,
                    mean_process_score,
                    mean_verifier_reward,
                    mean_reward_model_score_used_for_mixing or 0.0,
                    mean_raw_reward_model_score or 0.0,
                ],
                dtype=torch.float,
                device=device,
            )
            dist.all_reduce(means, op=dist.ReduceOp.AVG)
            (
                mean_mixed_reward_pre_normalization,
                mean_training_reward,
                mean_sequence_length,
                mean_completion_length,
                mean_outcome_score,
                mean_process_score,
                mean_verifier_reward,
                mean_reward_model_score_used_for_mixing_value,
                mean_raw_reward_model_score_value,
            ) = means.tolist()
            mean_reward_model_score_used_for_mixing = (
                mean_reward_model_score_used_for_mixing_value
                if reward_model_scores_used_for_mixing
                else None
            )
            mean_raw_reward_model_score = (
                mean_raw_reward_model_score_value if raw_reward_model_scores else None
            )

        if ddp:
            global_trajectory_counts = torch.tensor(trajectory_counts, dtype=torch.long, device=device)
            dist.all_reduce(global_trajectory_counts, op=dist.ReduceOp.SUM)
            trajectory_counts = global_trajectory_counts.tolist()
        eos_count, eot_count, max_tokens_count, other_stop_count, truncated_pass_count = trajectory_counts
        trajectory_metrics = {
            "terminated_by_eos_count": eos_count,
            "terminated_by_eot_count": eot_count,
            "truncated_by_max_tokens_count": max_tokens_count,
            "other_stop_count": other_stop_count,
            "dynamic_sampling_extra_groups": extra_rollout_groups,
            "dynamic_sampling_exhausted_slots": exhausted_dynamic_slots,
            "truncated_verifier_pass_count": truncated_pass_count,
            "rollout_truncation_rate": max_tokens_count / (args.examples_per_step * args.num_samples),
        }

        if not bool(global_training_signal.item()):
            model.zero_grad(set_to_none=True)
            if value_optimizer is not None:
                value_optimizer.zero_grad(set_to_none=True)
            consecutive_zero_signal_batches += 1
            wandb_log(
                {
                    "step": update_index,
                    "rollout_batch": rollout_batch_index,
                    **trajectory_metrics,
                    **audit_metrics,
                    "zero_signal_batch_skipped": 1,
                    "consecutive_zero_signal_batches": consecutive_zero_signal_batches,
                    "reward": mean_mixed_reward_pre_normalization,
                    "mixed_reward_pre_normalization": (mean_mixed_reward_pre_normalization),
                    "outcome_accuracy": mean_outcome_score,
                    "sampled_response_tokens": global_valid_token_count,
                    "kl_to_reference": mean_kl,
                    "sampled_log_ratio_to_reference": mean_sampled_log_ratio,
                }
            )
            profile.write(
                "zero_signal_batch",
                step=update_index,
                rollout_batch=rollout_batch_index,
                rl_method=RL_METHOD,
                process_reward_mode=args.process_reward_mode,
                consecutive_zero_signal_batches=consecutive_zero_signal_batches,
                reward=mean_mixed_reward_pre_normalization,
                mixed_reward_pre_normalization=(mean_mixed_reward_pre_normalization),
                outcome_accuracy=mean_outcome_score,
                process_verification_score=mean_process_score,
                sampled_response_tokens=global_valid_token_count,
                **trajectory_metrics,
                kl_to_reference=mean_kl,
                sampled_log_ratio_to_reference=mean_sampled_log_ratio,
            )
            print0(
                f"Skipped rollout batch {rollout_batch_index}: no policy/KL/critic gradient "
                f"signal ({consecutive_zero_signal_batches}/"
                f"{args.max_consecutive_zero_signal_batches} consecutive); optimizer unchanged"
                f"{audit_summary}"
            )
            if args.adaptive_kl and mean_kl is not None:
                previous_kl_coef = current_kl_coef
                current_kl_coef = adaptive_kl_update(
                    current_kl_coef,
                    mean_kl,
                    target_kl=args.target_kl,
                    horizon=args.kl_horizon,
                    batch_multiplier=max(1, args.examples_per_step * args.num_samples),
                    min_coef=args.min_kl_coef,
                    max_coef=args.max_kl_coef,
                )
                wandb_log(
                    {
                        "step": update_index,
                        "kl_coef_before": previous_kl_coef,
                        "kl_coef_after": current_kl_coef,
                    }
                )
            if consecutive_zero_signal_batches >= args.max_consecutive_zero_signal_batches:
                raise RuntimeError(
                    "RL produced no policy, KL, or critic gradient signal for "
                    f"{consecutive_zero_signal_batches} consecutive rollout batches; "
                    "increase exploration/model quality or inspect the verifier and reward"
                )
            continue

        if global_valid_token_count <= 0:
            raise RuntimeError("RL update has gradient signal but no supervised response tokens")
        consecutive_zero_signal_batches = 0
        gradient_token_scale = policy_gradient_scale
        reward_hacking_report = None
        reward_trend_report = None
        if mean_raw_reward_model_score is not None:
            reward_hacking_report = reward_overoptimization_report(
                reward_mean=mean_raw_reward_model_score,
                # Pairwise RM scores have no calibrated absolute zero. Group
                # centering must not turn zero into a fabricated raw-score baseline.
                reference_reward_mean=None,
                verifier_score_mean=mean_verifier_reward,
                kl_mean=mean_kl,
                kl_warn=(2.0 * args.target_kl if args.target_kl > 0 else None),
            )
            reward_trend_report = reward_overoptimization_monitor.update(
                {
                    "step": update_index,
                    "raw_reward_model_score": mean_raw_reward_model_score,
                    "reward_model_score_used_for_mixing": (mean_reward_model_score_used_for_mixing),
                    "outcome_accuracy": mean_outcome_score,
                    "verifier_reward": mean_verifier_reward,
                    "process_verification_score": mean_process_score,
                    "completion_length": mean_completion_length,
                    "kl_to_reference": mean_kl,
                    "sampled_log_ratio_to_reference": mean_sampled_log_ratio,
                }
            )
        kl_summary = (
            ""
            if mean_kl is None
            else (
                f" | approx_KL(ref): {mean_kl:.6f}"
                f" | sampled_log_ratio(ref): {mean_sampled_log_ratio:.6f}"
            )
        )
        rm_summary = (
            ""
            if mean_reward_model_score_used_for_mixing is None
            else (f" | RM_score_used_for_mixing: {mean_reward_model_score_used_for_mixing:.4f}")
        )
        raw_rm_summary = (
            ""
            if mean_raw_reward_model_score is None
            else f" | raw_RM: {mean_raw_reward_model_score:.4f}"
        )
        value_summary = "" if mean_value_loss is None else f" | value_loss: {mean_value_loss:.6f}"
        hacking_summary = (
            ""
            if reward_hacking_report is None or reward_hacking_report["status"] == "ok"
            else f" | reward_hacking: {','.join(reward_hacking_report['warnings'])}"
        )
        trend_summary = (
            ""
            if reward_trend_report is None
            or reward_trend_report["status"] in {"ok", "insufficient_data"}
            else f" | reward_trend: {','.join(reward_trend_report['warnings'])}"
        )
        print0(
            f"Update {update_index}/{num_steps} "
            f"| Mixed reward (pre-normalization): {mean_mixed_reward_pre_normalization} "
            f"| Training reward: {mean_training_reward:.4f} | Policy loss: {mean_policy_loss:.6f} "
            f"| Outcome: {mean_outcome_score:.4f} | Process: {mean_process_score:.4f} "
            f"| Verifier reward: {mean_verifier_reward:.4f}{rm_summary}{raw_rm_summary} "
            f"| Advantage signal: {advantage_signal_rate:.4f} "
            f"| Effective signal: {effective_signal_rate:.4f} "
            f"| Average completion length: {mean_completion_length:.2f}"
            f"{kl_summary}{value_summary}{hacking_summary}{trend_summary}{audit_summary}"
        )
        log_payload = {
            **trajectory_metrics,
            **audit_metrics,
            "step": update_index,
            "rollout_batch": rollout_batch_index,
            "mixed_reward_pre_normalization": (mean_mixed_reward_pre_normalization),
            "training_reward": mean_training_reward,
            "sequence_length": mean_sequence_length,
            "completion_length": mean_completion_length,
            "outcome_accuracy": mean_outcome_score,
            "process_verification_score": mean_process_score,
            "verifier_reward": mean_verifier_reward,
            "advantage_signal_rate": advantage_signal_rate,
            "effective_signal_rate": effective_signal_rate,
            "sampled_response_tokens": global_valid_token_count,
            "replay_response_tokens": global_replay_valid_token_count,
            "gradient_token_scale": gradient_token_scale,
            "critic_sequence_scale": (critic_gradient_scale if value_head is not None else None),
            "zero_signal_batch_skipped": 0,
        }
        if mean_kl is not None:
            log_payload["kl_to_reference"] = mean_kl
            log_payload["sampled_log_ratio_to_reference"] = mean_sampled_log_ratio
            log_payload["kl_coef"] = current_kl_coef
        if mean_reward_model_score_used_for_mixing is not None:
            log_payload["reward_model_score_used_for_mixing"] = mean_reward_model_score_used_for_mixing
        if mean_raw_reward_model_score is not None:
            log_payload["raw_reward_model_score"] = mean_raw_reward_model_score
        if reward_hacking_report is not None:
            log_payload["reward_overoptimization_status"] = reward_hacking_report["status"]
            log_payload["reward_overoptimization_warning_count"] = len(
                reward_hacking_report["warnings"]
            )
            log_payload["reward_overoptimization_warnings"] = ",".join(
                reward_hacking_report["warnings"]
            )
            if reward_hacking_report["reward_delta"] is not None:
                log_payload["raw_reward_model_delta_from_reference"] = reward_hacking_report[
                    "reward_delta"
                ]
        if reward_trend_report is not None:
            log_payload["reward_overoptimization_trend_status"] = reward_trend_report["status"]
            log_payload["reward_overoptimization_trend_warning_count"] = len(
                reward_trend_report["warnings"]
            )
            log_payload["reward_overoptimization_trend_warnings"] = ",".join(
                reward_trend_report["warnings"]
            )
            log_payload["reward_overoptimization_stop_recommended"] = int(
                bool(reward_trend_report["stop_recommended"])
            )
            if "reward_gain" in reward_trend_report:
                log_payload["reward_overoptimization_trend_reward_gain"] = reward_trend_report[
                    "reward_gain"
                ]
                log_payload["reward_overoptimization_trend_quality_drop"] = reward_trend_report[
                    "quality_drop_from_best"
                ]
        if mean_value_loss is not None:
            log_payload["value_loss"] = mean_value_loss
        wandb_log(log_payload)
        if profile.should_log(update_index, args.profile_every):
            profile.write(
                "update",
                rl_method=RL_METHOD,
                process_reward_mode=args.process_reward_mode,
                **log_payload,
            )
        if (
            args.fail_on_reward_overoptimization
            and reward_trend_report is not None
            and reward_trend_report["stop_recommended"]
        ):
            stop_reason = "reward_overoptimization stop gate triggered: " + ",".join(
                reward_trend_report["warnings"]
            )
            if completed_updates != last_numeric_checkpoint:
                save_rl_checkpoint(
                    completed_updates, completed_updates, "reward_overoptimization_stop",
                    stop_reason=stop_reason,
                )
            profile.write("reward_overoptimization_stop", step=completed_updates, reason=stop_reason)
            raise RuntimeError(stop_reason)

        lrm = get_lr_multiplier(update_index)
        policy_group_lrs = apply_lr_multiplier(optimizer.param_groups, lrm, base_key="base_lr")
        value_group_lrs = (
            apply_lr_multiplier(value_optimizer.param_groups, lrm, base_key="base_lr")
            if value_optimizer is not None
            else None
        )
        grad_norm = None
        if args.grad_clip_norm > 0:
            grad_norm, bad_grad = clip_grad_norm_and_check_(trainable_parameters(), args.grad_clip_norm)
        else:
            bad_grad = has_nonfinite_grad()
        if all_ranks_nonfinite(bad_grad, device=device, distributed=ddp):
            raise FloatingPointError(
                f"non-finite RL loss/gradient synchronized at update {update_index}"
            )
        if grad_norm is not None:
            wandb_log({"step": update_index, "grad_norm": grad_norm.item()})
        if args.optimizer_impl == "adamw":
            optimizer.step()
        else:
            optimizer.step(gradients_are_synchronized=gradients_are_synchronized)
        if value_optimizer is not None:
            value_optimizer.step()
        model.zero_grad(set_to_none=True)
        if value_optimizer is not None:
            value_optimizer.zero_grad(set_to_none=True)
        if args.adaptive_kl and mean_kl is not None:
            previous_kl_coef = current_kl_coef
            current_kl_coef = adaptive_kl_update(
                current_kl_coef,
                mean_kl,
                target_kl=args.target_kl,
                horizon=args.kl_horizon,
                batch_multiplier=max(1, args.examples_per_step * args.num_samples),
                min_coef=args.min_kl_coef,
                max_coef=args.max_kl_coef,
            )
            wandb_log(
                {
                    "step": update_index,
                    "kl_coef_before": previous_kl_coef,
                    "kl_coef_after": current_kl_coef,
                }
            )

        completed_updates += 1
        if profile.should_log(completed_updates, args.profile_every, last_step=completed_updates == num_steps):
            profile.write(
                "optimizer_step",
                step=completed_updates,
                lrm=lrm,
                optimizer_group_lrs=policy_group_lrs,
                value_optimizer_group_lrs=value_group_lrs,
            )
        total_training_tokens_seen += global_valid_token_count
        total_training_examples_seen += args.examples_per_step
        wandb_log({"step": completed_updates, "lrm": lrm})
        is_final_update = completed_updates == num_steps
        if is_final_update:
            # Evaluate and update best-selection state before publishing the final
            # numeric checkpoint, so its loop metadata describes the fully
            # evaluated policy rather than the previous evaluation boundary.
            maybe_save_best(evaluate_policy(completed_updates), completed_updates)
            last_evaluated_update = completed_updates
        if completed_updates % args.save_every == 0 or is_final_update:
            checkpoint_kind = "last" if is_final_update else "periodic"
            save_rl_checkpoint(completed_updates, completed_updates, checkpoint_kind)
            last_numeric_checkpoint = completed_updates
            print0(f"Saved RL {checkpoint_kind} checkpoint to {checkpoint_dir}")

    profile_final_metrics.update(
        completed_updates=completed_updates,
        rollout_batches_consumed=rollout_batches_consumed,
        total_training_tokens_seen=total_training_tokens_seen,
        total_training_examples_seen=total_training_examples_seen,
        total_sampled_response_tokens_seen=total_sampled_response_tokens_seen,
        consecutive_zero_signal_batches=consecutive_zero_signal_batches,
        peak_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    )


if __name__ == "__main__":
    with ExitStack() as resources:
        main(resources)
