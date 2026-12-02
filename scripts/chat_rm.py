"""Train a scalar reward model on local chosen/rejected preference pairs."""

import argparse
import math
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import random
import sys
import time

import torch

from nanochat.checkpoint_manager import (
    RESOLVED_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    load_model,
    parse_checkpoint_step,
    serialize_gpt_config,
)
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init, print0
from nanochat.data_integrity import (
    local_data_content_identity,
    validate_local_data_content_identity,
)
from tools.hardware_presets.hardware_optimizations import (
    HARDWARE_PRESETS,
    apply_post_training_hardware_defaults,
    apply_post_training_optimizer_defaults,
)
from nanochat.paths import get_base_dir
from nanochat.preference import build_preference_batch
from nanochat.reward_model import (
    RewardModel,
    load_reward_checkpoint_payload_cpu,
    restore_reward_training_checkpoint_states,
    reward_pair_loss,
)
from nanochat.reward_model_eval import reward_pair_metrics
from nanochat.training_runtime import nonfinite_grad_flag, resolve_adamw_fused_bool
from nanochat.training_validation import require_finite_nonnegative
from tasks.preference import (
    LocalPreferenceDataset,
    require_disjoint_preference_prompts,
)

RM_SCHEMA = "nanochat.reward_model_checkpoint.v1"
RM_TRAINING_STATE_SCHEMA = "nanochat.reward_model_training_state.v2"


def batch_examples(dataset, indices, start, count):
    selected = indices[start : start + count]
    if not selected:
        return []
    return [dataset.get_example(index) for index in selected]


def reward_checkpoint_is_better(
    val_loss,
    val_accuracy,
    *,
    best_val_loss,
    best_accuracy,
):
    """Prefer continuous validation loss, using accuracy only as a tie-break."""
    for name, value in (
        ("val_loss", val_loss),
        ("val_accuracy", val_accuracy),
        ("best_accuracy", best_accuracy),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be finite")
    if (
        isinstance(best_val_loss, bool)
        or not isinstance(best_val_loss, (int, float))
        or math.isnan(float(best_val_loss))
    ):
        raise ValueError("best_val_loss must be numeric and not NaN")
    return float(val_loss) < float(best_val_loss) or (
        float(val_loss) == float(best_val_loss) and float(val_accuracy) > float(best_accuracy)
    )


@torch.no_grad()
def evaluate_reward_model(
    model,
    tokenizer,
    dataset,
    *,
    max_seq_len,
    examples_per_step,
    max_examples,
    allow_response_truncation,
    device,
    calibration_bins=10,
    margin=0.0,
    pinned_host_transfer=False,
):
    model.eval()
    total = min(
        dataset.num_examples(), max_examples if max_examples > 0 else dataset.num_examples()
    )
    losses = []
    chosen_rewards = []
    rejected_rewards = []
    cursor = 0
    while cursor < total:
        examples = [
            dataset.get_example(i) for i in range(cursor, min(total, cursor + examples_per_step))
        ]
        batch = build_preference_batch(
            tokenizer,
            examples,
            max_seq_len=max_seq_len,
            device=device,
            allow_response_truncation=allow_response_truncation,
            pinned_host_transfer=pinned_host_transfer,
        )
        result = reward_pair_loss(model, batch, margin=margin)
        if not bool(torch.isfinite(result.loss.detach()).item()):
            raise FloatingPointError("non-finite RM validation loss")
        losses.append(float(result.loss.item()) * len(examples))
        chosen_rewards.append(result.chosen_rewards.detach().cpu())
        rejected_rewards.append(result.rejected_rewards.detach().cpu())
        cursor += len(examples)
    denom = max(total, 1)
    pair_metrics = reward_pair_metrics(
        torch.cat(chosen_rewards),
        torch.cat(rejected_rewards),
        num_bins=calibration_bins,
        target_margin=margin,
    )
    model.train()
    return {
        "loss": sum(losses) / denom,
        **pair_metrics,
    }


def save_reward_checkpoint(
    path,
    model,
    optimizer,
    *,
    meta,
    step,
    metrics,
    config,
    training_contract,
    training_state,
):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "schema": RM_SCHEMA,
        "step": int(step),
        "created_at": time.time(),
        "source_checkpoint": meta.get(RESOLVED_CHECKPOINT_KEY),
        TOKENIZER_FINGERPRINT_KEY: meta[TOKENIZER_FINGERPRINT_KEY],
        "model_config": serialize_gpt_config(model.gpt.config),
        "training_config": dict(config),
        "training_contract": dict(training_contract),
        "training_state": dict(training_state),
        "metrics": dict(metrics),
        "gpt_state_dict": model.gpt.state_dict(),
        "reward_head_state_dict": model.reward_head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
    }
    tmp = path + f".tmp.{os.getpid()}"
    try:
        with open(tmp, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def reward_training_contract(
    args,
    *,
    max_seq_len,
    resolved_hardware_preset,
    fused_adamw,
    train_data_identity,
    val_data_identity,
):
    """Fields that must remain stable for an optimizer-compatible RM resume."""
    return {
        "schema": "nanochat.reward_model_training_contract.v1",
        "model_source": args.model_source,
        "model_tag": args.model_tag,
        "model_step": args.model_step,
        "preference_format": args.preference_format,
        "train_data_identity": train_data_identity,
        "val_data_identity": val_data_identity,
        "seed": args.seed,
        "examples_per_step": args.examples_per_step,
        "device_batch_size": args.device_batch_size,
        "max_seq_len": max_seq_len,
        "allow_response_truncation": args.allow_response_truncation,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "margin": args.margin,
        "resolved_hardware_preset": resolved_hardware_preset,
        "fused_adamw": fused_adamw,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reward model training on preference pairs")
    parser.add_argument(
        "--model-source", default="sft", choices=["base", "mid", "sft", "dpo", "rl"]
    )
    parser.add_argument("--model-tag", default=None)
    parser.add_argument("--model-step", type=parse_checkpoint_step, default=None)
    parser.add_argument("--preference-train", required=True)
    parser.add_argument("--preference-val", default="")
    parser.add_argument(
        "--preference-format",
        default="auto",
        choices=["auto", "messages", "prompt", "prompt_completion"],
    )
    parser.add_argument(
        "--output",
        default="",
        help="RM checkpoint path; default writes under NANOCHAT_BASE_DIR/reward_models",
    )
    parser.add_argument("--device-type", default="", choices=["", "cuda", "cpu", "mps"])
    parser.add_argument(
        "--hardware-preset",
        default="off",
        choices=HARDWARE_PRESETS,
        help="explicit GPU optimization preset; off is portable, auto resolves A800/A100 from CUDA device name",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="compile the reward model with torch.compile; default follows --hardware-preset",
    )
    parser.add_argument(
        "--compile-mode",
        choices=COMPILE_MODES,
        default="default",
        help="torch.compile runtime mode",
    )
    parser.add_argument(
        "--adamw-fused",
        choices=["off", "on", "auto"],
        default=None,
        help="standard AdamW fused CUDA policy; default follows --hardware-preset",
    )
    parser.add_argument(
        "--pinned-host-transfer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="stage CPU-built preference batches in pinned memory before CUDA transfer",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--num-iterations", type=int, default=-1)
    parser.add_argument("--examples-per-step", type=int, default=16)
    parser.add_argument("--device-batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--allow-response-truncation", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-examples", type=int, default=256)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from --output (or its default path)",
    )
    parser.add_argument(
        "--resume-from",
        default="",
        help="resume from an explicit RM checkpoint path",
    )
    args = parser.parse_args(argv)
    cli_tokens = sys.argv[1:] if argv is None else list(argv)
    cli_flags = {token.split("=", 1)[0] for token in cli_tokens if token.startswith("--")}
    args.optimizer_impl = "adamw"
    provisional_device_type = (
        autodetect_device_type() if args.device_type == "" else args.device_type
    )
    hardware_defaults = apply_post_training_hardware_defaults(
        args,
        cli_flags=cli_flags,
        device_type=provisional_device_type,
        supports_pinned_transfer=True,
    )
    apply_post_training_optimizer_defaults(
        args,
        hardware_defaults,
        cli_flags=cli_flags,
        device_type=provisional_device_type,
    )
    if args.adamw_fused is None:
        args.adamw_fused = "off"

    if args.num_epochs < 1:
        parser.error("--num-epochs must be positive")
    if args.num_iterations == 0 or args.num_iterations < -1:
        parser.error("--num-iterations must be -1 or positive")
    if args.examples_per_step < 1:
        parser.error("--examples-per-step must be positive")
    if args.device_batch_size < 1:
        parser.error("--device-batch-size must be positive")
    if args.examples_per_step % args.device_batch_size != 0:
        parser.error("--examples-per-step must be divisible by --device-batch-size")
    if args.max_seq_len is not None and args.max_seq_len < 4:
        parser.error("--max-seq-len must be at least 4")
    try:
        require_finite_nonnegative(args.learning_rate, "--learning-rate")
        require_finite_nonnegative(args.weight_decay, "--weight-decay")
        require_finite_nonnegative(args.margin, "--margin")
        if args.learning_rate == 0:
            raise ValueError("--learning-rate must be positive")
    except ValueError as exc:
        parser.error(str(exc))
    if args.eval_every < 0 or args.eval_examples < 0 or args.save_every < 0:
        parser.error("--eval-every, --eval-examples and --save-every must be non-negative")
    if args.calibration_bins < 1:
        parser.error("--calibration-bins must be positive")
    if args.resume and args.resume_from:
        parser.error("--resume and --resume-from are mutually exclusive")

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _ddp, ddp_rank, _local_rank, world_size, device = compute_init(device_type, seed=args.seed)
    if world_size != 1:
        raise SystemExit("chat_rm currently supports single-rank training only")
    if ddp_rank != 0:
        raise SystemExit("chat_rm must run on rank 0")

    data_identity_before_load = {
        "train": local_data_content_identity(args.preference_train),
        "val": (local_data_content_identity(args.preference_val) if args.preference_val else None),
    }
    train_data = LocalPreferenceDataset(args.preference_train, fmt=args.preference_format)
    val_data = (
        LocalPreferenceDataset(args.preference_val, fmt=args.preference_format)
        if args.preference_val
        else None
    )
    if val_data is not None:
        require_disjoint_preference_prompts(
            train_data.rows,
            val_data.rows,
            subject="RM",
        )
    data_identity_after_load = {
        "train": local_data_content_identity(args.preference_train),
        "val": (local_data_content_identity(args.preference_val) if args.preference_val else None),
    }
    if data_identity_after_load != data_identity_before_load:
        raise RuntimeError(
            "RM preference data changed while loading; refusing to bind the "
            "training contract to a different byte snapshot"
        )
    train_data_identity = data_identity_after_load["train"]
    val_data_identity = data_identity_after_load["val"]
    gpt, tokenizer, meta = load_model(
        args.model_source,
        device,
        phase="train",
        model_tag=args.model_tag,
        step=args.model_step,
    )
    model = RewardModel(gpt).to(device)
    model.train()
    max_seq_len = args.max_seq_len or model.config.sequence_len
    resolved_hardware_preset = hardware_defaults.resolved
    fused_adamw = resolve_adamw_fused_bool(
        args.adamw_fused,
        parameters=model.parameters(),
        device_type=device_type,
    )
    print0(
        f"Hardware preset: requested={args.hardware_preset} "
        f"resolved={resolved_hardware_preset} applied={hardware_defaults.applied} "
        f"fused_adamw={fused_adamw}"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=fused_adamw,
    )

    total_epoch_steps = math.ceil(train_data.num_examples() / args.examples_per_step)
    total_steps = (
        args.num_iterations if args.num_iterations > 0 else total_epoch_steps * args.num_epochs
    )
    output_path = args.output
    if not output_path:
        tag = args.model_tag or "default"
        output_path = os.path.join(get_base_dir(), "reward_models", f"{tag}_rm.pt")

    config = vars(args).copy()
    config["max_seq_len"] = max_seq_len
    config["total_steps"] = total_steps
    config["resolved_hardware_preset"] = resolved_hardware_preset
    config["hardware_preset_requested"] = hardware_defaults.requested
    config["hardware_preset_applied_defaults"] = hardware_defaults.applied
    config["fused_adamw"] = fused_adamw
    training_contract = reward_training_contract(
        args,
        max_seq_len=max_seq_len,
        resolved_hardware_preset=resolved_hardware_preset,
        fused_adamw=fused_adamw,
        train_data_identity=train_data_identity,
        val_data_identity=val_data_identity,
    )

    best_val_loss = float("inf")
    best_accuracy = -1.0
    best_step = None
    last_eval_step = None
    latest_val_metrics = None
    global_step = 0
    rng = random.Random(args.seed)
    indices = []
    cursor = 0
    resume_path = args.resume_from or (output_path if args.resume else "")
    if resume_path:
        if not os.path.isfile(resume_path):
            raise ValueError(f"RM resume checkpoint not found: {resume_path}")
        payload = load_reward_checkpoint_payload_cpu(resume_path)
        if not isinstance(payload, dict) or payload.get("schema") != RM_SCHEMA:
            raise ValueError(f"{resume_path}: unsupported RM checkpoint schema")
        if payload.get("source_checkpoint") != meta.get(RESOLVED_CHECKPOINT_KEY):
            raise ValueError("RM resume source checkpoint differs from runtime")
        if payload.get("model_config") != serialize_gpt_config(model.gpt.config):
            raise ValueError("RM resume model config differs from runtime")
        saved_contract = payload.get("training_contract")
        if not isinstance(saved_contract, dict):
            raise ValueError(
                "RM resume checkpoint has no authenticated training contract; start a new run"
            )
        validate_local_data_content_identity(
            saved_contract.get("train_data_identity"),
            train_data_identity,
            source="RM training data",
        )
        validate_local_data_content_identity(
            saved_contract.get("val_data_identity"),
            val_data_identity,
            source="RM validation data",
        )
        if saved_contract != training_contract:
            raise ValueError(
                "RM resume training contract differs from runtime: "
                f"checkpoint={saved_contract!r}, runtime={training_contract!r}"
            )
        state = payload.pop("training_state", None)
        if not isinstance(state, dict) or state.get("schema") != RM_TRAINING_STATE_SCHEMA:
            raise ValueError("RM resume checkpoint has no supported deterministic training state")
        saved_step = payload.get("step")
        if (
            isinstance(saved_step, bool)
            or not isinstance(saved_step, int)
            or saved_step < 0
            or state.get("global_step") != saved_step
        ):
            raise ValueError("RM resume checkpoint step/state mismatch")
        saved_indices = state.get("indices")
        saved_cursor = state.get("cursor")
        expected_indices = set(range(train_data.num_examples()))
        if (
            not isinstance(saved_indices, list)
            or len(saved_indices) != train_data.num_examples()
            or any(isinstance(index, bool) or not isinstance(index, int) for index in saved_indices)
            or set(saved_indices) != expected_indices
        ):
            raise ValueError("RM resume indices are not a permutation of the dataset")
        if (
            isinstance(saved_cursor, bool)
            or not isinstance(saved_cursor, int)
            or not 0 <= saved_cursor <= len(saved_indices)
        ):
            raise ValueError("RM resume cursor is invalid")
        if not isinstance(state.get("python_rng_state"), tuple):
            raise ValueError("RM resume Python RNG state is invalid")
        restore_reward_training_checkpoint_states(model, optimizer, payload)
        payload.clear()
        del payload
        del saved_contract
        rng.setstate(state["python_rng_state"])
        torch_rng_state = state.get("torch_rng_state")
        if not isinstance(torch_rng_state, torch.Tensor):
            raise ValueError("RM resume torch RNG state is invalid")
        torch.set_rng_state(torch_rng_state.cpu())
        cuda_rng_states = state.get("cuda_rng_states")
        if device_type == "cuda":
            if not isinstance(cuda_rng_states, list):
                raise ValueError("RM resume CUDA RNG states are invalid")
            torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in cuda_rng_states])
        del torch_rng_state
        del cuda_rng_states
        global_step = saved_step
        saved_best_val_loss = state.get("best_val_loss")
        best_val_loss = float("inf") if saved_best_val_loss is None else float(saved_best_val_loss)
        if best_val_loss < 0.0 or math.isnan(best_val_loss):
            raise ValueError("RM resume best_val_loss is invalid")
        best_accuracy = float(state.get("best_accuracy", -1.0))
        if not math.isfinite(best_accuracy) or best_accuracy < -1.0 or best_accuracy > 1.0:
            raise ValueError("RM resume best_accuracy is invalid")
        best_step = state.get("best_step")
        if best_step is not None and (
            isinstance(best_step, bool)
            or not isinstance(best_step, int)
            or not 0 <= best_step <= global_step
        ):
            raise ValueError("RM resume best_step is invalid")
        last_eval_step = state.get("last_eval_step")
        latest_val_metrics = state.get("latest_val_metrics")
        if last_eval_step is not None and (
            isinstance(last_eval_step, bool)
            or not isinstance(last_eval_step, int)
            or not 0 <= last_eval_step <= global_step
        ):
            raise ValueError("RM resume last_eval_step is invalid")
        if (last_eval_step is None) != (latest_val_metrics is None):
            raise ValueError("RM resume validation cursor/metrics are inconsistent")
        if latest_val_metrics is not None:
            if not isinstance(latest_val_metrics, dict):
                raise ValueError("RM resume latest_val_metrics must be a mapping")
            for key in ("loss", "accuracy"):
                value = latest_val_metrics.get(key)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(f"RM resume latest_val_metrics.{key} must be finite")
        del state
        indices = saved_indices
        cursor = saved_cursor
        if global_step >= total_steps:
            raise ValueError(
                f"RM resume step {global_step} must be below total step horizon {total_steps}"
            )
        print0(f"Resuming reward model from step {global_step}: {resume_path}")

    checkpoint_model = model
    if args.compile:
        compile_kwargs = {"dynamic": False}
        if args.compile_mode != "default":
            compile_kwargs["mode"] = args.compile_mode
        checkpoint_model.gpt.prepare_context(max_seq_len)
        model = torch.compile(model, **compile_kwargs)
        print0(f"torch.compile enabled for RM: mode={args.compile_mode}")
    else:
        print0("torch.compile disabled for RM")

    def training_state():
        return {
            "schema": RM_TRAINING_STATE_SCHEMA,
            "global_step": global_step,
            "indices": list(indices),
            "cursor": cursor,
            "best_val_loss": (None if not math.isfinite(best_val_loss) else best_val_loss),
            "best_accuracy": best_accuracy,
            "best_step": best_step,
            "last_eval_step": last_eval_step,
            "latest_val_metrics": (
                None if latest_val_metrics is None else dict(latest_val_metrics)
            ),
            "python_rng_state": rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": (torch.cuda.get_rng_state_all() if device_type == "cuda" else None),
        }

    while global_step < total_steps:
        if cursor >= len(indices):
            indices = list(range(train_data.num_examples()))
            rng.shuffle(indices)
            cursor = 0
        while cursor < len(indices) and global_step < total_steps:
            optimizer.zero_grad(set_to_none=True)
            step_losses = []
            step_accuracies = []
            consumed = 0
            step_stop = min(cursor + args.examples_per_step, len(indices))
            step_example_count = step_stop - cursor
            for micro_start in range(cursor, step_stop, args.device_batch_size):
                examples = batch_examples(train_data, indices, micro_start, args.device_batch_size)
                if not examples:
                    continue
                batch = build_preference_batch(
                    tokenizer,
                    examples,
                    max_seq_len=max_seq_len,
                    device=device,
                    allow_response_truncation=args.allow_response_truncation,
                    pinned_host_transfer=args.pinned_host_transfer,
                )
                result = reward_pair_loss(model, batch, margin=args.margin)
                if not bool(torch.isfinite(result.loss.detach()).item()):
                    raise FloatingPointError(
                        f"non-finite RM loss at optimizer step {global_step + 1}"
                    )
                (result.loss * (len(examples) / step_example_count)).backward()
                step_losses.append(float(result.loss.item()) * len(examples))
                step_accuracies.append(float(result.accuracy.mean().item()) * len(examples))
                consumed += len(examples)
            if consumed == 0:
                break
            if bool(nonfinite_grad_flag(model.parameters(), device=device).item()):
                raise FloatingPointError(
                    f"non-finite RM gradient at optimizer step {global_step + 1}"
                )
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
            global_step += 1
            cursor += consumed
            train_metrics = {
                "loss": sum(step_losses) / consumed,
                "accuracy": sum(step_accuracies) / consumed,
                "examples": consumed,
            }
            if global_step == 1 or global_step == total_steps or global_step % 10 == 0:
                print0(
                    f"step {global_step}/{total_steps} "
                    f"train_loss={train_metrics['loss']:.4f} "
                    f"train_acc={train_metrics['accuracy']:.4f}"
                )
            should_eval = (
                val_data is not None
                and args.eval_every > 0
                and (
                    global_step == 1
                    or global_step == total_steps
                    or global_step % args.eval_every == 0
                )
            )
            latest_metrics = dict(train_metrics)
            if should_eval:
                val_metrics = evaluate_reward_model(
                    model,
                    tokenizer,
                    val_data,
                    max_seq_len=max_seq_len,
                    examples_per_step=args.examples_per_step,
                    max_examples=args.eval_examples,
                    allow_response_truncation=args.allow_response_truncation,
                    calibration_bins=args.calibration_bins,
                    device=device,
                    margin=args.margin,
                    pinned_host_transfer=args.pinned_host_transfer,
                )
                last_eval_step = global_step
                latest_val_metrics = dict(val_metrics)
                latest_metrics["val"] = val_metrics
                print0(
                    f"eval step {global_step}: "
                    f"val_loss={val_metrics['loss']:.4f} "
                    f"val_acc={val_metrics['accuracy']:.4f} "
                    f"val_margin={val_metrics['mean_margin']:.4f}"
                )
                if reward_checkpoint_is_better(
                    val_metrics["loss"],
                    val_metrics["accuracy"],
                    best_val_loss=best_val_loss,
                    best_accuracy=best_accuracy,
                ):
                    best_val_loss = val_metrics["loss"]
                    best_accuracy = val_metrics["accuracy"]
                    best_step = global_step
                    best_path = os.path.splitext(output_path)[0] + "_best.pt"
                    save_reward_checkpoint(
                        best_path,
                        checkpoint_model,
                        optimizer,
                        meta=meta,
                        step=global_step,
                        metrics=latest_metrics,
                        config=config,
                        training_contract=training_contract,
                        training_state=training_state(),
                    )
            if args.save_every > 0 and global_step % args.save_every == 0:
                numbered = os.path.splitext(output_path)[0] + f"_{global_step:06d}.pt"
                save_reward_checkpoint(
                    numbered,
                    checkpoint_model,
                    optimizer,
                    meta=meta,
                    step=global_step,
                    metrics=latest_metrics,
                    config=config,
                    training_contract=training_contract,
                    training_state=training_state(),
                )

    final_metrics = {"train_steps": global_step}
    if val_data is not None:
        if last_eval_step == global_step and latest_val_metrics is not None:
            final_metrics["val"] = dict(latest_val_metrics)
        else:
            final_val_metrics = evaluate_reward_model(
                model,
                tokenizer,
                val_data,
                max_seq_len=max_seq_len,
                examples_per_step=args.examples_per_step,
                max_examples=args.eval_examples,
                allow_response_truncation=args.allow_response_truncation,
                calibration_bins=args.calibration_bins,
                device=device,
                margin=args.margin,
                pinned_host_transfer=args.pinned_host_transfer,
            )
            last_eval_step = global_step
            latest_val_metrics = dict(final_val_metrics)
            final_metrics["val"] = final_val_metrics
            if reward_checkpoint_is_better(
                final_val_metrics["loss"],
                final_val_metrics["accuracy"],
                best_val_loss=best_val_loss,
                best_accuracy=best_accuracy,
            ):
                best_val_loss = final_val_metrics["loss"]
                best_accuracy = final_val_metrics["accuracy"]
                best_step = global_step
                best_path = os.path.splitext(output_path)[0] + "_best.pt"
                save_reward_checkpoint(
                    best_path,
                    checkpoint_model,
                    optimizer,
                    meta=meta,
                    step=global_step,
                    metrics=final_metrics,
                    config=config,
                    training_contract=training_contract,
                    training_state=training_state(),
                )
    save_reward_checkpoint(
        output_path,
        checkpoint_model,
        optimizer,
        meta=meta,
        step=global_step,
        metrics=final_metrics,
        config=config,
        training_contract=training_contract,
        training_state=training_state(),
    )
    print0(f"Wrote reward model checkpoint to {output_path}")
    compute_cleanup()


if __name__ == "__main__":
    main()
COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)
