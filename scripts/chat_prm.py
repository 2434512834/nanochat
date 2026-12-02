"""Train a process reward model on step-level correctness labels."""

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
    load_model,
    parse_checkpoint_step,
    serialize_gpt_config,
)
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init, print0
from nanochat.data_integrity import local_data_content_identity
from tools.hardware_presets.hardware_optimizations import (
    HARDWARE_PRESETS,
    apply_post_training_hardware_defaults,
    apply_post_training_optimizer_defaults,
)
from nanochat.paths import get_base_dir
from nanochat.process_reward import (
    PRM_CHECKPOINT_SCHEMA,
    ProcessRewardModel,
    build_process_step_batch,
    normalize_process_records,
    process_step_loss,
    require_disjoint_process_prompts,
)
from nanochat.training_runtime import nonfinite_grad_flag, resolve_adamw_fused_bool
from nanochat.training_validation import require_finite_nonnegative


def batch_examples(dataset, indices, start, count):
    selected = indices[start : start + count]
    return [dataset[index] for index in selected]


@torch.no_grad()
def evaluate_process_reward_model(
    model,
    tokenizer,
    dataset,
    *,
    max_seq_len,
    examples_per_step,
    max_examples,
    allow_response_truncation,
    device,
    pinned_host_transfer=False,
):
    model.eval()
    total = min(len(dataset), max_examples if max_examples > 0 else len(dataset))
    losses = []
    accuracies = []
    positives = []
    cursor = 0
    while cursor < total:
        examples = dataset[cursor : min(total, cursor + examples_per_step)]
        batch = build_process_step_batch(
            tokenizer,
            examples,
            max_seq_len=max_seq_len,
            device=device,
            allow_response_truncation=allow_response_truncation,
            pinned_host_transfer=pinned_host_transfer,
        )
        result = process_step_loss(model, batch)
        if not bool(torch.isfinite(result.loss.detach()).item()):
            raise FloatingPointError("non-finite PRM validation loss")
        losses.append(float(result.loss.item()) * len(examples))
        accuracies.append(float(result.accuracy.mean().item()) * len(examples))
        positives.append(float(batch.labels.mean().item()) * len(examples))
        cursor += len(examples)
    denom = max(total, 1)
    model.train()
    return {
        "loss": sum(losses) / denom,
        "accuracy": sum(accuracies) / denom,
        "positive_rate": sum(positives) / denom,
        "examples": total,
    }


def process_checkpoint_is_better(
    val_loss,
    val_accuracy,
    *,
    best_val_loss,
    best_accuracy,
):
    """Prefer accuracy, then use validation loss to break exact ties."""
    values = {
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "best_val_loss": best_val_loss,
        "best_accuracy": best_accuracy,
    }
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or math.isnan(float(value))
        ):
            raise ValueError(f"{name} must be numeric and not NaN")
    return float(val_accuracy) > float(best_accuracy) or (
        float(val_accuracy) == float(best_accuracy) and float(val_loss) < float(best_val_loss)
    )


def save_process_reward_checkpoint(path, model, *, meta, step, metrics, config):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "schema": PRM_CHECKPOINT_SCHEMA,
        "step": int(step),
        "created_at": time.time(),
        "source_checkpoint": meta.get(RESOLVED_CHECKPOINT_KEY),
        "model_config": serialize_gpt_config(model.gpt.config),
        "training_config": dict(config),
        "metrics": dict(metrics),
        "gpt_state_dict": model.gpt.state_dict(),
        "process_head_state_dict": model.process_head.state_dict(),
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Process reward model training")
    parser.add_argument(
        "--model-source", default="sft", choices=["base", "mid", "sft", "dpo", "rl"]
    )
    parser.add_argument("--model-tag", default=None)
    parser.add_argument("--model-step", type=parse_checkpoint_step, default=None)
    parser.add_argument("--process-train", required=True)
    parser.add_argument("--process-val", default="")
    parser.add_argument(
        "--output",
        default="",
        help="PRM checkpoint path; default writes under NANOCHAT_BASE_DIR/process_reward_models",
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
        help="compile the process reward model with torch.compile; default follows --hardware-preset",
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
        help="stage CPU-built process batches in pinned memory before CUDA transfer",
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
    parser.add_argument(
        "--pos-weight", type=float, default=0.0, help="BCE positive-class weight; 0 disables"
    )
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-examples", type=int, default=256)
    parser.add_argument("--save-every", type=int, default=0)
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
    if args.examples_per_step < 1 or args.device_batch_size < 1:
        parser.error("--examples-per-step and --device-batch-size must be positive")
    if args.examples_per_step % args.device_batch_size != 0:
        parser.error("--examples-per-step must be divisible by --device-batch-size")
    if args.max_seq_len is not None and args.max_seq_len < 4:
        parser.error("--max-seq-len must be at least 4")
    try:
        require_finite_nonnegative(args.learning_rate, "--learning-rate")
        require_finite_nonnegative(args.weight_decay, "--weight-decay")
        require_finite_nonnegative(args.pos_weight, "--pos-weight")
        if args.learning_rate == 0:
            raise ValueError("--learning-rate must be positive")
    except ValueError as exc:
        parser.error(str(exc))
    if args.eval_every < 0 or args.eval_examples < 0 or args.save_every < 0:
        parser.error("--eval-every, --eval-examples and --save-every must be non-negative")

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _ddp, ddp_rank, _local_rank, world_size, device = compute_init(device_type, seed=args.seed)
    if world_size != 1 or ddp_rank != 0:
        raise SystemExit("chat_prm currently supports single-rank training only")

    data_identity_before_load = {
        "train": local_data_content_identity(args.process_train),
        "val": local_data_content_identity(args.process_val) if args.process_val else None,
    }
    train_data = normalize_process_records(args.process_train)
    val_data = normalize_process_records(args.process_val) if args.process_val else None
    if val_data is not None:
        require_disjoint_process_prompts(train_data, val_data)
    data_identity_after_load = {
        "train": local_data_content_identity(args.process_train),
        "val": local_data_content_identity(args.process_val) if args.process_val else None,
    }
    if data_identity_after_load != data_identity_before_load:
        raise RuntimeError(
            "PRM process-supervision data changed while loading; refusing to bind "
            "the checkpoint to a different byte snapshot"
        )
    gpt, tokenizer, meta = load_model(
        args.model_source,
        device,
        phase="train",
        model_tag=args.model_tag,
        step=args.model_step,
    )
    model = ProcessRewardModel(gpt).to(device)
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

    total_epoch_steps = math.ceil(len(train_data) / args.examples_per_step)
    total_steps = (
        args.num_iterations if args.num_iterations > 0 else total_epoch_steps * args.num_epochs
    )
    output_path = args.output
    if not output_path:
        tag = args.model_tag or "default"
        output_path = os.path.join(get_base_dir(), "process_reward_models", f"{tag}_prm.pt")

    config = vars(args).copy()
    config["max_seq_len"] = max_seq_len
    config["total_steps"] = total_steps
    config["resolved_hardware_preset"] = resolved_hardware_preset
    config["hardware_preset_requested"] = hardware_defaults.requested
    config["hardware_preset_applied_defaults"] = hardware_defaults.applied
    config["fused_adamw"] = fused_adamw
    config["train_data_identity"] = data_identity_after_load["train"]
    config["val_data_identity"] = data_identity_after_load["val"]

    checkpoint_model = model
    if args.compile:
        compile_kwargs = {"dynamic": False}
        if args.compile_mode != "default":
            compile_kwargs["mode"] = args.compile_mode
        checkpoint_model.gpt.prepare_context(max_seq_len)
        model = torch.compile(model, **compile_kwargs)
        print0(f"torch.compile enabled for PRM: mode={args.compile_mode}")
    else:
        print0("torch.compile disabled for PRM")

    best_accuracy = -1.0
    best_val_loss = float("inf")
    global_step = 0
    rng = random.Random(args.seed)
    indices = list(range(len(train_data)))
    while global_step < total_steps:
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
                batch = build_process_step_batch(
                    tokenizer,
                    examples,
                    max_seq_len=max_seq_len,
                    device=device,
                    allow_response_truncation=args.allow_response_truncation,
                    pinned_host_transfer=args.pinned_host_transfer,
                )
                result = process_step_loss(
                    model,
                    batch,
                    pos_weight=args.pos_weight if args.pos_weight > 0 else None,
                )
                if not bool(torch.isfinite(result.loss.detach()).item()):
                    raise FloatingPointError(
                        f"non-finite PRM loss at optimizer step {global_step + 1}"
                    )
                (result.loss * (len(examples) / step_example_count)).backward()
                step_losses.append(float(result.loss.item()) * len(examples))
                step_accuracies.append(float(result.accuracy.mean().item()) * len(examples))
                consumed += len(examples)
            if consumed == 0:
                break
            if bool(nonfinite_grad_flag(model.parameters(), device=device).item()):
                raise FloatingPointError(
                    f"non-finite PRM gradient at optimizer step {global_step + 1}"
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
                val_metrics = evaluate_process_reward_model(
                    model,
                    tokenizer,
                    val_data,
                    max_seq_len=max_seq_len,
                    examples_per_step=args.examples_per_step,
                    max_examples=args.eval_examples,
                    allow_response_truncation=args.allow_response_truncation,
                    device=device,
                    pinned_host_transfer=args.pinned_host_transfer,
                )
                latest_metrics["val"] = val_metrics
                print0(
                    f"eval step {global_step}: "
                    f"val_loss={val_metrics['loss']:.4f} "
                    f"val_acc={val_metrics['accuracy']:.4f}"
                )
                if process_checkpoint_is_better(
                    val_metrics["loss"],
                    val_metrics["accuracy"],
                    best_val_loss=best_val_loss,
                    best_accuracy=best_accuracy,
                ):
                    best_accuracy = val_metrics["accuracy"]
                    best_val_loss = val_metrics["loss"]
                    best_path = os.path.splitext(output_path)[0] + "_best.pt"
                    save_process_reward_checkpoint(
                        best_path,
                        checkpoint_model,
                        meta=meta,
                        step=global_step,
                        metrics=latest_metrics,
                        config=config,
                    )
            if args.save_every > 0 and global_step % args.save_every == 0:
                numbered = os.path.splitext(output_path)[0] + f"_{global_step:06d}.pt"
                save_process_reward_checkpoint(
                    numbered,
                    checkpoint_model,
                    meta=meta,
                    step=global_step,
                    metrics=latest_metrics,
                    config=config,
                )

    final_metrics = {"train_steps": global_step}
    if val_data is not None:
        final_metrics["val"] = evaluate_process_reward_model(
            model,
            tokenizer,
            val_data,
            max_seq_len=max_seq_len,
            examples_per_step=args.examples_per_step,
            max_examples=args.eval_examples,
            allow_response_truncation=args.allow_response_truncation,
            device=device,
            pinned_host_transfer=args.pinned_host_transfer,
        )
    save_process_reward_checkpoint(
        output_path,
        checkpoint_model,
        meta=meta,
        step=global_step,
        metrics=final_metrics,
        config=config,
    )
    print0(f"Wrote process reward model checkpoint to {output_path}")
    compute_cleanup()


if __name__ == "__main__":
    main()
COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)
