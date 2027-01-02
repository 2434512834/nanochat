"""Small, import-safe configuration checks for RL training."""

import argparse
import math
import os
import sys


def rl_parser() -> argparse.ArgumentParser:
    """Build the GSM8K policy-gradient CLI without launching a training run."""
    from nanochat.attention.fla_train import add_posttrain_backend_argument
    from nanochat.flash_attention import add_attention_backend_argument
    from nanochat.gpu_profiles import cli
    from nanochat.gpu_profiles.execution_mode import add_execution_mode
    from nanochat.training_routes.decay import lr_number
    from scripts.training_cli import add_fp32_matmul_options
    from scripts.optimization_profile import add_stage_budget
    from nanochat.training_generation import add_training_cache_argument, positive_int

    parser = argparse.ArgumentParser(
        description="Reinforcement learning on GSM8K", allow_abbrev="--require-explicit-source" not in sys.argv[1:]
    )
    add_attention_backend_argument(parser, training=True)
    add_posttrain_backend_argument(parser)
    cli.add_gpu_model(parser)
    # Logging
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
    # Runtime
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument(
        "--training-mode",
        choices=("auto", "single", "multi"),
        default="auto",
        help="select direct single-device or torchrun multi-device runtime",
    )
    parser.add_argument(
        "--compute-dtype", choices=("auto", "bfloat16", "float32"), default=os.getenv("NANOCHAT_TRAIN_DTYPE")
    )
    add_fp32_matmul_options(parser)
    # Model loading
    parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
    parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
    parser.add_argument(
        "--resume-from-step", type=int, default=-1, help="resume an exact RL checkpoint step (-1 starts from SFT)"
    )
    parser.add_argument("--require-explicit-source", action="store_true", help=argparse.SUPPRESS)
    # Training horizon
    parser.add_argument("--num-epochs", type=int, default=1, help="number of epochs over GSM8K")
    # Batch sizes / sampling
    parser.add_argument("--device-batch-size", type=int, default=8, help="max batch size per forward pass")
    parser.add_argument(
        "--examples-per-step", type=int, default=None, help="global prompts per update (default: one per rank)"
    )
    parser.add_argument(
        "--num-samples", type=int, default=None, help="samples per prompt (default: one device batch, minimum 2)"
    )
    # Generation
    parser.add_argument("--max-new-tokens", type=positive_int, default=256, help="Training rollout budget per sample")
    parser.add_argument("--rollout-context-len", type=positive_int)
    parser.add_argument("--eval-context-len", type=positive_int)
    add_training_cache_argument(parser, "rollout")
    add_training_cache_argument(parser, "eval")
    parser.add_argument("--eval-max-new-tokens", type=positive_int, help="Defaults to the rollout token budget")
    parser.add_argument("--eval-temperature", type=float, default=1.0)
    parser.add_argument("--eval-top-k", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--eval-tools", choices=("off", "calculator"), help="Defaults to the rollout tools")
    parser.add_argument("--tools", choices=("off", "calculator"), default="off")
    parser.set_defaults(temperature=1.0, top_k=0)
    parser.add_argument(
        "--sampling-base-seed",
        type=int,
        default=42,
        help="base seed for versioned deterministic rollout seed derivation",
    )
    # Optimization
    parser.add_argument(
        "--embedding-lr", type=lr_number, default=0.2, help="learning rate for embedding parameters (Adam)"
    )
    parser.add_argument(
        "--unembedding-lr", type=lr_number, default=0.004, help="learning rate for unembedding parameters (Adam)"
    )
    parser.add_argument("--matrix-lr", type=lr_number, default=0.02, help="learning rate for matrix parameters (Muon)")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="weight decay for Muon matrix parameters")
    parser.add_argument(
        "--adamw-weight-decay",
        type=float,
        default=None,
        help="override AdamW weight decay for all groups (default: model group defaults)",
    )
    parser.add_argument("--init-lr-frac", type=lr_number, default=0.05, help="positive initial LR fraction of base LR")
    # Evaluation / checkpointing
    parser.add_argument("--eval-every", type=int, default=60, help="evaluate pass@k every N steps")
    parser.add_argument("--eval-samples", type=int, help="fixed pass@k sample count up to device batch size")
    parser.add_argument("--eval-examples", type=int, default=400, help="number of examples for pass@k evaluation")
    parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")
    parser.add_argument(
        "--policy-probe-every", type=int, default=60, help="successful updates between fixed-policy diagnostics"
    )
    parser.add_argument(
        "--policy-probe-examples",
        type=int,
        default=2,
        help="number of fixed validation prompts for policy diagnostics",
    )
    parser.add_argument(
        "--audit-logp",
        action="store_true",
        help="Compare sampled and training logp using the existing training forward",
    )
    parser.add_argument(
        "--audit-logp-update",
        action="store_true",
        help="Replay the microbatch in eval mode before and after the update (requires --audit-logp)",
    )
    parser.add_argument(
        "--audit-trajectories",
        action="store_true",
        help="Write local per-rank response text, token IDs, masks and scores for offline review",
    )
    parser.add_argument(
        "--max-no-signal-windows",
        type=int,
        default=16,
        help="abort after this many consecutive rollout windows without mixed rewards",
    )
    parser.add_argument("--init-source", choices=("sft", "dpo", "distill"), default="sft")
    parser.add_argument("--advantage", choices=("center", "grpo", "rloo"), default="center")
    parser.add_argument(
        "--rl-active-only",
        action="store_true",
        help="Project sampled action positions only, using full-vocabulary sparse LM head CE",
    )
    add_stage_budget(parser)
    parser.add_argument("--continual-config")
    parser.add_argument("--cuda-graph", choices=("on", "off"), default="on")
    add_execution_mode(parser)
    parser.add_argument("--resume", action="store_true", help="Recover exactly one verified RL run")
    parser.add_argument("--run-id", help="Select a specific RL run when using --resume")
    parser.add_argument("--strict-data-isolation", action="store_true")
    return parser


def validate_sampling_config(num_samples: int, device_batch_size: int) -> int:
    """Return the number of full generation passes for one reward group.

    RL currently scores and trains on fixed-size generation passes. Reject a
    partial final pass instead of silently generating fewer samples than asked.
    """
    if device_batch_size <= 0:
        raise ValueError("--device-batch-size must be positive")
    if num_samples < 2:
        raise ValueError("--num-samples must be at least 2 for group-relative rewards")
    if num_samples % device_batch_size:
        raise ValueError("--num-samples must be divisible by --device-batch-size")
    return num_samples // device_batch_size


def validate_runtime_config(args, world_size: int) -> None:
    """Reject RL schedules that would fail after loading a model or dataset."""
    for name in ("embedding_lr", "unembedding_lr", "matrix_lr", "weight_decay", "init_lr_frac", "adamw_weight_decay"):
        value = getattr(args, name)
        if name == "adamw_weight_decay" and value is None:
            continue
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.init_lr_frac == 0:
        raise ValueError("--init-lr-frac must be positive for RL training")
    for name in (
        "num_epochs",
        "examples_per_step",
        "max_new_tokens",
        "eval_every",
        "eval_examples",
        "save_every",
        "max_no_signal_windows",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.model_step is not None and args.model_step < 0:
        raise ValueError("--model-step must be nonnegative")
    if type(args.temperature) not in (int, float) or not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("RL training temperature must be finite and positive")
    if type(args.top_k) is not int or args.top_k < 0:
        raise ValueError("RL training top-k must be a nonnegative integer")
    if args.temperature != 1.0 or args.top_k != 0:
        raise ValueError(
            "RL training requires temperature 1 and top-k 0 so "
            "rollout sampling matches the full-policy training log-probability"
        )
    if args.examples_per_step % world_size:
        raise ValueError(f"--examples-per-step must be divisible by world size ({world_size})")


def validate_optimizer_lrs(groups, expected_initial_lrs):
    """Require a live RL schedule after freezing parameters and restoring shards."""
    active = False
    for index, (group, expected) in enumerate(zip(groups, expected_initial_lrs, strict=True)):
        initial, current = group.get("initial_lr"), group.get("lr")
        if type(initial) not in (int, float) or initial != expected:
            raise ValueError(f"RL optimizer group {index} initial_lr differs from the frozen configuration")
        # A scheduled step or a continual-learning retry may reduce a rate, but
        # the linear ramp never reaches zero within the RL update budget.
        if (
            type(current) not in (int, float)
            or not math.isfinite(current)
            or current < 0
            or (current == 0) != (initial == 0)
        ):
            raise ValueError(f"Invalid RL optimizer group {index} learning rate")
        if current > 0 and any(p.requires_grad and p.numel() for p in group["params"]):
            active = True
    if not active:
        raise ValueError("RL requires a positive learning rate for at least one trainable parameter group")
