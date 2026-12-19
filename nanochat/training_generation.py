"""Generation settings owned by training jobs, independent of serving defaults."""

import argparse
from dataclasses import replace

from nanochat.context_policy import resolve_context_policy
from nanochat.generation_config import GenerationConfig


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def training_context(config, limit=None):
    policy = resolve_context_policy(config)
    return policy if limit is None else replace(policy, runtime_max_len=limit)


def add_training_generation(parser, prefix, tokens, top_k):
    group = parser.add_argument_group(f"{prefix} generation during training")
    group.add_argument(f"--{prefix}-context-len", type=positive_int, default=None,
                       help="Prompt plus output limit (default: model sequence length)")
    group.add_argument(f"--{prefix}-max-new-tokens", type=positive_int, default=tokens)
    group.add_argument(f"--{prefix}-temperature", type=float, default=0.0)
    group.add_argument(f"--{prefix}-top-k", type=int, default=top_k)
    group.add_argument(f"--{prefix}-seed", type=int, default=42)
    group.add_argument(f"--{prefix}-tools", choices=("off", "calculator"), default="calculator")


def training_generation(args, prefix):
    def option(name):
        return getattr(args, f"{prefix}_{name}")

    return GenerationConfig(option("temperature"), option("top_k"), option("max_new_tokens"),
                            seed=option("seed"), enable_tools=option("tools") == "calculator")


def preview_kwargs(settings, policy, prompt_len):
    """Only optional Base previews may shorten or skip a completion."""
    remaining = policy.runtime_max_len - prompt_len
    if remaining <= 0:
        return None
    return {**settings.engine_kwargs(), "max_tokens": min(settings.max_new_tokens, remaining)}
