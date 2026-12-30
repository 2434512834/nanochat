"""Generation settings owned by training jobs, independent of serving defaults."""

import argparse
from dataclasses import replace

from nanochat.attention.qsa_cache import resolve_qsa_paged_cache
from nanochat.context_policy import resolve_context_policy
from nanochat.generation_config import GenerationConfig
from nanochat.validation import positive_int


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
    add_training_cache_argument(group, prefix)


def add_training_cache_argument(parser, prefix):
    parser.add_argument(f"--{prefix}-qsa-paged-cache", action=argparse.BooleanOptionalAction,
                        help=f"Use QSA pages for {prefix} generation only (normally off)")


def resolve_training_cache(args, prefix, model, metadata=None, *, resuming=False):
    """Record the effective stage setting without changing the model or its forward."""
    from nanochat.model_config import legacy_qsa_runtime

    name = f"{prefix}_qsa_paged_cache"
    requested = getattr(args, name, None)
    metadata = metadata or {}
    legacy, _ = legacy_qsa_runtime(metadata)
    saved = (metadata.get("user_config") or {}).get(name, legacy) if resuming else legacy
    if resuming and requested is not None and requested != saved:
        raise ValueError(f"--{name.replace('_', '-')} conflicts with the checkpoint generation stage")
    enabled = resolve_qsa_paged_cache(model, saved if requested is None else requested)
    setattr(args, name, enabled)
    return enabled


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
