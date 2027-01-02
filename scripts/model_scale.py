"""Build the actual training architecture on meta tensors before allocating weights."""
import math
import warnings

import torch
from nanochat.ffn import DEFAULT_FFN_ACTIVATION, resolve_ffn_width

from nanochat.attention.config import ATTENTION_KV_HEADS, BUDGETED, DEFAULT_TRAIN_ATTENTION, QSA_DEFAULTS, VARIANTS
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, head_layout
from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE
from nanochat.training.compute import TrainingComputePlan
from nanochat.training_routes.architecture import DEFAULTS, resolve_expert_options
from nanochat.training_routes.experts import expert_widths


def build_model_meta(args, depth, attention, vocab_size, dtype, *, aspect_ratio=None):
    """Build a model on meta device for a given depth (shapes/dtypes only, no data)."""
    # The fixed D12 MHA reference must not inherit variant-only options.
    extensions = {key: getattr(args, key, default) for key, default in DEFAULTS.items()}
    extensions["experts"], extensions["expert_top_k"], extensions["shared_expert"] = resolve_expert_options(
        getattr(args, "moe", False) or getattr(args, "model_type", None) == "moe",
        getattr(args, "experts", None), getattr(args, "expert_top_k", None), getattr(args, "shared_expert", None))
    activation = args.ffn_activation or DEFAULT_FFN_ACTIVATION
    extensions["mtp_attention"] = getattr(args, "mtp_depth", 0) > 0
    if aspect_ratio is not None and attention == "mha":
        # Preserve the historical reference on every previously valid run.
        # A deep target can have more dense prefix layers than this reference.
        if extensions["first_dense_layers"] >= depth:
            extensions["first_dense_layers"] = depth - 1
        if extensions["residual_span"] > depth:
            extensions.update(residual_span=0, gated_residual=False)
        for name in (*QSA_DEFAULTS, "depth_init", "attention_output_gate", "attention_block_size", "tpa_rank",
                     "qsa_tie_policy", "ngram_eos_id", "mtp_attention", "text_profile", "attention_layout",
                     "attention_last_readout", "attention_readout_stride", "qwen_gated_streams",
                     "dsa_mla", "dsa_index_heads", "dsa_index_dim", "dsa_index_pattern", "dsa_score_gap",
                     "qsa_index_dim", "qsa_rope_dim", "qsa_reference_graph",
                     "qsa_kv_heads", "qsa_multiscale", "qsa_adaptive",
                     "index_refresh_threshold", "csa_learned_pool"):
            extensions[name] = DEFAULTS[name]
    # Model dim is nudged up to nearest multiple of head_dim for clean division
    # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
    model_dim, num_heads, num_kv_heads = head_layout(
        depth, args.aspect_ratio if aspect_ratio is None else aspect_ratio,
        args.head_dim, ATTENTION_KV_HEADS.get(attention),
    )
    # A valid deep target can have a bottleneck wider than its D12 reference.
    # Widen only that otherwise invalid MHA reference, retaining the expert layout.
    latent = extensions["expert_latent_dim"]
    if latent is not None:
        if type(latent) is not int or latent < 1:
            raise ValueError("expert_latent_dim must be positive and smaller than model width")
        if aspect_ratio is not None and attention == "mha" and latent >= model_dim:
            num_heads = num_kv_heads = latent // args.head_dim + 1
            model_dim = num_heads * args.head_dim
        if latent >= model_dim:
            raise ValueError("expert_latent_dim must be positive and smaller than model width")
    align = 128 if args.ffn_align is None else args.ffn_align
    ffn_hidden_dim = resolve_ffn_width(model_dim, activation, expansion=args.ffn_expansion,
                                      hidden=args.ffn_hidden_dim, align=align)
    if latent is not None and extensions["expert_hidden_dim"] is None:
        extensions["expert_hidden_dim"] = resolve_ffn_width(
            latent, activation, expansion=args.ffn_expansion, align=align)
        if aspect_ratio is None:
            warnings.warn(
                f"expert_latent_dim={latent} resolves automatic expert_hidden_dim={extensions['expert_hidden_dim']}. "
                "Set --expert-hidden-dim explicitly for fixed-width latent ablations.",
                stacklevel=2,
            )
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        **extensions,
        n_layer=depth, n_head=num_heads, n_kv_head=(extensions["qsa_kv_heads"] or num_kv_heads), n_embd=model_dim,
        use_mla=attention == "mla",
        dsa_top_k=args.dsa_top_k if attention == "dsa" else None,
        qsa_budget=args.qsa_budget if attention == "gdn+qsa" else None,
        attention_variant=attention if attention in VARIANTS else None,
        sparse_budget=args.sparse_budget if attention in BUDGETED else 128,
        window_pattern=args.window_pattern,
        ffn_hidden_dim=ffn_hidden_dim, ffn_activation=activation, long_window=args.long_window,
        short_window=args.short_window, embedding_precision=args.embedding_precision,
        compute_dtype=dtype,
    )
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta


def get_scaling_params(m):
    # The preflight uses only parameter shapes, so a meta model gives the same count.
    counts = m.num_scaling_params()
    return counts["transformer_matrices"] + counts["lm_head"]


def resolve_training_batch(m, *, args, parser, build_reference, world_size, gpu_profile, auto_microbatch):
    """Resolve scaling targets and update args.device_batch_size before allocating weights."""
    from nanochat.common import print0
    from nanochat.gpu_profiles import memory
    from nanochat.training.batch import (
        BASE_DEFAULT_DATA_RATIO, BASE_REFERENCE_BATCH_SIZE, accumulation_plan, align_base_batch_size,
    )

    scaling_params = get_scaling_params(m)
    ratio = args.target_param_data_ratio
    target_tokens = int(ratio * scaling_params) if ratio > 0 else None
    # The scaling reference must satisfy Smear's minimum width even when the
    # requested model reaches it by using more layers with a smaller aspect ratio.
    reference_width = math.ceil(12 * args.aspect_ratio / args.head_dim) * args.head_dim
    reference_aspect = args.aspect_ratio if reference_width >= 24 else 2
    d12_ref = build_reference(12, "mha", aspect_ratio=reference_aspect)
    reference_params = get_scaling_params(d12_ref)
    d_ref = (ratio if ratio > 0 else BASE_DEFAULT_DATA_RATIO) * reference_params
    b_ref = BASE_REFERENCE_BATCH_SIZE
    batch_size = args.total_batch_size
    if target_tokens == 0 and args.num_iterations == -1 and args.target_flops == -1:
        parser.error("--target-param-data-ratio gives zero target tokens; increase the ratio")
    if batch_size is None:
        # Resolve the device limit first, so reducing it cannot introduce accumulation.
        if auto_microbatch and gpu_profile:
            args.device_batch_size = min(gpu_profile.microbatch, args.device_batch_size)
        batch_size = args.device_batch_size * args.max_seq_len * world_size
    elif batch_size == -1:
        # Power Lines scaling, rounded to the nearest power of two.
        batch_size_ratio = target_tokens / d_ref if target_tokens else scaling_params / reference_params
        predicted_batch_size = b_ref * batch_size_ratio ** 0.383
        microbatch_tokens = args.max_seq_len * world_size * (1 if auto_microbatch else args.device_batch_size)
        batch_size = 2 ** round(math.log2(predicted_batch_size))
        batch_size = align_base_batch_size(batch_size, microbatch_tokens)
        print0(f"Auto-computed optimal batch size: {batch_size:,} tokens")
    if auto_microbatch and args.total_batch_size is not None:
        args.device_batch_size = memory.select_microbatch(
            gpu_profile, batch_size, args.max_seq_len, world_size, args.device_batch_size)
    try:
        local_tokens, world_tokens, grad_steps = accumulation_plan(
            batch_size, args.device_batch_size, args.max_seq_len, world_size,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.eval_every > 0 and args.eval_tokens < world_tokens:
        parser.error(f"--eval-tokens must be at least {world_tokens} for the current batch and world size.")
    return scaling_params, target_tokens, d_ref, b_ref, batch_size, local_tokens, world_tokens, grad_steps


def preview_model(args, vocab_size, dtype):
    from copy import copy
    args = copy(args)
    attention = args.attention or DEFAULT_TRAIN_ATTENTION
    args.embedding_precision = args.embedding_precision or "A"
    args.ffn_align = 128 if args.ffn_align is None else args.ffn_align
    for name in ("dsa_top_k", "qsa_budget", "sparse_budget"):
        if getattr(args, name) is None:
            setattr(args, name, 128)
    return build_model_meta(args, args.depth, attention, vocab_size, dtype)


def estimate(args, vocab_size):
    model = preview_model(args, vocab_size, "float32")
    bind_model_config(model.config)
    batch = args.total_batch_size
    if batch is None:
        batch = args.device_batch_size * args.max_seq_len
    if batch <= 0 or args.device_batch_size <= 0 or batch % (args.device_batch_size * args.max_seq_len):
        raise ValueError("Preview needs a positive whole number of microbatches")
    formula = getattr(args, "flops_estimate", LEGACY_FLOPS_ESTIMATE)
    compute = TrainingComputePlan(model, batch, getattr(args, "length_warmup", None), formula,
                                  mtp_depth=getattr(args, "mtp_depth", 0))
    steps = (compute.budget_steps(args.target_flops)
             if args.target_flops > 0 else args.num_iterations)
    if steps < 1:
        raise ValueError("Budget cannot fund a complete optimizer step")
    if compute.length_plan is not None:
        compute.length_plan.validate_horizon(steps)
    result = dict(depth=args.depth, width=model.config.n_embd, heads=model.config.n_head,
                  params=model.num_scaling_params()["total"], active_matmul_params=model.num_matmul_params(),
                  steps=steps, tokens=steps*batch, estimated_flops=compute.total_cost(steps), flops_estimate=formula)
    if model.config.experts:
        result.update(expert_widths(model))
    return result
