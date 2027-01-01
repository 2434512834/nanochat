"""Build the actual training architecture on meta tensors before allocating weights."""
import warnings

import torch
from nanochat.ffn import DEFAULT_FFN_ACTIVATION, resolve_ffn_width

from nanochat.attention.config import ATTENTION_KV_HEADS, BUDGETED, DEFAULT_TRAIN_ATTENTION, QSA_DEFAULTS, VARIANTS
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE
from nanochat.training_config import TrainingComputePlan, head_layout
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
