"""Unified analytical parameter, activation and training-memory reports."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict

import torch

from nanochat.model.gpt_components import swiglu_hidden_size
from nanochat.model.gpt_config import GPTConfig, resolve_padded_vocab_size

DTYPE_BYTES = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
}


def round_up(value: int, multiple: int) -> int:
    """Return the smallest multiple at least as large as ``value``."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("value must be a positive integer")
    if isinstance(multiple, bool) or not isinstance(multiple, int) or multiple <= 0:
        raise ValueError("multiple must be a positive integer")
    return ((value + multiple - 1) // multiple) * multiple


def dtype_name(dtype) -> str:
    if isinstance(dtype, str):
        normalized = dtype.lower().replace("torch.", "")
        aliases = {
            "float": "fp32",
            "float32": "fp32",
            "bfloat16": "bf16",
            "float16": "fp16",
            "half": "fp16",
        }
        normalized = aliases.get(normalized, normalized)
    else:
        normalized = {
            torch.float32: "fp32",
            torch.bfloat16: "bf16",
            torch.float16: "fp16",
        }.get(dtype)
    if normalized not in DTYPE_BYTES:
        raise ValueError(f"unsupported compute dtype: {dtype!r}")
    return normalized


def gib(num_bytes) -> float:
    return float(num_bytes) / (1024**3)


def resolve_memory_preflight_gib(
    requested_gib: float | None,
    *,
    device_type: str,
    device=None,
    total_memory_bytes: int | None = None,
    safety_fraction: float = 0.95,
) -> float:
    """Resolve an explicit memory budget or derive a conservative CUDA budget.

    ``None`` means auto-detect on CUDA. An explicit ``0`` keeps the historical
    opt-out behavior for callers that intentionally want reporting only.
    ``total_memory_bytes`` exists so analytical callers can resolve a
    budget without initializing CUDA.
    """
    if requested_gib is not None:
        requested_gib = float(requested_gib)
        if not math.isfinite(requested_gib) or requested_gib < 0:
            raise ValueError("memory preflight budget must be finite and non-negative")
        return requested_gib
    if not math.isfinite(safety_fraction) or not 0 < safety_fraction <= 1:
        raise ValueError("memory preflight safety_fraction must be in (0, 1]")
    if device_type != "cuda":
        return 0.0
    if total_memory_bytes is None:
        total_memory_bytes = torch.cuda.get_device_properties(device).total_memory
    if (
        isinstance(total_memory_bytes, bool)
        or not isinstance(total_memory_bytes, int)
        or total_memory_bytes <= 0
    ):
        raise ValueError("CUDA total memory must be a positive integer number of bytes")
    return gib(total_memory_bytes) * safety_fraction


def parameter_counts(config: GPTConfig) -> dict[str, int | bool]:
    """Count the live GPT parameter groups without allocating a model."""
    if not isinstance(config, GPTConfig):
        raise TypeError("config must be GPTConfig")
    padded_vocab = resolve_padded_vocab_size(
        config.vocab_size,
        config.pad_vocab_size_to,
    )
    head_dim = config.n_embd // config.n_head
    kv_dim = config.n_kv_head * head_dim
    wte = padded_vocab * config.n_embd
    logical_lm_head = padded_vocab * config.n_embd
    # GPT ties lm_head.weight to transformer.wte.weight by object identity.
    # Count live parameters, not two references to the same storage, so memory
    # estimates and optimizer budgets remain valid for the tied-embedding
    # architecture ablation.
    lm_head = 0 if config.tie_embedding else logical_lm_head
    transformer_matrices = 0
    scalars = 0
    for _ in range(config.n_layer):
        transformer_matrices += config.n_embd * config.n_embd  # q
        transformer_matrices += config.n_embd * kv_dim  # k
        transformer_matrices += config.n_embd * kv_dim  # v
        transformer_matrices += config.n_embd * config.n_embd  # attention projection
        scalars += 2 * config.n_embd  # input/post-attention RMSNorm
        if config.qk_norm:
            scalars += 2 * head_dim  # Q/K RMSNorm weights
        if config.mlp_activation == "swiglu":
            hidden = swiglu_hidden_size(config.n_embd, config.mlp_hidden_mult)
            transformer_matrices += config.n_embd * (2 * hidden) + hidden * config.n_embd
        elif config.mlp_activation in {"relu2", "gelu"}:
            hidden = 4 * config.n_embd
            transformer_matrices += config.n_embd * hidden + hidden * config.n_embd
        else:
            raise ValueError(f"unsupported mlp_activation: {config.mlp_activation!r}")

    scalars += config.n_embd  # final RMSNorm

    matrix_parameters = transformer_matrices

    total = wte + lm_head + matrix_parameters + scalars
    inference_active = total
    return {
        "wte": wte,
        "lm_head": lm_head,
        "logical_lm_head": logical_lm_head,
        "tied_embeddings": bool(config.tie_embedding),
        "transformer_matrices": transformer_matrices,
        "matrix_parameters": matrix_parameters,
        "scalars": scalars,
        "total": total,
        "inference_active": inference_active,
        "non_embedding": lm_head + matrix_parameters,
        "transformer_lm_head": matrix_parameters + lm_head,
    }


def activation_elements(
    config: GPTConfig,
    device_batch_size: int,
) -> dict[str, int]:
    """Return a structural activation breakdown before applying a safety scale."""
    if device_batch_size <= 0:
        raise ValueError("device_batch_size must be positive")
    tokens = device_batch_size * config.sequence_len
    c = config.n_embd
    head_dim = c // config.n_head
    kv_dim = config.n_kv_head * head_dim
    fc_width = (
        2 * swiglu_hidden_size(c, config.mlp_hidden_mult)
        if config.mlp_activation == "swiglu"
        else 4 * c
    )
    breakdown = {
        "embedding_and_final_stream": tokens * c * 2,
        "residual_and_norm_streams": tokens * c * config.n_layer * 3,
        "attention_qkv": tokens * (c + 2 * kv_dim) * config.n_layer,
        "attention_outputs": tokens * c * config.n_layer,
        "mlp_intermediates": tokens * fc_width * config.n_layer,
        "mlp_outputs": tokens * c * config.n_layer,
    }
    breakdown["structural_total"] = sum(breakdown.values())
    return breakdown


def _matrix_shape_counts(config: GPTConfig) -> dict[tuple[int, int], int]:
    """Mirror gpt_optimizer.build_muon_optimizer grouping for Muon work buffers."""
    c = config.n_embd
    head_dim = c // config.n_head
    kv_dim = config.n_kv_head * head_dim
    shapes: dict[tuple[int, int], int] = defaultdict(int)
    for _ in range(config.n_layer):
        shapes[(c, c)] += 2  # q and attention output projection
        shapes[(kv_dim, c)] += 2  # k and v
        if config.mlp_activation == "swiglu":
            hidden = swiglu_hidden_size(c, config.mlp_hidden_mult)
            shapes[(2 * hidden, c)] += 1
            shapes[(c, hidden)] += 1
        else:
            hidden = 4 * c
            shapes[(hidden, c)] += 1
            shapes[(c, hidden)] += 1
    return dict(shapes)


def _muon_collective_workspace_bytes(config: GPTConfig, world_size: int) -> int:
    """Peak buffers retained across Muon phase-1 collectives.

    For multi-rank groups Muon retains both the padded reduce-scatter input and
    the local output chunk for every matrix-shape group before updates begin.
    """
    elements = 0
    for shape, count in _matrix_shape_counts(config).items():
        parameter_elements = math.prod(shape)
        if world_size == 1:
            elements += count * parameter_elements
        else:
            chunk_count = math.ceil(count / world_size)
            padded_count = chunk_count * world_size
            elements += (padded_count + chunk_count) * parameter_elements
    return elements * 4  # matrix master parameters and gradients are fp32


def _largest_fsdp_unit_elements(config: GPTConfig, counts: dict[str, int]) -> int:
    """Largest unit in the intended block/large-table bottom-up FSDP2 plan."""
    c = config.n_embd
    head_dim = c // config.n_head
    kv_dim = config.n_kv_head * head_dim
    if config.mlp_activation == "swiglu":
        hidden = swiglu_hidden_size(c, config.mlp_hidden_mult)
        mlp = c * (2 * hidden) + hidden * c
    else:
        hidden = 4 * c
        mlp = c * hidden + hidden * c
    block = 2 * c * c + 2 * c * kv_dim + mlp
    return max(counts["wte"], counts["lm_head"], block)


def estimate_training_memory(
    config: GPTConfig,
    *,
    device_batch_size: int,
    world_size: int = 1,
    compute_dtype="bf16",
    activation_multiplier: float = 12.0,
    activation_checkpointing: bool = False,
    activation_checkpointing_fraction: float | None = None,
    muon_state_multiplier: float = 1.5,
    loss_impl: str = "full",
    loss_chunk_size: int = 1024,
    valid_token_ratio: float = 1.0,
    inference_batch_size: int = 1,
    inference_context: int | None = None,
    runtime_overhead_gib: float = 1.0,
    gpu_memory_gib: float = 0.0,
    tensor_parallel_size: int = 1,
    context_parallel_size: int = 1,
    sequence_parallel: bool = False,
    optimizer_impl: str = "muon",
    distributed_backend: str = "muon_zero2",
) -> dict:
    """Estimate per-rank memory and disclose every approximation.

    TP/CP projections are reported separately and are not evidence that the
    current training entrypoints can execute those modes.
    """
    for name, value in (
        ("device_batch_size", device_batch_size),
        ("world_size", world_size),
        ("tensor_parallel_size", tensor_parallel_size),
        ("context_parallel_size", context_parallel_size),
        ("inference_batch_size", inference_batch_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if world_size % (tensor_parallel_size * context_parallel_size) != 0:
        raise ValueError(
            "world_size must be divisible by tensor_parallel_size * context_parallel_size"
        )
    if not math.isfinite(activation_multiplier) or activation_multiplier <= 0:
        raise ValueError("activation_multiplier must be positive and finite")
    if not isinstance(activation_checkpointing, bool):
        raise TypeError("activation_checkpointing must be a bool")
    if activation_checkpointing_fraction is None:
        activation_checkpointing_fraction = 1.0 if activation_checkpointing else 0.0
    if (
        isinstance(activation_checkpointing_fraction, bool)
        or not isinstance(activation_checkpointing_fraction, (int, float))
        or not math.isfinite(float(activation_checkpointing_fraction))
        or not 0.0 <= float(activation_checkpointing_fraction) <= 1.0
    ):
        raise ValueError("activation_checkpointing_fraction must be in [0, 1]")
    activation_checkpointing_fraction = float(activation_checkpointing_fraction)
    if not activation_checkpointing and activation_checkpointing_fraction != 0.0:
        raise ValueError(
            "activation_checkpointing_fraction must be zero when "
            "activation_checkpointing is disabled"
        )
    if not math.isfinite(muon_state_multiplier) or muon_state_multiplier <= 0:
        raise ValueError("muon_state_multiplier must be positive and finite")
    if runtime_overhead_gib < 0 or gpu_memory_gib < 0:
        raise ValueError("memory budgets/overheads must be non-negative")
    if loss_impl not in {
        "none",
        "full",
        "valid_only",
        "chunked",
        "chunked_valid_only",
        "liger_fused",
    }:
        raise ValueError(
            "loss_impl must be none, full, valid_only, chunked, chunked_valid_only or liger_fused"
        )
    if (
        isinstance(loss_chunk_size, bool)
        or not isinstance(loss_chunk_size, int)
        or loss_chunk_size <= 0
    ):
        raise ValueError("loss_chunk_size must be a positive integer")
    if not math.isfinite(valid_token_ratio) or not 0 <= valid_token_ratio <= 1:
        raise ValueError("valid_token_ratio must be in [0, 1]")
    if optimizer_impl not in {"muon", "adamw"}:
        raise ValueError("optimizer_impl must be 'muon' or 'adamw'")
    if distributed_backend not in {"replicated", "muon_zero2", "fsdp2"}:
        raise ValueError("distributed_backend must be replicated, muon_zero2 or fsdp2")
    if distributed_backend == "fsdp2" and optimizer_impl != "adamw":
        raise ValueError("fsdp2 memory estimates require optimizer_impl='adamw'")
    if distributed_backend == "muon_zero2" and optimizer_impl != "muon":
        raise ValueError("muon_zero2 memory estimates require optimizer_impl='muon'")

    dtype = dtype_name(compute_dtype)
    compute_bytes = DTYPE_BYTES[dtype]
    counts = parameter_counts(config)
    activations = activation_elements(config, device_batch_size)
    dp_size = world_size // (tensor_parallel_size * context_parallel_size)
    head_dim = config.n_embd // config.n_head
    # Cos and sin each store head_dim/2 values per position. They are shared
    # across layers, batches and attention heads, but become material at 1M.
    training_rope_cache_bytes = config.sequence_len * head_dim * compute_bytes

    # Embeddings are cast to the compute dtype except in fp16 training, where
    # GradScaler requires fp32 embedding gradients. All Linear/scalar weights
    # remain fp32 master parameters.
    # FSDP2 keeps fp32 master shards for every parameter and uses its mixed-
    # precision policy only for unsharded compute/all-gather tensors. The
    # legacy Muon path continues storing embeddings in the compute dtype.
    embedding_bytes = 4 if dtype == "fp16" or distributed_backend == "fsdp2" else compute_bytes
    replicated_param_bytes = (
        counts["wte"] * embedding_bytes + (counts["lm_head"] + counts["scalars"]) * 4
    )
    tp_shardable_param_bytes = counts["matrix_parameters"] * 4
    tp_local_parameter_bytes = (
        replicated_param_bytes + tp_shardable_param_bytes / tensor_parallel_size
    )
    parameter_bytes_per_rank = (
        tp_local_parameter_bytes / dp_size
        if distributed_backend == "fsdp2"
        else tp_local_parameter_bytes
    )
    inference_active_parameter_bytes_per_rank = parameter_bytes_per_rank
    gradient_bytes_per_rank = parameter_bytes_per_rank

    if optimizer_impl == "adamw":
        optimizer_unsharded = tp_local_parameter_bytes * 2
    else:
        adam_state_unsharded = (
            counts["wte"] * embedding_bytes * 2 + (counts["lm_head"] + counts["scalars"]) * 4 * 2
        )
        muon_state_unsharded = (
            counts["matrix_parameters"] * 4 * muon_state_multiplier / tensor_parallel_size
        )
        optimizer_unsharded = adam_state_unsharded + muon_state_unsharded
    optimizer_bytes_per_rank = (
        optimizer_unsharded / dp_size
        if distributed_backend in {"muon_zero2", "fsdp2"}
        else optimizer_unsharded
    )

    # The historical full-block checkpoint estimate retains 45% of the
    # equivalent activation footprint. Interpolate by the actual fraction of
    # checkpointed blocks so a sparse selective policy is not mistaken for
    # full recomputation.
    effective_activation_multiplier = activation_multiplier * (
        1.0 - 0.55 * activation_checkpointing_fraction
    )
    backbone_activation_bytes = (
        device_batch_size
        * config.sequence_len
        * config.n_embd
        * config.n_layer
        * compute_bytes
        * effective_activation_multiplier
    )
    unsharded_activation_bytes = backbone_activation_bytes
    # CP would shard the sequence dimension. This is a projection only: current
    # nanochat CP execution is blocked by RoPE/attention semantics.
    activation_bytes_per_rank = unsharded_activation_bytes / context_parallel_size
    backbone_structural_total = max(
        activations["structural_total"],
        1,
    )
    activation_breakdown_bytes = {
        key: (backbone_activation_bytes / context_parallel_size)
        * value
        / backbone_structural_total
        for key, value in activations.items()
        if key != "structural_total"
    }

    token_rows = device_batch_size * config.sequence_len
    valid_rows = math.ceil(token_rows * valid_token_ratio)
    if loss_impl in {"none", "liger_fused"}:
        projected_rows = 0
    elif loss_impl == "full":
        projected_rows = token_rows
    elif loss_impl == "valid_only":
        projected_rows = valid_rows
    elif loss_impl == "chunked":
        projected_rows = min(loss_chunk_size, token_rows)
    else:
        projected_rows = min(loss_chunk_size, valid_rows)
    padded_vocab = resolve_padded_vocab_size(
        config.vocab_size,
        config.pad_vocab_size_to,
    )
    # _compute_logits first creates a compute-dtype padded-vocab projection,
    # then a cropped fp32 logits tensor. CE may need another fp32
    # vocabulary-sized temporary, so count two fp32 tensors conservatively.
    logits_bytes = projected_rows * (padded_vocab * compute_bytes + 2 * config.vocab_size * 4)

    optimizer_workspace_bytes = 0
    if optimizer_impl == "muon":
        collective_world = dp_size if distributed_backend == "muon_zero2" else 1
        optimizer_workspace_bytes = (
            _muon_collective_workspace_bytes(config, collective_world) / tensor_parallel_size
        )
        if collective_world > 1:
            # Large AdamW-owned tables retain a reduce-scatter output slice in
            # addition to their already-counted full gradient.
            optimizer_workspace_bytes += replicated_param_bytes / collective_world

    fsdp_collective_workspace_bytes = 0
    if distributed_backend == "fsdp2":
        largest_unit = _largest_fsdp_unit_elements(config, counts)
        # Low-precision parameter all-gather plus fp32 gradient reduce-scatter
        # buffer for the largest explicitly wrapped FSDP unit.
        fsdp_collective_workspace_bytes = largest_unit * (compute_bytes + 4)
    runtime_bytes = runtime_overhead_gib * (1024**3)
    training_total = (
        parameter_bytes_per_rank
        + gradient_bytes_per_rank
        + optimizer_bytes_per_rank
        + optimizer_workspace_bytes
        + fsdp_collective_workspace_bytes
        + activation_bytes_per_rank
        + logits_bytes
        + training_rope_cache_bytes
        + runtime_bytes
    )

    inference_context = config.sequence_len if inference_context is None else inference_context
    if inference_context <= 0:
        raise ValueError("inference_context must be positive")
    inference_rope_cache_bytes = inference_context * head_dim * compute_bytes
    kv_bytes = (
        inference_batch_size
        * inference_context
        * config.n_layer
        * 2
        * config.n_kv_head
        * head_dim
        * compute_bytes
    )
    inference_total = (
        parameter_bytes_per_rank + kv_bytes + inference_rope_cache_bytes + runtime_bytes
    )
    budget_bytes = gpu_memory_gib * (1024**3) if gpu_memory_gib else None

    recommendations = []
    if budget_bytes is not None and training_total > budget_bytes:
        fixed = (
            parameter_bytes_per_rank
            + gradient_bytes_per_rank
            + optimizer_bytes_per_rank
            + optimizer_workspace_bytes
            + fsdp_collective_workspace_bytes
            + logits_bytes
            + training_rope_cache_bytes
            + runtime_bytes
        )
        available = max(budget_bytes - fixed, 1)
        per_sample = max(activation_bytes_per_rank / device_batch_size, 1)
        feasible_batch_size = math.floor(available / per_sample)
        if feasible_batch_size >= 1:
            recommendations.append(f"reduce --device-batch-size to <= {feasible_batch_size}")
        else:
            recommendations.append(
                "no positive device batch size fits this budget; reduce sequence/model size, "
                "use executable model/context parallelism, or increase memory"
            )
    if loss_impl in {"full", "valid_only"}:
        recommendations.append("use chunked cross entropy to avoid materializing full logits")
    elif loss_impl == "liger_fused":
        recommendations.append(
            "liger_fused avoids materialized full logits when liger-kernel is installed"
        )
    if distributed_backend == "replicated" and dp_size > 1:
        recommendations.append(
            "data-parallel optimizer sharding can reduce optimizer state per rank"
        )

    memory_bytes = {
        "parameters_per_rank": parameter_bytes_per_rank,
        "inference_active_parameters_per_rank": inference_active_parameter_bytes_per_rank,
        "gradients_per_rank": gradient_bytes_per_rank,
        "optimizer_per_rank": optimizer_bytes_per_rank,
        "optimizer_workspace_per_rank": optimizer_workspace_bytes,
        "fsdp_collective_workspace_per_rank": fsdp_collective_workspace_bytes,
        "activations_per_rank": activation_bytes_per_rank,
        "activation_breakdown_per_rank": activation_breakdown_bytes,
        "logits_per_rank": logits_bytes,
        "training_rope_cache_per_rank": training_rope_cache_bytes,
        "runtime_overhead_per_rank": runtime_bytes,
        "training_total_per_rank": training_total,
        "inference_kv_cache_per_rank": kv_bytes,
        "inference_rope_cache_per_rank": inference_rope_cache_bytes,
        "inference_total_per_rank": inference_total,
    }
    memory_gib = {
        "parameters": gib(parameter_bytes_per_rank),
        "inference_active_parameters": gib(inference_active_parameter_bytes_per_rank),
        "gradients": gib(gradient_bytes_per_rank),
        "optimizer_per_gpu": gib(optimizer_bytes_per_rank),
        "optimizer_workspace": gib(optimizer_workspace_bytes),
        "fsdp_collective_workspace": gib(fsdp_collective_workspace_bytes),
        "activations": gib(activation_bytes_per_rank),
        "activation_breakdown": {
            key: gib(value) for key, value in activation_breakdown_bytes.items()
        },
        "logits": gib(logits_bytes),
        "training_rope_cache": gib(training_rope_cache_bytes),
        "runtime_overhead": runtime_overhead_gib,
        "training_total_per_gpu": gib(training_total),
        "inference_kv_cache": gib(kv_bytes),
        "inference_rope_cache": gib(inference_rope_cache_bytes),
        "inference_total_per_gpu": gib(inference_total),
    }
    parallel_requested = tensor_parallel_size > 1 or context_parallel_size > 1 or sequence_parallel
    model_structure = {
        "architecture": "dense_decoder_only",
        "layers": config.n_layer,
        "hidden_size": config.n_embd,
        "attention_heads": config.n_head,
        "kv_heads": config.n_kv_head,
        "context_length": config.sequence_len,
        "vocab_size": config.vocab_size,
        "mlp_activation": config.mlp_activation,
        "mlp_hidden_mult": config.mlp_hidden_mult,
        "tied_embeddings": bool(config.tie_embedding),
        "total_parameters": counts["total"],
        "stored_parameters": counts["total"],
        "trainable_parameters": counts["total"],
        "training_activated_parameters_per_token": counts["total"],
        "activated_parameters_per_token": counts["inference_active"],
        "inference_activated_parameters_per_token": counts["inference_active"],
    }
    return {
        "schema": "nanochat.memory_estimate.v2",
        "report_kind": "analytical_preflight",
        "config": asdict(config),
        "model_structure": model_structure,
        "inputs": {
            "device_batch_size": device_batch_size,
            "world_size": world_size,
            "data_parallel_size": dp_size,
            "tensor_parallel_size": tensor_parallel_size,
            "context_parallel_size": context_parallel_size,
            "sequence_parallel": sequence_parallel,
            "optimizer_impl": optimizer_impl,
            "distributed_backend": distributed_backend,
            "dtype": dtype,
            "activation_checkpointing": activation_checkpointing,
            "activation_checkpointing_fraction": (activation_checkpointing_fraction),
            "effective_activation_multiplier": (effective_activation_multiplier),
            "activation_multiplier": activation_multiplier,
            "loss_impl": loss_impl,
            "loss_chunk_size": loss_chunk_size,
            "valid_token_ratio": valid_token_ratio,
            "projected_loss_rows_at_peak": projected_rows,
            "gpu_memory_gib": gpu_memory_gib,
        },
        "parameter_counts": counts,
        "activation_elements": activations,
        "memory_bytes": memory_bytes,
        "memory_gib": memory_gib,
        "fits_training": None if budget_bytes is None else training_total <= budget_bytes,
        "parallelism_projection": {
            "requested": parallel_requested,
            "execution_validated": not parallel_requested,
            "note": (
                "TP/CP numbers are projected only; current Muon/RoPE/attention blockers prevent execution"
                if parallel_requested
                else "default data-parallel/single-rank estimate"
            ),
        },
        "assumptions": [
            "analytical estimate, not a measured CUDA peak",
            "Linear/scalar master parameters and gradients use fp32",
            "legacy token embeddings use compute dtype except fp16; FSDP2 keeps fp32 token-embedding master shards",
            "Muon state uses a configurable conservative multiplier",
            "activation storage is an equivalent residual-stream multiplier and depends on compiler/kernel behavior",
            "loss/logit workspace includes padded compute-dtype projection plus two cropped fp32 vocabulary tensors",
            "RoPE cos/sin cache is shared across layers and heads and counted at the active context length",
            "Muon optimizer workspace includes padded phase-1 collective buffers grouped by matrix shape",
            "FSDP2 collective workspace assumes blocks and large embedding/lm-head tables are wrapped separately",
            "runtime_overhead is a user-provided reserve for allocator/compiler/NCCL workspaces",
            (
                "FSDP2 parameters, gradients and AdamW states are divided by the DP shard size; the largest wrapped-unit collective buffer is estimated explicitly"
                if distributed_backend == "fsdp2"
                else "Muon ZeRO-2 shards optimizer state only; parameters and gradients remain replicated across DP ranks"
                if distributed_backend == "muon_zero2"
                else "parameters, gradients and optimizer state are replicated across DP ranks"
            ),
        ],
        "recommendations": recommendations,
    }


def format_training_memory_report(report: dict) -> str:
    mem = report["memory_gib"]
    counts = report["parameter_counts"]
    lines = [
        "nanochat training memory preflight (analytical, not measured)",
        f"  optimizer/backend: {report['inputs']['optimizer_impl']} / {report['inputs']['distributed_backend']}",
        (
            f"  parameters: {counts['total']:,} stored/trainable; "
            f"{counts['inference_active']:,} active during inference; "
            f"{mem['parameters']:.2f} GiB/rank"
        ),
        f"  gradients: {mem['gradients']:.2f} GiB/rank",
        f"  optimizer: {mem['optimizer_per_gpu']:.2f} GiB/rank",
        f"  optimizer workspace: {mem['optimizer_workspace']:.2f} GiB/rank",
        f"  FSDP collective workspace: {mem['fsdp_collective_workspace']:.2f} GiB/rank",
        f"  activations: {mem['activations']:.2f} GiB/rank",
        f"  loss/logit workspace: {mem['logits']:.2f} GiB/rank",
        f"  RoPE cache: {mem['training_rope_cache']:.2f} GiB/rank",
        f"  runtime reserve: {mem['runtime_overhead']:.2f} GiB/rank",
        f"  estimated training total: {mem['training_total_per_gpu']:.2f} GiB/rank",
    ]
    if report["fits_training"] is not None:
        lines.append(f"  fits configured budget: {report['fits_training']}")
    lines.extend(f"  recommend: {recommendation}" for recommendation in report["recommendations"])
    return "\n".join(lines)
