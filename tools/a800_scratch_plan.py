"""A800 single-GPU scratch-training model plan utilities outside the core package."""

from __future__ import annotations

import argparse
import json
import math
import shlex
from pathlib import Path
from typing import Any

from nanochat.model.gpt_config import GPTConfig
from nanochat.memory_report import estimate_training_memory, parameter_counts

PLAN_SCHEMA = "nanochat.a800_qwen3_scratch_plan.v2"
DEFAULT_PLAN_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "a800_qwen3_scratch.example.json"
)


def _require_mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return value


def _require_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_nonnegative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _require_bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a JSON boolean")
    return value


def _optional_float(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _require_positive_float(value: Any, *, name: str) -> float:
    result = _optional_float(value, name=name)
    if result is None:
        raise TypeError(f"{name} must be a number")
    return result


def _require_nonnegative_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _require_choice(value: Any, *, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of: {', '.join(choices)}")
    return value


def _repo_relative(path: str | Path) -> str:
    root = Path(__file__).resolve().parents[1]
    try:
        return str(Path(path).resolve().relative_to(root))
    except ValueError:
        return str(path)


def load_plan(path: str | Path | None = None) -> dict[str, Any]:
    """Load and minimally validate an A800 scratch plan JSON file."""
    plan_path = DEFAULT_PLAN_PATH if path is None else Path(path)
    with plan_path.open("r", encoding="utf-8") as handle:
        plan = json.load(handle)
    plan = _require_mapping(plan, name="plan")
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"unsupported plan schema {plan.get('schema')!r}; expected {PLAN_SCHEMA}")
    if plan.get("evidence_level") != "analytical_memory_estimate_only":
        raise ValueError("plan.evidence_level must declare analytical_memory_estimate_only")
    if _require_bool(
        plan.get("measured_on_target_hardware"),
        name="plan.measured_on_target_hardware",
    ):
        raise ValueError("the bundled analytical plan cannot claim target-hardware measurement")
    if plan.get("horizon_evidence") != "explicit_heuristic_not_quality_validated":
        raise ValueError(
            "plan.horizon_evidence must declare explicit_heuristic_not_quality_validated"
        )
    _require_mapping(plan.get("hardware"), name="hardware")
    tokenizer = _require_mapping(plan.get("tokenizer"), name="tokenizer")
    if not isinstance(tokenizer.get("presets"), list) or not tokenizer["presets"]:
        raise ValueError("tokenizer.presets must be a non-empty list")
    if not isinstance(plan.get("models"), list) or not plan["models"]:
        raise ValueError("models must be a non-empty list")
    return plan


def model_to_gpt_config(model: dict[str, Any]) -> GPTConfig:
    """Build the exact GPTConfig described by a scratch-plan model entry."""
    model = _require_mapping(model, name="model")
    training = _require_mapping(model.get("training"), name="model.training")
    model_name = model.get("name", "<unnamed>")
    removed_fields = {
        "qk_scale",
        "hierarchical_chunk_size",
        "hierarchical_subchunk_size",
        "hierarchical_summary_tokens",
        "hierarchical_global_layers",
        "hierarchical_bridge_interval",
        "hierarchical_summary_topk",
        "hierarchical_short_context_bypass",
        "hierarchical_summary_temperature",
        "hierarchical_summary_distance_bias",
        "hierarchical_multiscale",
        "attention_register_tokens",
        "attention_register_temperature",
        "attention_register_init_scale",
    }
    present_removed_fields = sorted(removed_fields & set(model))
    if present_removed_fields:
        raise ValueError(
            f"{model_name} uses removed architecture fields: "
            + ", ".join(present_removed_fields)
        )
    rope_theta = _require_positive_float(
        model.get("rope_theta", 1000000.0),
        name=f"{model_name}.rope_theta",
    )
    rope_scale = _require_positive_float(
        model.get("rope_scale", 1.0),
        name=f"{model_name}.rope_scale",
    )
    activation_layers = training.get("activation_checkpointing_layers", [])
    if not isinstance(activation_layers, list):
        raise TypeError(f"{model_name}.training.activation_checkpointing_layers must be a list")
    activation_layers = tuple(
        _require_nonnegative_int(
            layer,
            name=f"{model_name}.training.activation_checkpointing_layers[{index}]",
        )
        for index, layer in enumerate(activation_layers)
    )
    cfg = GPTConfig(
        sequence_len=_require_positive_int(
            model.get("sequence_len"),
            name=f"{model.get('name', '<unnamed>')}.sequence_len",
        ),
        vocab_size=_require_positive_int(
            model.get("vocab_size"),
            name=f"{model.get('name', '<unnamed>')}.vocab_size",
        ),
        n_layer=_require_positive_int(
            model.get("n_layer"),
            name=f"{model.get('name', '<unnamed>')}.n_layer",
        ),
        n_head=_require_positive_int(
            model.get("n_head"),
            name=f"{model.get('name', '<unnamed>')}.n_head",
        ),
        n_kv_head=_require_positive_int(
            model.get("n_kv_head"),
            name=f"{model.get('name', '<unnamed>')}.n_kv_head",
        ),
        n_embd=_require_positive_int(
            model.get("n_embd"),
            name=f"{model.get('name', '<unnamed>')}.n_embd",
        ),
        qk_norm=_require_bool(
            model.get("qk_norm", True),
            name=f"{model.get('name', '<unnamed>')}.qk_norm",
        ),
        mlp_activation=str(model.get("mlp_activation", "swiglu")),
        mlp_hidden_mult=_optional_float(
            model.get("mlp_hidden_mult"),
            name=f"{model.get('name', '<unnamed>')}.mlp_hidden_mult",
        ),
        tie_embedding=_require_bool(
            model.get("tie_embedding", False),
            name=f"{model.get('name', '<unnamed>')}.tie_embedding",
        ),
        lm_head_bias=_require_bool(
            model.get("lm_head_bias", False),
            name=f"{model.get('name', '<unnamed>')}.lm_head_bias",
        ),
        norm_eps=_require_positive_float(
            model.get("norm_eps", 1e-6),
            name=f"{model.get('name', '<unnamed>')}.norm_eps",
        ),
        rope_theta=rope_theta,
        rope_scaling=str(model.get("rope_scaling", "none")),
        rope_scale=rope_scale,
        attention_pattern=str(model.get("attention_pattern", "full")),
        local_attention_window=_require_nonnegative_int(
            model.get("local_attention_window", 0),
            name=f"{model_name}.local_attention_window",
        ),
        global_attention_tokens=_require_nonnegative_int(
            model.get("global_attention_tokens", 0),
            name=f"{model_name}.global_attention_tokens",
        ),
        residual_init=str(model.get("residual_init", "standard")),
        qkv_fusion=_require_bool(
            model.get("qkv_fusion", False),
            name=f"{model_name}.qkv_fusion",
        ),
        activation_checkpointing_mode=str(training.get("activation_checkpointing_mode", "full")),
        activation_checkpointing_interval=_require_positive_int(
            training.get("activation_checkpointing_interval", 1),
            name=f"{model_name}.training.activation_checkpointing_interval",
        ),
        activation_checkpointing_layers=activation_layers,
    )
    cfg.validate()
    head_dim = cfg.n_embd // cfg.n_head
    expected_head_dim = model.get("head_dim")
    if expected_head_dim is not None:
        expected_head_dim = _require_positive_int(
            expected_head_dim,
            name=f"{model_name}.head_dim",
        )
    if expected_head_dim is not None and expected_head_dim != head_dim:
        raise ValueError(
            f"{model.get('name', '<unnamed>')}.head_dim={expected_head_dim} "
            f"does not match nanochat-derived head_dim={head_dim}"
        )
    return cfg


def base_train_aspect_ratio(*, n_layer: int, n_embd: int, head_dim: int) -> int:
    """Find an integer aspect ratio that makes base_train resolve n_embd exactly."""
    n_layer = _require_positive_int(n_layer, name="n_layer")
    n_embd = _require_positive_int(n_embd, name="n_embd")
    head_dim = _require_positive_int(head_dim, name="head_dim")
    for aspect_ratio in range(1, n_embd + 1):
        resolved = ((n_layer * aspect_ratio + head_dim - 1) // head_dim) * head_dim
        if resolved == n_embd:
            return aspect_ratio
    raise ValueError(
        f"cannot express hidden size {n_embd} with depth={n_layer} and head_dim={head_dim}"
    )


def build_base_train_args(model: dict[str, Any]) -> list[str]:
    """Return a launch argument list for scripts.base_train."""
    cfg = model_to_gpt_config(model)
    training = _require_mapping(model.get("training"), name="model.training")
    head_dim = cfg.n_embd // cfg.n_head
    aspect_ratio = base_train_aspect_ratio(
        n_layer=cfg.n_layer,
        n_embd=cfg.n_embd,
        head_dim=head_dim,
    )
    optimizer_impl = _require_choice(
        training.get("optimizer_impl", "muon"),
        name="optimizer_impl",
        choices=("muon", "adamw"),
    )
    hardware_preset = _require_choice(
        training.get("hardware_preset", "a800"),
        name="hardware_preset",
        choices=("off", "auto", "a800", "a100"),
    )
    distributed_backend = _require_choice(
        training.get("base_train_distributed_backend", "legacy"),
        name="base_train_distributed_backend",
        choices=("legacy", "fsdp2"),
    )
    loss_impl = _require_choice(
        training.get("loss_impl", "chunked"),
        name="loss_impl",
        choices=("full", "chunked", "liger_fused"),
    )
    if distributed_backend == "fsdp2" and optimizer_impl != "adamw":
        raise ValueError("base_train fsdp2 plans require optimizer_impl='adamw'")
    if cfg.tie_embedding and optimizer_impl != "adamw":
        raise ValueError("tie_embedding plans require optimizer_impl='adamw'")
    if cfg.qkv_fusion and optimizer_impl != "adamw":
        raise ValueError("qkv_fusion plans require optimizer_impl='adamw'")
    memory_preflight_gib = _require_nonnegative_float(
        training.get("memory_preflight_gib", 76.0),
        name="memory_preflight_gib",
    )
    runtime_overhead_gib = _require_nonnegative_float(
        training.get("runtime_overhead_gib", 4.0),
        name="runtime_overhead_gib",
    )
    args = [
        "python",
        "-m",
        "scripts.base.base_train",
        "--device-type",
        "cuda",
        "--hardware-preset",
        hardware_preset,
        "--distributed-backend",
        distributed_backend,
        "--depth",
        str(cfg.n_layer),
        "--aspect-ratio",
        str(aspect_ratio),
        "--head-dim",
        str(head_dim),
        "--kv-heads",
        str(cfg.n_kv_head),
        "--max-seq-len",
        str(cfg.sequence_len),
        "--norm-eps",
        str(cfg.norm_eps),
        "--rope-theta",
        str(cfg.rope_theta),
        "--rope-scaling",
        cfg.rope_scaling,
        "--rope-scale",
        str(cfg.rope_scale),
        "--attention-pattern",
        cfg.attention_pattern,
        "--local-attention-window",
        str(cfg.local_attention_window),
        "--global-attention-tokens",
        str(cfg.global_attention_tokens),
        "--mlp-activation",
        cfg.mlp_activation,
        "--optimizer-impl",
        optimizer_impl,
        "--device-batch-size",
        str(_require_positive_int(training.get("device_batch_size"), name="device_batch_size")),
        "--total-batch-size",
        str(_require_positive_int(training.get("total_batch_size"), name="total_batch_size")),
        "--activation-checkpointing-mode",
        cfg.activation_checkpointing_mode,
        "--loss-impl",
        loss_impl,
        "--loss-chunk-size",
        str(_require_positive_int(training.get("loss_chunk_size", 1024), name="loss_chunk_size")),
        "--memory-preflight-gib",
        str(memory_preflight_gib),
        "--memory-runtime-overhead-gib",
        str(runtime_overhead_gib),
        "--model-tag",
        str(model.get("name", "a800_scratch")),
    ]
    horizon_fields = tuple(
        name
        for name in ("num_iterations", "target_flops", "target_tokens_per_param")
        if training.get(name) is not None
    )
    if len(horizon_fields) != 1:
        raise ValueError(
            f"{model.get('name', '<unnamed>')}.training must set exactly one explicit "
            "horizon: num_iterations, target_flops, or target_tokens_per_param"
        )
    horizon_name = horizon_fields[0]
    if horizon_name == "num_iterations":
        horizon_value: int | float = _require_positive_int(
            training[horizon_name],
            name=f"{model.get('name', '<unnamed>')}.training.{horizon_name}",
        )
    else:
        horizon_value = _require_positive_float(
            training[horizon_name],
            name=f"{model.get('name', '<unnamed>')}.training.{horizon_name}",
    )
    args.extend(["--" + horizon_name.replace("_", "-"), str(horizon_value)])
    args.append("--qk-norm" if cfg.qk_norm else "--no-qk-norm")
    args.append("--tie-embedding" if cfg.tie_embedding else "--no-tie-embedding")
    args.append("--lm-head-bias" if cfg.lm_head_bias else "--no-lm-head-bias")
    args.append("--qkv-fusion" if cfg.qkv_fusion else "--no-qkv-fusion")
    args.extend(["--residual-init", cfg.residual_init])
    if cfg.mlp_hidden_mult is not None:
        args.extend(["--mlp-hidden-mult", str(cfg.mlp_hidden_mult)])
    if cfg.activation_checkpointing_mode == "selective":
        args.extend(
            [
                "--activation-checkpointing-interval",
                str(cfg.activation_checkpointing_interval),
            ]
        )
        if cfg.activation_checkpointing_layers:
            args.extend(
                [
                    "--activation-checkpointing-layers",
                    ",".join(str(layer) for layer in cfg.activation_checkpointing_layers),
                ]
            )
    if optimizer_impl == "adamw":
        adamw_lr = _optional_float(training.get("adamw_lr"), name="adamw_lr")
        if adamw_lr is None:
            raise ValueError("adamw presets must set training.adamw_lr")
        args.extend(["--adamw-lr", str(adamw_lr)])
        adamw_fused = _require_choice(
            training.get("adamw_fused", "off"),
            name="adamw_fused",
            choices=("off", "on", "auto"),
        )
        args.extend(["--adamw-fused", adamw_fused])
    elif "adamw_lr" in training or "adamw_fused" in training:
        raise ValueError("Muon plans cannot set adamw_lr or adamw_fused")
    return args


def estimate_model(
    plan: dict[str, Any],
    model: dict[str, Any],
    *,
    gpu_memory_gib: float | None = None,
) -> dict[str, Any]:
    """Return an analytical memory estimate, not a hardware benchmark."""
    cfg = model_to_gpt_config(model)
    training = _require_mapping(model.get("training"), name="model.training")
    hardware = _require_mapping(plan.get("hardware"), name="hardware")
    budget = _require_positive_float(
        hardware.get("single_gpu_budget_gib", 76.0)
        if gpu_memory_gib is None
        else gpu_memory_gib,
        name="gpu_memory_gib",
    )
    activation_mode = _require_choice(
        training.get("activation_checkpointing_mode", "full"),
        name="activation_checkpointing_mode",
        choices=("none", "full", "selective"),
    )
    memory_backend = _require_choice(
        training.get("memory_distributed_backend", "replicated"),
        name="memory_distributed_backend",
        choices=("replicated", "muon_zero2", "fsdp2"),
    )
    optimizer_impl = _require_choice(
        training.get("optimizer_impl", "muon"),
        name="optimizer_impl",
        choices=("muon", "adamw"),
    )
    report = estimate_training_memory(
        cfg,
        device_batch_size=_require_positive_int(
            training.get("device_batch_size"),
            name=f"{model.get('name', '<unnamed>')}.training.device_batch_size",
        ),
        world_size=1,
        compute_dtype=str(training.get("dtype", "bf16")),
        activation_checkpointing=activation_mode != "none",
        activation_checkpointing_fraction=1.0 if activation_mode == "full" else None,
        loss_impl=str(training.get("loss_impl", "chunked")),
        loss_chunk_size=_require_positive_int(
            training.get("loss_chunk_size", 1024),
            name=f"{model.get('name', '<unnamed>')}.training.loss_chunk_size",
        ),
        runtime_overhead_gib=_require_nonnegative_float(
            training.get(
                "runtime_overhead_gib",
                hardware.get("runtime_overhead_gib", 4.0),
            ),
            name="runtime_overhead_gib",
        ),
        gpu_memory_gib=budget,
        optimizer_impl=optimizer_impl,
        distributed_backend=memory_backend,
    )
    counts = parameter_counts(cfg)
    return {
        "name": model.get("name"),
        "evidence_level": "analytical_memory_estimate_only",
        "measured_on_target_hardware": False,
        "tier": model.get("tier"),
        "recommendation": model.get("recommendation"),
        "tokenizer_preset": model.get("tokenizer_preset"),
        "nanochat_exact": _require_bool(
            model.get("nanochat_exact", True),
            name=f"{model.get('name', '<unnamed>')}.nanochat_exact",
        ),
        "qwen3_reference": model.get("qwen3_reference"),
        "head_dim": cfg.n_embd // cfg.n_head,
        "gqa_group_size": cfg.n_head // cfg.n_kv_head,
        "parameter_count": counts["total"],
        "parameter_b": counts["total"] / 1_000_000_000,
        "fits_training": report["fits_training"],
        "training_gib": report["memory_gib"]["training_total_per_gpu"],
        "base_train_args": (base_train_args := build_base_train_args(model)),
        "base_train_command": shlex.join(base_train_args),
        "estimate": report,
    }


def estimate_plan(
    plan: dict[str, Any],
    *,
    include_upper: bool = True,
    gpu_memory_gib: float | None = None,
) -> list[dict[str, Any]]:
    _require_bool(include_upper, name="include_upper")
    estimates = []
    for model in plan["models"]:
        if not _require_bool(
            model.get("scratch_feasible", True),
            name=f"{model.get('name', '<unnamed>')}.scratch_feasible",
        ):
            continue
        if not include_upper and model.get("tier") == "upper":
            continue
        estimates.append(estimate_model(plan, model, gpu_memory_gib=gpu_memory_gib))
    return estimates


def render_markdown_table(estimates: list[dict[str, Any]]) -> str:
    lines = [
        "| preset | params | tokenizer | L | d_model | heads q/kv | seq | batch | opt | estimated GiB | estimated fit |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for item in estimates:
        cfg = item["estimate"]["config"]
        inputs = item["estimate"]["inputs"]
        lines.append(
            "| {name} | {params:.2f}B | {tok} | {layers} | {hidden} | "
            "{heads}/{kv} | {seq} | {batch} | {opt} | {gib:.2f} | {fit} |".format(
                name=item["name"],
                params=item["parameter_b"],
                tok=item["tokenizer_preset"],
                layers=cfg["n_layer"],
                hidden=cfg["n_embd"],
                heads=cfg["n_head"],
                kv=cfg["n_kv_head"],
                seq=cfg["sequence_len"],
                batch=inputs["device_batch_size"],
                opt=inputs["optimizer_impl"],
                gib=item["training_gib"],
                fit="yes" if item["fits_training"] else "no",
            )
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate analytical A800 scratch-memory candidates; this does not benchmark training"
    )
    parser.add_argument("--plan", default=str(DEFAULT_PLAN_PATH))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-upper", action="store_true", help="hide tight upper-limit presets")
    parser.add_argument("--gpu-memory-gib", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    plan = load_plan(args.plan)
    estimates = estimate_plan(
        plan,
        include_upper=not args.no_upper,
        gpu_memory_gib=args.gpu_memory_gib,
    )
    if args.json:
        print(json.dumps(estimates, indent=2, sort_keys=True))
    else:
        print(render_markdown_table(estimates))
        print()
        print(f"plan: {_repo_relative(args.plan)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
