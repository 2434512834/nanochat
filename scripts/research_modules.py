"""Compose one-factor BASE trials from replaceable, explicitly owned option sets."""
import json
import math
import re
from collections import Counter

from nanochat.attention import BUDGETED
from nanochat.model_config import bind_model_config
from scripts.model_scale import preview_model

# A component owns all of its knobs. Switching components removes the old
# settings, including flags with no inverse (for example --shared-expert).
FIELDS = {
    "attention": {"attention", "dsa-top-k", "dsa-mla", "dsa-index-heads", "dsa-index-dim",
                  "dsa-index-pattern", "qsa-budget", "qsa-index-dim", "qsa-rope-dim", "sparse-budget",
                  "csa-learned-pool", "index-refresh-threshold", "dsa-score-gap", "qsa-multiscale",
                  "qsa-adaptive", "window-pattern", "long-window", "short-window"},
    "ffn": {"ffn-activation", "ffn-hidden-dim", "ffn-expansion", "ffn-align"},
    "initialization": {"depth-init"},
    "attention_gate": {"attention-output-gate"},
    "residual": {"residual-mode", "residual-streams", "residual-span", "gated-residual"},
    "position": {"position", "rope-mode", "rope-factor"},
    "experts": {"model-type", "experts", "expert-top-k", "first-dense-layers", "expert-hidden-dim",
                "expert-latent-dim", "shared-expert", "router-bias-rate", "router-balance", "router-z-loss"},
    "optimizer": {"matrix-optimizer", "gdn-qkv-split", "muon-ns-steps"},
}

# These controls affect training without changing the model configuration.
TRAINING_CONTROLS = ("matrix_optimizer", "gdn_qkv_split", "muon_ns_steps", "router_balance", "router_z_loss")


def components(spec):
    """Return baseline options plus complete independent replacements, never a product."""
    if set(spec) - {"base", "seeds", "modules", "vocab_size", "only"}:
        raise ValueError("Module recipes use base, modules, seeds and optional vocab_size")
    modules = spec["modules"]
    if not isinstance(modules, dict) or not modules or not modules.keys() <= FIELDS.keys():
        raise ValueError(f"Unknown or empty modules. Choose from {sorted(FIELDS)}")
    selected = spec.get("only", list(modules))
    if (not isinstance(selected, list) or not selected
            or any(not isinstance(key, str) or key not in modules for key in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("Expected distinct module names present in this recipe")
    baseline = {}
    choices = {}
    for module, options in modules.items():
        if not isinstance(options, dict) or "baseline" not in options:
            raise ValueError(f"{module} needs a baseline")
        overlap = FIELDS[module].intersection(spec["base"])
        if overlap:
            raise ValueError(f"Move {sorted(overlap)} from base to the {module} baseline")
        for label, fields in options.items():
            if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", label) or not isinstance(fields, dict):
                raise ValueError(f"Invalid {module} option {label!r}")
            if not fields.keys() <= FIELDS[module]:
                raise ValueError(f"{module}.{label} cannot change {sorted(fields.keys() - FIELDS[module])}")
            if fields.get("model-type") == "moe" and fields.get("experts") == 0:
                raise ValueError("MoE needs a positive expert count or the implicit default")
            fields = fields.copy()
            if "position" in fields:
                if not isinstance(fields["position"], dict):
                    raise ValueError("position must be a JSON object")
                fields["position"] = json.dumps(fields["position"], sort_keys=True, allow_nan=False,
                                                separators=(",", ":"))
            if label == "baseline":
                baseline.update(fields)
            elif module in selected:
                choices[f"{module}__{label}"] = (module, fields)
    if not choices:
        raise ValueError("No alternatives in the selected modules")
    variants = {"baseline": baseline}
    for name, (module, replacement) in choices.items():
        variants[name] = {k: v for k, v in baseline.items() if k not in FIELDS[module]} | replacement
    return variants


def describe(args, vocab_size):
    """Resolve the actual model layout before touching an experiment directory."""
    for option, supported in (("qsa_budget", ("gdn+qsa",)), ("dsa_top_k", ("dsa",)),
                              ("sparse_budget", BUDGETED)):
        if getattr(args, option) is not None and args.attention not in supported:
            raise ValueError(f"Unused {option} with attention {args.attention}")
    if args.ffn_hidden_dim is not None and args.ffn_expansion is not None:
        raise ValueError("Choose one FFN width policy")
    if args.model_type == "dense" and args.experts:
        raise ValueError("Dense FFN cannot have routed experts")
    if args.matrix_optimizer == "adamw" and (
            args.expert_parallel or args.gdn_qkv_split != "whole" or args.muon_ns_steps != 5):
        raise ValueError("AdamW cannot use expert sharding or Muon-only tuning")
    if args.router_bias_rate and args.router_balance:
        raise ValueError("Choose either bias-based or loss-based balancing")
    model = preview_model(args, vocab_size, args.compute_dtype if args.compute_dtype != "auto" else None)
    cfg = model.config
    layers = Counter(type(block.attn).__name__ for block in model.transformer.h)
    if args.gdn_qkv_split != "whole" and not layers["GatedDeltaNet"]:
        raise ValueError("QKV splitting requires GatedDeltaNet")
    if not cfg.experts and (args.router_balance or args.router_z_loss):
        raise ValueError("Router losses require experts")
    if args.residual_gate_probe_every and cfg.residual_mode != "learned" and not cfg.qwen_gated_streams:
        raise ValueError("This trial cannot collect residual gate probes")
    binding = bind_model_config(cfg)
    return dict(model_config_sha256=binding["model_config_sha256"], model_config=binding["model_config"],
                window_sizes=model.window_sizes,
                dense_ffn_layers=sum(not hasattr(block.mlp, "experts") for block in model.transformer.h),
                layers=dict(layers), kv_heads=cfg.n_kv_head, activation=cfg.ffn_activation,
                ffn_width=cfg.ffn_hidden_dim, residual=cfg.residual_mode, residual_span=cfg.residual_span,
                position=binding["model_config"].get("position"), rope=cfg.rope_mode,
                rope_factor=cfg.rope_factor, experts=cfg.experts, expert_top_k=cfg.expert_top_k,
                **{key: getattr(args, key) for key in TRAINING_CONTROLS}, context=cfg.sequence_len,
                rotary_initial_positions=model.cos.size(1), rotary_capacity=model.rotary_capacity)


def check_distinct(layouts):
    seen = {}
    for name, layout in layouts.items():
        # Preserve the real checkpoint digest in the report. Compare actual
        # layer windows (including the forced full final layer) and scaling.
        config = layout["model_config"].copy()
        if config.get("depth_init") == "scaled" and config["n_layer"] <= 6:
            config.pop("depth_init")
        for option in ("long_window", "short_window", "window_pattern"):
            config.pop(option, None)
        if not layout["dense_ffn_layers"] and (config.get("expert_hidden_dim") or
                config.get("expert_latent_dim") and not config.get("shared_expert")):
            config.pop("ffn_hidden_dim", None)
        if layout["rope_factor"] == 1 and layout["rope"] in ("linear", "ntk"):
            config.pop("rope_mode")
        settings = (config, layout["window_sizes"], *(layout[k] for k in TRAINING_CONTROLS))
        key = json.dumps(settings, sort_keys=True, allow_nan=False)
        if key in seen:
            raise ValueError(f"{name} and {seen[key]} have identical effective settings")
        seen[key] = name


def verify_module_schedule(row, meta, options):
    """Verify each BASE checkpoint and return the decay used for comparison across trials."""
    for key in TRAINING_CONTROLS:
        if meta["user_config"].get(key) != getattr(options, key):
            raise ValueError(f"Checkpoint differs from the selected module on {key}")
    independent = True if options.independent_documents is None else options.independent_documents
    for key, expected in (("independent_documents", independent), ("reset_document_positions", False)):
        if meta["training_policy"].get(key) is not expected:
            raise ValueError(f"Checkpoint differs from the planned document policy on {key}")
    schedule = meta["training_schedule"]
    if schedule.get("matrix_optimizer", "muon") != options.matrix_optimizer:
        raise ValueError("Optimizer schedule differs from module selection")
    for key in ("warmup_steps", "warmdown_ratio", "final_lr_frac"):
        if type(schedule.get(key)) not in (int, float) or schedule[key] != getattr(options, key):
            raise ValueError(f"Checkpoint differs from the planned schedule on {key}")
    # BASE scales decay using an architecture-dependent D12 reference and
    # may cap it for short runs. Equal CLI values do not imply equal decay.
    decay = schedule.get(f"effective_{options.matrix_optimizer}_decay")
    if (type(decay) not in (int, float) or not 0 <= decay < math.inf
            or (options.weight_decay == 0 and decay != 0)):
        raise ValueError("Missing or invalid effective matrix decay")
    if row.get("effective_matrix_decay", decay) != decay:
        raise ValueError("Saved trial effective matrix decay differs from checkpoint")
    row["effective_matrix_decay"] = decay
    return decay


def module_results(rows, spec):
    """Keep changes in parameter budgets explicit, including unequal-size architectures."""
    result = {}
    for name in components(spec):
        if name == "baseline":
            continue
        pairs = {}
        for seed in spec["seeds"]:
            left, right = (rows[f"{choice}-seed{seed}"] for choice in (name, "baseline"))
            for field in ("supervised_tokens", "tokens", "steps", "effective_matrix_decay", "train_dataset_signature",
                          "validation_data_fingerprint", "validation_scored_bytes", "tokenizer_sha256"):
                if left[field] != right[field]:
                    raise ValueError(f"{name} seed {seed} differs on {field}")
            pairs[str(seed)] = {field: left[field] - right[field] for field in
                                ("bpb", "params", "active_matmul_params", "estimated_flops")}
        result[name] = dict(module=name.split("__", 1)[0], by_seed=pairs,
                            equal_parameter_count=all(p["params"] == 0 for p in pairs.values()))
    return result
