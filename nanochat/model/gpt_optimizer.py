"""Optimizer construction for dense GPT models."""

import argparse
import inspect
import math
from collections.abc import Mapping

import torch

from nanochat.common import print0
from nanochat.model.optim import MuonAdamW
from nanochat.model.optimizer_config import normalize_muon_extensions


ADAMW_DECAY_GROUPS = ("embedding", "lm_head", "norm", "bias", "matrix")


def add_adamw_decay_arguments(parser):
    for group in ADAMW_DECAY_GROUPS:
        parser.add_argument(
            f"--adamw-{group.replace('_', '-')}-weight-decay", type=float, default=argparse.SUPPRESS,
            help=f"override standard AdamW weight decay for {group} parameters",
        )


def adamw_decay_overrides(args):
    overrides = {group: getattr(args, f"adamw_{group}_weight_decay") for group in ADAMW_DECAY_GROUPS
                 if hasattr(args, f"adamw_{group}_weight_decay")}
    if overrides and args.optimizer_impl != "adamw":
        raise ValueError("AdamW group weight decays require --optimizer-impl=adamw")
    return overrides


def _finite_nonnegative(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite non-negative number")
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


def inherit_adamw_decay_overrides(args, checkpoint_config):
    """Restore saved group overrides before checking the exact-resume contract."""
    overrides = {}
    for group in ADAMW_DECAY_GROUPS:
        name = f"adamw_{group}_weight_decay"
        option = "--" + name.replace("_", "-")
        if name not in checkpoint_config:
            if hasattr(args, name):
                raise ValueError(f"cannot resume with {option}; checkpoint has no such override")
            continue
        saved = _finite_nonnegative(f"checkpoint user_config.{name}", checkpoint_config[name])
        requested = getattr(args, name, saved)
        if not math.isclose(requested, saved, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f"cannot resume with {option}={requested}; checkpoint uses {saved}")
        overrides[name] = saved
    vars(args).update(overrides)


def _finite_positive(name, value):
    value = _finite_nonnegative(name, value)
    if value == 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def _dedupe(parameters):
    unique = []
    seen = set()
    for parameter in parameters:
        parameter_id = id(parameter)
        if parameter.requires_grad and parameter_id not in seen:
            seen.add(parameter_id)
            unique.append(parameter)
    return unique


def _parameter_name_map(model):
    """Return one stable diagnostic name for every trainable Parameter."""
    return {
        id(parameter): name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def _parameter_storage_key(parameter):
    """Return a process-local identity for one non-empty dense parameter storage."""
    tensor = parameter.to_local() if hasattr(parameter, "to_local") else parameter
    if tensor.device.type == "meta" or tensor.numel() == 0:
        return None
    if tensor.layout != torch.strided:
        raise RuntimeError(
            "optimizer parameter storage validation only supports dense strided tensors"
        )
    storage = tensor.untyped_storage()
    return (
        tensor.device.type,
        tensor.device.index,
        storage.data_ptr(),
        storage.nbytes(),
    )


def _validate_optimizer_parameter_coverage(model, param_groups):
    """Require every trainable Parameter and storage in exactly one optimizer group."""
    expected = _parameter_name_map(model)
    locations = {}
    storage_locations = {}
    duplicates = []
    storage_aliases = []
    unexpected = []
    for group_index, group in enumerate(param_groups):
        parameters = group.get("params")
        if parameters is None:
            raise RuntimeError(f"optimizer group {group_index} has no params entry")
        for parameter_index, parameter in enumerate(parameters):
            if not isinstance(parameter, torch.nn.Parameter):
                raise TypeError(
                    "optimizer parameter groups must contain torch.nn.Parameter "
                    f"objects, got {type(parameter).__name__} at "
                    f"group {group_index}, index {parameter_index}"
                )
            parameter_id = id(parameter)
            location = f"group {group_index}, index {parameter_index}"
            if parameter_id in locations:
                duplicates.append(
                    f"{expected.get(parameter_id, '<non-model parameter>')} "
                    f"({locations[parameter_id]} and {location})"
                )
            else:
                locations[parameter_id] = location
            if parameter_id not in expected:
                unexpected.append(location)
            storage_key = _parameter_storage_key(parameter)
            if storage_key is not None:
                previous = storage_locations.get(storage_key)
                if previous is not None and previous[0] != parameter_id:
                    storage_aliases.append(
                        f"{previous[1]} ({previous[2]}) and "
                        f"{expected.get(parameter_id, '<non-model parameter>')} "
                        f"({location})"
                    )
                else:
                    storage_locations[storage_key] = (
                        parameter_id,
                        expected.get(parameter_id, "<non-model parameter>"),
                        location,
                    )

    missing = [name for parameter_id, name in expected.items() if parameter_id not in locations]
    if missing or duplicates or storage_aliases or unexpected:
        details = []
        if missing:
            details.append("missing=" + ", ".join(sorted(missing)))
        if duplicates:
            details.append("duplicated=" + "; ".join(duplicates))
        if storage_aliases:
            details.append("shared_storage=" + "; ".join(storage_aliases))
        if unexpected:
            details.append("unexpected=" + ", ".join(unexpected))
        raise RuntimeError(
            "optimizer parameter coverage must include every trainable model "
            "Parameter and its storage exactly once: " + " | ".join(details)
        )


def _parameter_groups(model):
    if model.config.tie_embedding and model.lm_head.weight is not model.transformer.wte.weight:
        raise RuntimeError(
            "tie_embedding=True requires lm_head.weight and "
            "transformer.wte.weight to be the same Parameter"
        )
    matrix_params = []
    scalar_params = []
    for parameter in model.transformer.h.parameters():
        (matrix_params if parameter.ndim >= 2 else scalar_params).append(parameter)

    embedding_params = list(model.transformer.wte.parameters())
    lm_head_params = list(model.lm_head.parameters())
    if model.config.tie_embedding:
        lm_head_params = [
            parameter
            for parameter in lm_head_params
            if parameter is not model.transformer.wte.weight
        ]
    scalar_params.extend(model.final_norm.parameters())

    return tuple(
        _dedupe(parameters)
        for parameters in (
            matrix_params,
            scalar_params,
            embedding_params,
            lm_head_params,
        )
    )


def _mark_initial_lrs(optimizer):
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer


def optimizer_parameter_names(model, optimizer):
    """Bind serialized optimizer slots to model parameters at save time."""
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return [[names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups]


def build_adamw_optimizer(
    model,
    *,
    lr,
    weight_decay=0.0,
    fused="off",
    group_weight_decay=None,
):
    """Build standard AdamW without accepting Muon-only configuration."""
    lr = _finite_positive("lr", lr)
    weight_decay = _finite_nonnegative("weight_decay", weight_decay)
    if fused not in {"off", "on", "auto"}:
        raise ValueError("fused must be 'off', 'on', or 'auto'")

    parameter_groups = _parameter_groups(model)
    parameters = [parameter for group in parameter_groups for parameter in group]
    if not parameters:
        raise ValueError("AdamW requires at least one trainable parameter")
    options = {"kind": "adamw", "lr": lr, "betas": (0.9, 0.95), "eps": 1e-8,
               "weight_decay": weight_decay}
    if group_weight_decay is not None and (
        not isinstance(group_weight_decay, Mapping) or group_weight_decay.keys() - set(ADAMW_DECAY_GROUPS)
    ):
        raise ValueError("group_weight_decay must map recognized AdamW parameter groups to decay values")
    if not group_weight_decay:
        param_groups = [{**options, "params": parameters}]
    else:
        overrides = {group: _finite_nonnegative(f"AdamW {group} weight_decay", decay)
                     for group, decay in group_weight_decay.items()}
        if model.config.tie_embedding and "lm_head" in overrides:
            if overrides.get("embedding", overrides["lm_head"]) != overrides["lm_head"]:
                raise ValueError("tied embedding and LM head must use the same AdamW weight decay")
            overrides["embedding"] = overrides["lm_head"]
        names = _parameter_name_map(model)
        groups = {name: [] for name in ADAMW_DECAY_GROUPS}
        matrices, scalars, embeddings, head_params = parameter_groups
        for kind, candidates in (("matrix", matrices), ("norm", scalars),
                                 ("embedding", embeddings), ("lm_head", head_params)):
            for parameter in candidates:
                group = "bias" if names[id(parameter)].endswith(".bias") else kind
                groups[group].append(parameter)
        param_groups = [
            {**options, "params": group_params, "decay_group": kind,
             "weight_decay": overrides.get(kind, weight_decay)}
            for kind, group_params in groups.items() if group_params
        ]
    _validate_optimizer_parameter_coverage(model, param_groups)
    supports_fused = "fused" in inspect.signature(torch.optim.AdamW).parameters
    all_cuda = all(parameter.device.type == "cuda" for parameter in parameters)
    use_fused = fused == "on" or (fused == "auto" and supports_fused and all_cuda)
    if use_fused and not supports_fused:
        raise RuntimeError("this PyTorch build does not expose fused AdamW")
    if use_fused and not all_cuda:
        raise RuntimeError("fused AdamW requires all optimizer parameters on CUDA")
    adamw_options = {"fused": use_fused} if supports_fused else {}
    optimizer = torch.optim.AdamW(param_groups, **adamw_options)
    optimizer.nanochat_fused = use_fused
    return _mark_initial_lrs(optimizer)


def build_muon_optimizer(
    model,
    *,
    unembedding_lr=0.004,
    embedding_lr=0.2,
    matrix_lr=0.02,
    matrix_weight_decay=0.0,
    non_matrix_weight_decay=None,
    embedding_weight_decay=None,
    unembedding_weight_decay=None,
    scalar_weight_decay=None,
    extensions=(),
    compile_optimizer=True,
):
    """Build Muon plus its explicit AdamW non-matrix parameter groups."""
    if not isinstance(compile_optimizer, bool):
        raise TypeError("compile_optimizer must be a bool")
    if model.config.tie_embedding:
        raise ValueError(
            "tie_embedding=True is not supported with Muon: "
            "the shared input/output matrix has conflicting embedding and "
            "unembedding learning-rate semantics and was unstable in validation. "
            "Use standard AdamW or disable tie_embedding."
        )
    if getattr(model.config, "qkv_fusion", False):
        raise ValueError(
            "qkv_fusion requires standard AdamW: treating the fused "
            "Q/K/V projection as one Muon matrix changes the optimizer trajectory"
        )
    unembedding_lr = _finite_positive("unembedding_lr", unembedding_lr)
    embedding_lr = _finite_positive("embedding_lr", embedding_lr)
    matrix_lr = _finite_positive("matrix_lr", matrix_lr)
    matrix_weight_decay = _finite_nonnegative(
        "matrix_weight_decay",
        matrix_weight_decay,
    )
    if non_matrix_weight_decay is not None:
        non_matrix_weight_decay = _finite_nonnegative(
            "non_matrix_weight_decay",
            non_matrix_weight_decay,
        )
    extensions = normalize_muon_extensions(extensions)

    matrix_params, scalar_params, embedding_params, lm_head_params = _parameter_groups(model)
    param_groups = []

    def add_group(parameters, **options):
        if parameters:
            param_groups.append({"params": parameters, **options})

    def group_decay(name, override, default):
        if override is not None:
            return _finite_nonnegative(name, override)
        return default if non_matrix_weight_decay is None else non_matrix_weight_decay

    embedding_weight_decay = group_decay("embedding_weight_decay", embedding_weight_decay, 0.001)
    unembedding_weight_decay = group_decay("unembedding_weight_decay", unembedding_weight_decay, 0.01)
    scalar_weight_decay = group_decay("scalar_weight_decay", scalar_weight_decay, 0.0)
    lr_scale = (model.config.n_embd / 768) ** -0.5
    print0(
        "Scaling the LR for the AdamW parameters "
        f"proportional to 1/sqrt({model.config.n_embd}/768) = {lr_scale:.6f}"
    )
    add_group(
        lm_head_params,
        kind="adamw",
        lr=unembedding_lr * lr_scale,
        betas=(0.8, 0.96),
        eps=1e-10,
        weight_decay=unembedding_weight_decay,
    )
    add_group(
        embedding_params,
        kind="adamw",
        lr=embedding_lr * lr_scale,
        betas=(0.8, 0.995),
        eps=1e-10,
        weight_decay=embedding_weight_decay,
    )
    add_group(
        scalar_params,
        kind="adamw",
        lr=matrix_lr * lr_scale,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=scalar_weight_decay,
    )
    for shape in sorted({parameter.shape for parameter in matrix_params}):
        add_group(
            [parameter for parameter in matrix_params if parameter.shape == shape],
            kind="muon",
            lr=matrix_lr,
            momentum=0.95,
            ns_steps=5,
            beta2=0.9,
            weight_decay=matrix_weight_decay,
            use_polar_express="polar_express" in extensions,
            use_equilibration="equilibrate" in extensions,
            use_frobenius_norm="frobenius_norm" in extensions,
            use_variance_reduction="variance_reduction" in extensions,
            use_cautious_decay="cautious_decay" in extensions,
        )
    if not param_groups:
        raise ValueError("Muon requires at least one trainable parameter")
    _validate_optimizer_parameter_coverage(model, param_groups)
    return _mark_initial_lrs(MuonAdamW(param_groups, compile_step=compile_optimizer))


__all__ = ["build_adamw_optimizer", "build_muon_optimizer"]
