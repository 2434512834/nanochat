"""Neutralize one native mixing term without changing the forward graph."""

import torch


@torch.no_grad()
def freeze_component(model, component, *, resuming):
    if model.config.text_profile != "native" or model.config.depth_init != "legacy":
        raise ValueError("Native ablation requires the native profile and legacy initialization")
    option = {"resid": "residual_lambda", "x0": "residual_lambda"}.get(component, component)
    if not getattr(model.config, option):
        raise ValueError(f"Native ablation requires --{option.replace('_', '-')}")
    if component == "backout" and model.backout_layer is None:
        raise ValueError("Cannot ablate Backout when the model has no Backout layer")
    name, value = {
        "smear": ("smear_lambda", 0.0),
        "backout": ("backout_lambda", 0.0),
        "resid": ("resid_lambdas", 1.0),
        "x0": ("x0_lambdas", 0.0),
    }[component]
    coefficient = getattr(model, name)
    if resuming:
        if not torch.equal(coefficient, torch.full_like(coefficient, value)):
            raise ValueError(f"Checkpoint has a non-neutral {name}")
    else:
        coefficient.fill_(value)
    coefficient.requires_grad_(False)
    if component == "smear":
        model.smear_gate.requires_grad_(False)
