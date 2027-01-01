from contextlib import contextmanager

from torch import nn
from torch.nn import functional as F


class EvaluationLinear(nn.Linear):
    def forward(self, inputs):
        bias = None if self.bias is None else self.bias.to(inputs.dtype)
        return F.linear(inputs, self.weight.to(inputs.dtype), bias)


def eligible_linear(module, fqn):
    """Base FP8 conversion policy shared by training, probes and evaluation."""
    from nanochat.fp8 import owns_linear_weight

    return (owns_linear_weight(module) and min(module.in_features, module.out_features) >= 128
            and module.in_features % 16 == 0 and module.out_features % 16 == 0)


def enable(model, device, recipe, log):
    from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training, preflight_float8_training

    config = Float8LinearConfig.from_recipe_name(recipe)
    total = sum(isinstance(m, nn.Linear) for m in model.modules())
    convert_to_float8_training(model, config=config, module_filter_fn=eligible_linear)
    converted = sum("Float8" in type(m).__name__ for m in model.modules())
    log(f"FP8 training enabled ({recipe} scaling), converted {converted}/{total} linear layers")
    report = preflight_float8_training(model, device, model.compute_dtype)
    log(f"FP8 preflight checked {len(report['checked_shapes'])} unique shapes")
    return report


@contextmanager
def disable_fp8(model):
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation.

    CastConfig is a frozen dataclass, so we can't mutate scaling_type. Instead,
    we swap out Float8Linear modules entirely and restore them after.
    """
    # Find all Float8Linear modules and their locations
    fp8_locations = []  # list of (parent_module, attr_name, fp8_module)
    for name, module in model.named_modules(remove_duplicate=False):
        if not name:
            continue
        if 'Float8' in type(module).__name__:
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield  # No FP8 modules, nothing to do
        return

    # Swap Float8Linear -> Linear (our custom class that casts weights to match input dtype)
    # Use device="meta" to avoid VRAM spike - the weight tensor will be swapped in afterwards
    replacements = {}
    for parent, attr_name, fp8_module in fp8_locations:
        if fp8_module in replacements:
            continue
        linear = EvaluationLinear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",  # Use meta device to avoid unnecessary VRAM allocation
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight  # share, don't copy
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        linear.train(fp8_module.training)
        replacements[fp8_module] = linear

    try:
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, replacements[fp8_module])
        yield
    finally:
        # Restore Float8Linear modules
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)
