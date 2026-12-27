"""Keep Dynamo's frame cache scoped to a compiled GPT handle."""

from types import FunctionType, MethodType

import torch
from torch import nn


def _call_model(model, *args, **kwargs):
    return model(*args, **kwargs)


def compile_isolated(fn, **options):
    """Give a compiled function its own Dynamo frame cache."""
    function = fn.__func__ if isinstance(fn, MethodType) else fn
    entry = FunctionType(function.__code__.replace(), function.__globals__, function.__name__,
                         function.__defaults__, function.__closure__)
    entry.__kwdefaults__ = function.__kwdefaults__
    if isinstance(fn, MethodType):
        entry = MethodType(entry, fn.__self__)
    return torch.compile(entry, **options)


class _CompiledGPT(nn.Module):
    def __init__(self, model, **options):
        super().__init__()
        self._orig_mod = model
        self.training = model.training
        # Dynamo keys its cache by code object. Clone the outer call frame so
        # unrelated GPT instances do not consume each other's guard budget.
        # Keep the actual module call inside the graph, including its hooks.
        self._compiled_forward = compile_isolated(_call_model, **options)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("_orig_mod"), name)

    def forward(self, *args, **kwargs):
        return self._compiled_forward(self._orig_mod, *args, **kwargs)


def compile_gpt(model, **options):
    """Compile a GPT using the standard guard limit for each returned handle."""
    return _CompiledGPT(model, **options)
