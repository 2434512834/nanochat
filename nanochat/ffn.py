"""Static FFN activations shared by model configuration, dense MLPs and experts.

Register a pure function taking (value) or (gate, value) and its projection
layout here. Names are checkpoint identifiers. Keep existing names bound to
their original math. Local torch imports keep config readers lightweight.
"""
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class FFNActivation:
    gated: bool
    apply: Callable


def relu2(value):
    return value.relu().square()


def swiglu(gate, value):
    from torch.nn.functional import silu
    return silu(gate) * value


def situ(gate, value):
    return (4 * (gate / 4).tanh() * gate.sigmoid()) * (25 * (value / 25).tanh())


def geglu(gate, value):
    from torch.nn.functional import gelu
    return gelu(gate) * value


FFN_REGISTRY = MappingProxyType({
    "relu2": FFNActivation(gated=False, apply=relu2),
    "swiglu": FFNActivation(gated=True, apply=swiglu),
    "situ": FFNActivation(gated=True, apply=situ),
    "geglu": FFNActivation(gated=True, apply=geglu),
})
FFN_ACTIVATIONS = tuple(FFN_REGISTRY)


def get_ffn_activation(name: str) -> FFNActivation:
    if not isinstance(name, str) or name not in FFN_REGISTRY:
        raise ValueError(f"Unsupported FFN activation: {name!r}")
    return FFN_REGISTRY[name]
