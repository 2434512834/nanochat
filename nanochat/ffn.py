"""Static FFN activations shared by model configuration, dense MLPs and experts.

Register a pure function taking (value) or (gate, value) and its projection
layout here. Names are checkpoint identifiers. Keep existing names bound to
their original math. Local torch imports keep config readers lightweight.
"""
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
import math
from types import MappingProxyType


DEFAULT_FFN_ACTIVATION = "swiglu"
DEFAULT_FFN_EXPANSION = 2.76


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


def gelu(value):
    from torch.nn.functional import gelu as functional_gelu
    return functional_gelu(value)


def geglu(gate, value):
    from torch.nn.functional import gelu
    return gelu(gate) * value


FFN_REGISTRY = MappingProxyType({
    "relu2": FFNActivation(gated=False, apply=relu2),
    "swiglu": FFNActivation(gated=True, apply=swiglu),
    "situ": FFNActivation(gated=True, apply=situ),
    "gelu": FFNActivation(gated=False, apply=gelu),
    "geglu": FFNActivation(gated=True, apply=geglu),
})
FFN_ACTIVATIONS = tuple(FFN_REGISTRY)


def get_ffn_activation(name: str) -> FFNActivation:
    if not isinstance(name, str) or name not in FFN_REGISTRY:
        raise ValueError(f"Unsupported FFN activation: {name!r}")
    return FFN_REGISTRY[name]


def parse_expansion(value):
    """JSON-safe CLI value. Preserve old numeric options and exact rational inputs."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Fraction)):
        raise ValueError("FFN expansion must be a positive number or fraction")
    try:
        raw = str(value).strip()
        # Check scientific notation before Fraction allocates 10**exponent.
        if "e" in raw.lower() and not (0 < float(raw) < math.inf):
            raise ValueError("FFN expansion out of range")
        ratio = Fraction(raw)
        number = float(ratio)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Invalid FFN expansion") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError("FFN expansion must be finite and positive")
    return number if Fraction(str(number)) == ratio else str(ratio)


def resolve_ffn_width(width, activation, *, expansion=None, hidden=None, align=128):
    """Apply the configured expansion and round up to the alignment once."""
    get_ffn_activation(activation)
    if type(width) is not int or width < 1 or type(align) is not int or align < 1:
        raise ValueError("Model width and FFN alignment must be positive integers")
    if hidden is not None:
        if expansion is not None:
            raise ValueError("--ffn-hidden-dim and --ffn-expansion are mutually exclusive")
        if type(hidden) is not int or hidden < 1 or hidden % align:
            raise ValueError("--ffn-hidden-dim must be a positive multiple of --ffn-align")
        return hidden
    if expansion is None:
        expansion = DEFAULT_FFN_EXPANSION
    ratio = Fraction(str(parse_expansion(expansion)))
    return math.ceil(width * ratio / align) * align
