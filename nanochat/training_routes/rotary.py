"""Shared position geometry, cache bounds and frequency scaling for train and decode."""
from dataclasses import asdict, dataclass
import math


ROPE_BASE = 100_000


@dataclass(frozen=True)
class RoPEConfig:
    """Optional geometry. Scaling is separately selected by rope_mode and rope_factor."""
    mode: str = "native"
    base: int | None = None
    partial_rotary_factor: float | None = None
    initial_max_position: int | None = None
    max_position_embeddings: int | None = None
    dynamic_cache: bool = True

    def __post_init__(self):
        if self.base is None:
            object.__setattr__(self, "base", 1_000_000 if self.mode == "hprope" else ROPE_BASE)
        if self.partial_rotary_factor is None:
            object.__setattr__(self, "partial_rotary_factor", 0.5 if self.mode == "hprope" else 1.0)

    @classmethod
    def from_dict(cls, settings):
        try:
            return cls(**settings)
        except TypeError as error:
            raise ValueError(f"Invalid position settings: {error}") from error

    def limits(self, sequence_len):
        limit = sequence_len if self.max_position_embeddings is None else self.max_position_embeddings
        initial = self.initial_max_position
        if initial is None:
            initial = sequence_len if self.dynamic_cache else limit
        return initial, limit


def parse_position(text):
    from .admission import parse_training_row
    return asdict(RoPEConfig.from_dict(parse_training_row(text)))


def rotary_limits(config):
    if config.position is None:
        # Preserve the physical limit of legacy checkpoints and validation records.
        if config.qsa_dynamic_rope:
            return min(128, config.sequence_len), config.sequence_len * 10
        return (config.sequence_len * 10,) * 2
    return config.position.limits(config.sequence_len)


def validate_rotary(c):
    width = c.n_embd // c.n_head
    p = c.position
    multi_axis = c.qsa_rope_type == "mrope"
    if c.qsa_rope_type not in ("rope", "mrope"):
        raise ValueError("Unknown qsa_rope_type")
    if multi_axis and (c.qsa_budget is None or c.text_profile != "native"
                       or c.rope_mode != "native" or c.mtp_attention
                       or min(width, c.qsa_rope_dim or width, c.qsa_index_dim or width) < 6):
        raise ValueError("mrope requires native QSA and at least three rotary pairs per head and index")
    if p is not None or c.rope_mode == "yarn":
        if (c.text_profile not in ("native", "plain") or c.use_mla or c.attention_variant is not None
                or c.dsa_top_k is not None or (c.qsa_budget is not None and not multi_axis) or c.mtp_attention):
            raise ValueError("Custom RoPE geometry and YaRN work only with existing MHA/GQA attention")
    if p is not None:
        if not isinstance(p, RoPEConfig) or p.mode not in ("native", "hprope"):
            raise ValueError("Invalid position configuration")
        if type(p.base) is not int or not 1 < p.base <= 2**53:
            raise ValueError("Expected a positive integer RoPE base greater than one")
        if p.mode == "hprope" and p.base <= ROPE_BASE:
            raise ValueError("High-base partial RoPE requires base > 100000")
        fraction = p.partial_rotary_factor
        if multi_axis and fraction != 1:
            raise ValueError("mrope requires full-width native QSA rotation")
        if (type(fraction) not in (float, int) or not 0 < fraction <= 1
                or width * fraction % 2 or (p.mode == "hprope" and fraction == 1)):
            raise ValueError("Partial rotary width must be positive and even and fit the head")
        width = int(width * fraction)
        initial, limit = p.limits(c.sequence_len)
        if (type(p.dynamic_cache) is not bool or type(initial) is not int or type(limit) is not int
                or not 1 <= initial <= limit or limit < c.sequence_len):
            raise ValueError("Invalid initial or maximum rotary cache capacity")
        if not p.dynamic_cache and initial != limit:
            raise ValueError("RoPE static caches require all configured positions at initialization")
    if (type(c.rope_factor) not in (int, float) or not math.isfinite(c.rope_factor)
            or c.rope_factor < 1 or c.rope_mode not in ("native", "linear", "ntk", "yarn")
            or (c.rope_mode == "native" and c.rope_factor != 1)
            or (c.rope_mode in ("ntk", "yarn") and width <= 2)
            or (c.rope_mode == "yarn" and not 1 < c.rope_factor <= c.sequence_len)
            or (c.attention_variant == "gdn" and c.rope_mode != "native")):
        raise ValueError("Invalid rotary scaling parameters")


def yarn_gain(config):
    # Apply after QK normalization, which would cancel a scale on the tables.
    return 1 + 0.1 * math.log(config.rope_factor) if config.rope_mode == "yarn" else 1.0


def scale_frequencies(freq, channels, dim, config):
    if config.rope_mode == "linear":
        return freq / config.rope_factor
    if config.rope_mode == "ntk":
        return freq * config.rope_factor ** (-channels / (dim - 2))
    if config.rope_mode == "yarn":
        import torch
        base = config.position.base if config.position else ROPE_BASE
        reference = config.sequence_len / config.rope_factor
        def boundary(rotations):
            return dim * math.log(reference / (2 * math.pi * rotations)) / (2 * math.log(base))
        low = max(0, math.floor(boundary(32)))
        high = min(dim // 2 - 1, math.ceil(boundary(1)))
        ramp = ((channels / 2 - low) / max(high - low, 1e-3)).clamp(0, 1)
        return torch.lerp(freq, freq / config.rope_factor, ramp)
    return freq
