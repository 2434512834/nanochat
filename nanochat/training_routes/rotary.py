"""Shared position geometry, cache bounds for train and decode."""
from dataclasses import asdict, dataclass


ROPE_BASE = 100_000


@dataclass(frozen=True)
class RoPEConfig:
    """Optional rotary geometry and cache capacity."""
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
    if p is not None:
        if (c.text_profile not in ("native", "plain", "minimind3") or c.use_mla or c.attention_variant is not None
                or c.dsa_top_k is not None or c.qsa_budget is not None or c.mtp_attention):
            raise ValueError("Custom RoPE geometry works only with existing MHA/GQA attention")
        if not isinstance(p, RoPEConfig) or p.mode not in ("native", "hprope"):
            raise ValueError("Invalid position configuration")
        if c.text_profile == "minimind3" and (p.mode != "native" or p.base != 1_000_000
                or p.partial_rotary_factor != 1.0 or p.max_position_embeddings != 32768):
            raise ValueError("minimind3 uses full native RoPE with base 1000000 and capacity 32768")
        if type(p.base) is not int or not 1 < p.base <= 2**53:
            raise ValueError("Expected a positive integer RoPE base greater than one")
        if p.mode == "hprope" and p.base <= ROPE_BASE:
            raise ValueError("High-base partial RoPE requires base > 100000")
        fraction = p.partial_rotary_factor
        if (type(fraction) not in (float, int) or not 0 < fraction <= 1
                or width * fraction % 2 or (p.mode == "hprope" and fraction == 1)):
            raise ValueError("Partial rotary width must be positive and even and fit the head")
        initial, limit = p.limits(c.sequence_len)
        if (type(p.dynamic_cache) is not bool or type(initial) is not int or type(limit) is not int
                or not 1 <= initial <= limit or limit < c.sequence_len):
            raise ValueError("Invalid initial or maximum rotary cache capacity")
        if not p.dynamic_cache and initial != limit:
            raise ValueError("RoPE static caches require all configured positions at initialization")
    if c.rope_mode != "native" or type(c.rope_factor) not in (int, float) or c.rope_factor != 1:
        raise ValueError("Only native RoPE with a factor of 1 is supported")
