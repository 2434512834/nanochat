"""Explicit generation settings shared by CLI and evaluation entry points."""

import json
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from pathlib import Path


_FP32_MIN_NORMAL = 2**-126
_FP32_MAX = (2 - 2**-23) * 2**127

GENERATION_CONFIG_VERSION = 1
_MAX_GENERATION_CONFIG_BYTES = 16 * 1024
_GENERATION_KEYS = frozenset(("temperature", "top_k", "max_new_tokens", "seed", "enable_tools", "num_samples", "pure_llm_mode"))


def validate_prompt_tokens(tokens, vocab_size):
    """Reject invalid input IDs, including the padding rows of the embedding."""
    if not tokens or any(type(t) is not int or t < 0 or
                         (vocab_size is not None and t >= vocab_size) for t in tokens):
        raise ValueError("Expected nonempty prompt tokens inside the vocabulary")


def validate_sampling_config(temperature, top_k):
    """Reject invalid sampling settings before a model forward or KV mutation."""
    if isinstance(temperature, bool) or not isinstance(temperature, Real):
        raise TypeError("temperature must be a finite non-negative number")
    try:
        temperature = float(temperature)
    except OverflowError as error:
        raise ValueError("temperature must be finite and non-negative") from error
    # Zero selects greedy decoding. Other values must survive FP32 division.
    if temperature != 0 and not _FP32_MIN_NORMAL <= temperature <= _FP32_MAX:
        raise ValueError("temperature must be zero or a positive normal FP32 value")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, Integral):
            raise TypeError("top_k must be a non-negative integer or None")
        top_k = int(top_k)
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
    return temperature, top_k


def validate_repetition_penalty(repetition_penalty):
    if (type(repetition_penalty) not in (float, int) or not 0 < repetition_penalty <= _FP32_MAX
            or repetition_penalty < _FP32_MIN_NORMAL):
        raise ValueError("repetition_penalty must be a positive, finite normal FP32 value")
    return float(repetition_penalty)


def validate_top_p(top_p):
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    return float(top_p)


@dataclass(frozen=True)
class GenerationConfig:
    temperature: float
    top_k: int | None
    max_new_tokens: int
    seed: int = 42
    enable_tools: bool = False
    num_samples: int = 1
    pure_llm_mode: bool = False

    def __post_init__(self):
        try:
            temperature, top_k = validate_sampling_config(self.temperature, self.top_k)
        except TypeError as error:
            raise ValueError(str(error)) from error
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "top_k", top_k)
        for name in ("max_new_tokens", "num_samples"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not -(2**63) <= self.seed < 2**64:
            raise ValueError("seed must be an integer in the Torch RNG seed range")
        if type(self.enable_tools) is not bool:
            raise ValueError("enable_tools must be a boolean")
        if type(self.pure_llm_mode) is not bool:
            raise ValueError("pure_llm_mode must be a boolean")
        if self.pure_llm_mode:
            object.__setattr__(self, "enable_tools", False)

    @property
    def tools(self):
        return "calculator" if self.enable_tools else "off"

    def as_dict(self):
        settings = asdict(self)
        if not self.pure_llm_mode:  # Preserve existing v1 fingerprints.
            settings.pop("pure_llm_mode")
        return {"generation_config_version": GENERATION_CONFIG_VERSION, **settings}

    def engine_kwargs(self):
        return {"num_samples": self.num_samples, "max_tokens": self.max_new_tokens,
                "temperature": self.temperature, "top_k": self.top_k,
                "seed": self.seed, "enable_tools": self.enable_tools,
                **({"pure_llm_mode": True} if self.pure_llm_mode else {})}


CLI_GENERATION_DEFAULTS = GenerationConfig(0.6, 50, 256, enable_tools=True)
CHAT_EVAL_GENERATION_DEFAULTS = GenerationConfig(0.0, 50, 512)
FIXED_EVAL_GENERATION_DEFAULTS = GenerationConfig(0.0, None, 128)


def unique_generation_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate generation config field: {key}")
        obj[key] = value
    return obj


def _read_generation_config(path):
    with path.open("rb") as stream:
        data = stream.read(_MAX_GENERATION_CONFIG_BYTES + 1)
    if len(data) > _MAX_GENERATION_CONFIG_BYTES:
        raise ValueError(f"Generation config exceeds {_MAX_GENERATION_CONFIG_BYTES} bytes")
    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique_generation_fields)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError(f"Invalid generation config JSON: {path}") from error
    if not isinstance(obj, dict):
        raise ValueError("Generation config must be a JSON object")
    version = obj.pop("generation_config_version", None)
    if type(version) is not int or version != GENERATION_CONFIG_VERSION:
        raise ValueError(f"Unsupported generation_config_version: {version!r}")
    unknown = obj.keys() - _GENERATION_KEYS
    if unknown:
        raise ValueError(f"Unknown generation config field(s): {', '.join(sorted(unknown))}")
    return obj


def add_generation_arguments(parser, *, short_flags=False, multiple_samples=False):
    """Register nullable CLI overrides so file values survive unspecified flags."""
    def add(short, long, **options):
        parser.add_argument(*((short, long) if short_flags else (long,)), **options)

    parser.add_argument("--generation-config", type=Path, help="Explicit JSON generation settings file")
    add("-t", "--temperature", type=float, help="Sampling temperature (0 for greedy decoding)")
    add("-k", "--top-k", type=int, help="Top-k sampling (0 for full vocabulary)")
    add("-m", "--max-new-tokens", type=int, help="Maximum assistant tokens per response")
    if multiple_samples:
        add("-n", "--num-samples", type=int, help="Number of candidates per request")
    parser.add_argument("--seed", type=int, help="Seed used by the generation RNG for each request")
    parser.add_argument("--tools", choices=("off", "calculator"), help="Tool mode for generation")
    parser.add_argument("--pure-llm-mode", action="store_true", default=None)


def resolve_generation_config(args, *, defaults, allow_multiple_samples=False):
    """Resolve built-in defaults, explicit file settings, then CLI overrides."""
    values = asdict(defaults)
    path = getattr(args, "generation_config", None)
    if path is not None:
        file_settings = {**values, **_read_generation_config(Path(path))}
        # Diagnose invalid files even when the caller supplies a CLI override.
        GenerationConfig(**file_settings)
        values = file_settings
    for name in ("temperature", "top_k", "max_new_tokens", "seed", "num_samples", "pure_llm_mode"):
        value = getattr(args, name, None)
        if value is not None:
            values[name] = value
    tools = getattr(args, "tools", None)
    if tools is not None:
        if tools not in ("off", "calculator"):
            raise ValueError("tools must be off or calculator")
        values["enable_tools"] = tools == "calculator"
    config = GenerationConfig(**values)
    if not allow_multiple_samples and config.num_samples != 1:
        raise ValueError("This entry point requires num_samples=1")
    return config
