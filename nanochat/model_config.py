"""Canonical dense GPT model configurations shared by checkpoint consumers."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal

from nanochat.attention import BUDGETED, VARIANTS
from nanochat.ffn import FFN_ACTIVATIONS as FFN_ACTIVATIONS, get_ffn_activation, resolve_ffn_width
from nanochat.training_config import DEFAULT_VOCAB_SIZE
from nanochat.training_routes.architecture import DEFAULTS, validate_extensions
from nanochat.training_routes.rotary import RoPEConfig, ROPE_BASE as ROPE_BASE


MODEL_CONFIG_SCHEMA_VERSION = 1
MODEL_ARCHITECTURE = "nanochat_dense_gpt"
MODEL_CONFIG_BINDING_FIELDS = frozenset(("model_config_schema_version", "architecture", "model_config_sha256"))
_DSA_VARIANTS = ("gated-dsa+indexcache", "kda+dsa", "gdp+sparse-mqa")


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = DEFAULT_VOCAB_SIZE
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "L"
    # "auto" is constructor-only. Historical null widths mean exactly 4d.
    ffn_hidden_dim: int | None | Literal["auto"] = "auto"
    ffn_activation: str = "relu2"
    long_window: int | None = None
    short_window: int | None = None
    embedding_precision: str = "A"
    compute_dtype: str | None = None
    backout_mode: str = "midpoint"
    first_dense_layers: int = 0
    expert_hidden_dim: int | None | Literal["auto"] = "auto"
    expert_latent_dim: int | None = None
    router_bias_rate: float = 0.
    residual_mode: str = "standard"
    residual_streams: int = 3
    qwen_gated_streams: bool = False
    experts: int = 0
    expert_top_k: int = 1
    mtp_attention: bool = False
    text_profile: str = "native"
    shared_expert: bool = False
    rope_mode: str = "native"
    rope_factor: float = 1.0
    use_mla: bool = False
    dsa_top_k: int | None = None
    dsa_mla: bool = False
    dsa_index_heads: int | None = None
    dsa_index_dim: int | None = None
    dsa_index_pattern: str | None = None
    qsa_index_dim: int | None = None
    qsa_rope_dim: int | None = None
    qsa_kv_heads: int | None = None
    dsa_score_gap: float | None = None
    qsa_tie_policy: str = "stable"
    qsa_reference_graph: bool = False
    qsa_budget: int | None = None
    attention_variant: str | None = None
    sparse_budget: int = 128
    index_refresh_threshold: float | None = None
    qsa_multiscale: bool = False
    qsa_adaptive: bool = False
    csa_learned_pool: bool = False
    residual_span: int = 0
    ngram_eos_id: int | None = None
    ngram_buckets: int = 0
    gated_residual: bool = False
    attention_dropout: float = 0.0
    mx_qat: bool = False
    vision_image_size: int = 0
    vision_patch_size: int = 16
    position: RoPEConfig | None = None
    depth_init: str = "legacy"
    attention_output_gate: bool = False
    qsa_rope_type: str = "rope"
    dsa_backward: Literal["visible", "legacy"] = "visible"

    def __post_init__(self):
        if self.ffn_hidden_dim == "auto":
            self.ffn_hidden_dim = (resolve_ffn_width(self.n_embd, "swiglu")
                                   if self.ffn_activation == "swiglu" else None)
        if self.expert_hidden_dim == "auto":
            self.expert_hidden_dim = (resolve_ffn_width(self.expert_latent_dim, "swiglu")
                                      if self.expert_latent_dim and self.ffn_activation == "swiglu" else None)
        if isinstance(self.position, dict):
            self.position = RoPEConfig.from_dict(self.position)

    @property
    def attention_head_dim(self):
        width = self.n_embd // self.n_head
        return 2 * width if self.text_profile == "qwen4" else width


_CONFIG_FIELDS = frozenset(field.name for field in fields(GPTConfig))
_REQUIRED_LEGACY_FIELDS = frozenset(("sequence_len", "vocab_size", "n_layer", "n_head", "n_embd"))
_LEGACY_DEFAULTS = {
    "window_pattern": "L",
    "ffn_hidden_dim": None,
    "ffn_activation": "relu2",
    "long_window": None,
    "short_window": None,
    "embedding_precision": "A",
    # Older checkpoints delegated execution dtype to the runtime policy.
    "compute_dtype": None,
    "backout_mode": "legacy",
}


def attention_window_lengths(config):
    long_window = config.sequence_len if config.long_window is None else config.long_window
    short_window = (min(long_window, -(-long_window // 4 // 128) * 128)
                    if config.short_window is None else config.short_window)
    return long_window, short_window


def ffn_width(config):
    return 4 * config.n_embd if config.ffn_hidden_dim is None else config.ffn_hidden_dim


def validate_model_config(config):
    """Validate dimensions and policies before allocating any model tensors."""
    for key in (*sorted(_REQUIRED_LEGACY_FIELDS), "n_kv_head"):
        value = getattr(config, key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("ffn_hidden_dim", "long_window", "short_window"):
        value = getattr(config, key)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{key} must be a positive integer or null")
    if config.n_embd < 24:
        raise ValueError("model width must be at least 24 for Smear")
    if config.n_embd % config.n_head or (config.n_embd // config.n_head) % 2:
        raise ValueError("model width must divide into query heads with an even rotary head dimension")
    if config.n_head % config.n_kv_head:
        raise ValueError("query heads must be divisible by KV heads")
    if type(config.use_mla) is not bool:
        raise ValueError("use_mla must be a boolean")
    variant = config.attention_variant
    if variant is not None:
        if variant not in VARIANTS or config.use_mla or config.qsa_budget is not None or config.dsa_top_k is not None:
            raise ValueError("Invalid or conflicting attention variant")
        minimum = {"gdn": 1, "gdp": 1, "gated-dsa+indexcache": 2, "csa2": 3}.get(variant, 4)
        if config.n_layer < minimum or config.window_pattern != "L" or config.n_head != config.n_kv_head:
            raise ValueError(f"{variant} needs >= {minimum} layers, full windows and equal configured head counts")
        if variant == "kda+gated-mla" and config.n_embd // config.n_head < 4:
            raise ValueError("Gated MLA needs head_dim >= 4")
    if type(config.sparse_budget) is not int or config.sparse_budget < 2:
        raise ValueError("sparse_budget must be an integer >= 2")
    if variant not in BUDGETED and config.sparse_budget != 128:
        raise ValueError("sparse_budget requires a sparse attention variant")
    if config.qsa_budget is not None:
        if config.use_mla or config.dsa_top_k is not None:
            raise ValueError("GDN+QSA excludes MLA and DSA")
        if type(config.qsa_budget) is not int or config.qsa_budget < 4 or config.qsa_budget % 4:
            raise ValueError("qsa_budget must be a positive multiple of four")
        if config.n_layer < 4 or config.window_pattern != "L":
            raise ValueError("GDN+QSA requires at least four layers and window_pattern='L'")
    if config.use_mla and config.dsa_top_k is not None:
        raise ValueError("MLA and DSA are mutually exclusive")
    if config.dsa_backward not in ("visible", "legacy"):
        raise ValueError("dsa_backward must be visible or legacy")
    if config.dsa_top_k is not None and (
            config.n_kv_head != config.n_head or type(config.dsa_top_k) is not int or config.dsa_top_k < 2):
        raise ValueError("DSA requires n_kv_head == n_head and an integer dsa_top_k >= 2")
    if config.use_mla and (config.n_head != config.n_kv_head or config.n_embd // config.n_head < 4):
        raise ValueError("MLA requires n_kv_head == n_head and head_dim >= 4")
    if (not isinstance(config.window_pattern, str) or not config.window_pattern
            or any(char not in "SL" for char in config.window_pattern.upper())):
        raise ValueError("Invalid window_pattern. Use a nonempty pattern of S and L.")
    long_window, short_window = attention_window_lengths(config)
    if long_window < config.sequence_len or not 1 <= short_window <= long_window:
        raise ValueError("window sizes must satisfy 1 <= short_window <= long_window and long_window >= sequence_len")
    get_ffn_activation(config.ffn_activation)
    if config.embedding_precision not in ("A", "C") and not (
            config.embedding_precision == "B" and getattr(config, "_legacy_embedding_b", False)):
        raise ValueError("embedding_precision must be A or C")
    if config.compute_dtype not in (None, "float32", "bfloat16", "float16"):
        raise ValueError(f"Unknown compute dtype {config.compute_dtype!r}")
    if config.backout_mode not in ("legacy", "midpoint"):
        raise ValueError("backout_mode must be 'legacy' or 'midpoint'")
    validate_extensions(config)


def model_config_document(config):
    validate_model_config(config)
    values = asdict(config)
    if config.attention_variant is None:
        del values["attention_variant"]
    if config.attention_variant not in BUDGETED:
        del values["sparse_budget"]
    if config.qsa_budget is None:
        del values["qsa_budget"]
    if config.dsa_top_k is None:
        del values["dsa_top_k"]
    # Preserve all historical digests. Only new DSA runs bind the row-wise rule.
    if config.dsa_backward == "legacy" or (config.dsa_top_k is None and config.attention_variant not in _DSA_VARIANTS):
        del values["dsa_backward"]
    if not config.use_mla:
        del values["use_mla"]
    for key, default in DEFAULTS.items():
        if values[key] == default:
            del values[key]
    if config.text_profile == "qwen4":
        # Existing Qwen4 bindings imply four streams when the field is absent.
        if config.qwen_gated_streams:
            del values["qwen_gated_streams"]
        else:
            values["qwen_gated_streams"] = False
    return {
        "model_config_schema_version": MODEL_CONFIG_SCHEMA_VERSION,
        "architecture": "nanochat_moe_gpt" if config.experts else MODEL_ARCHITECTURE,
        "model_config": values | {"window_pattern": config.window_pattern.upper()},
    }


def bind_model_config(config):
    """Return the canonical payload and its digest, excluding the digest itself."""
    document = model_config_document(config)
    content = json.dumps(document, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return document | {"model_config_sha256": hashlib.sha256(content).hexdigest()}


def parse_model_config(document, *, require_digest=False):
    """Normalize legacy or versioned model configuration without mutating input."""
    if not isinstance(document, dict) or not isinstance(document.get("model_config"), dict):
        raise ValueError("model_config must be a JSON object")
    values = dict(document["model_config"])
    # Older raw configurations can spell out disabled experiment defaults.
    for key, default in (("ffn_refine_dim", 0), ("ffn_refine_steps", 1), ("ffn_refine_activation", "silu")):
        value = values.pop(key, default)
        if type(value) is not type(default) or value != default:
            raise ValueError(f"{key} requires the isolated FFN experiment")
    unknown = values.keys() - _CONFIG_FIELDS
    if unknown:
        raise ValueError(f"unknown GPTConfig fields: {sorted(unknown)}")
    binding = MODEL_CONFIG_BINDING_FIELDS.intersection(document)
    if binding:
        required = MODEL_CONFIG_BINDING_FIELDS if require_digest else MODEL_CONFIG_BINDING_FIELDS - {"model_config_sha256"}
        if not required <= binding:
            raise ValueError("incomplete model config binding")
        version = document["model_config_schema_version"]
        if type(version) is not int or version != MODEL_CONFIG_SCHEMA_VERSION:
            raise ValueError(f"unsupported model config schema version {version!r}")
        if document["architecture"] != ("nanochat_moe_gpt" if values.get("experts") else MODEL_ARCHITECTURE):
            raise ValueError(f"unsupported model architecture {document['architecture']!r}")
        missing = _CONFIG_FIELDS - values.keys() - DEFAULTS.keys() - {
            "use_mla", "dsa_top_k", "dsa_backward", "qsa_budget", "attention_variant", "sparse_budget"}
    else:
        missing = _REQUIRED_LEGACY_FIELDS - values.keys()
        if not missing:
            values = _LEGACY_DEFAULTS | {"n_kv_head": values["n_head"]} | values
    if missing:
        raise ValueError(f"missing GPTConfig fields: {sorted(missing)}")
    if (binding or require_digest) and values.get("text_profile") == "qwen4":
        values.setdefault("qwen_gated_streams", True)
    # A missing latent expert width used the historical 4 * latent_dim.
    values.setdefault("expert_hidden_dim", None)
    if any(values.get(k) == "auto" for k in ("ffn_hidden_dim", "expert_hidden_dim")):
        raise ValueError("Stored FFN widths must be concrete or legacy null")
    if values.get("dsa_top_k") is not None or values.get("attention_variant") in _DSA_VARIANTS:
        values.setdefault("dsa_backward", "legacy")
    config = GPTConfig(**values)
    # Keep the on-disk identity unchanged. Only restored configurations may
    # request BF16 embeddings with FP32 AdamW moments (historical policy B).
    if config.embedding_precision == "B":
        config._legacy_embedding_b = True
    validate_model_config(config)
    config.window_pattern = config.window_pattern.upper()
    if "model_config_sha256" in document:
        expected = document["model_config_sha256"]
        if (not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)
                or expected != bind_model_config(config)["model_config_sha256"]):
            raise ValueError("model config SHA-256 mismatch")
    return config


def load_model_config_json(path):
    """Read a standalone/exported JSON config or checkpoint metadata JSON."""
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate model config key: {key}")
            result[key] = value
        return result

    document = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if isinstance(document, dict) and not ({"model_config"} | MODEL_CONFIG_BINDING_FIELDS).intersection(document):
        document = {"model_config": document}
    return parse_model_config(document)
