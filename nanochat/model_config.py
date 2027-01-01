"""定义 GPT 模型配置并校验架构参数。

这些字段也写入 checkpoint，读取旧模型时需要保持名称和含义兼容。
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal

from nanochat.attention.config import (
    BLOCKS, BUDGETED, LATENT, MIN_LAYERS, PATTERNS, VARIANTS, attention_window_lengths as attention_window_lengths,
)
from nanochat.ffn import (
    DEFAULT_FFN_ACTIVATION, FFN_ACTIVATIONS as FFN_ACTIVATIONS, get_ffn_activation, resolve_ffn_width,
)
from nanochat.training_config import DEFAULT_VOCAB_SIZE
from nanochat.training_routes.architecture import DEFAULTS, validate_extensions
from nanochat.training_routes.rotary import RoPEConfig, ROPE_BASE as ROPE_BASE


MODEL_CONFIG_SCHEMA_VERSION = 3
_LEGACY_CONFIG_VERSIONS = (1, 2)
MODEL_ARCHITECTURE = "nanochat_dense_gpt"
MODEL_CONFIG_BINDING_FIELDS = frozenset(("model_config_schema_version", "architecture", "model_config_sha256"))
_DSA_VARIANTS = ("gated-dsa+indexcache", "kda+dsa", "gdp+sparse-mqa", "kda+mla+dsa")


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
    ffn_activation: str = DEFAULT_FFN_ACTIVATION
    long_window: int | None = None
    short_window: int | None = None
    embedding_precision: str = "A"
    tie_word_embeddings: bool = False
    learned_rms_norm: bool = DEFAULTS["learned_rms_norm"]
    rms_norm_eps: float = DEFAULTS["rms_norm_eps"]
    compute_dtype: str | None = None
    backout_mode: str = "midpoint"
    first_dense_layers: int = 0
    expert_hidden_dim: int | None | Literal["auto"] = "auto"
    expert_latent_dim: int | None = None
    router_bias_rate: float = 0.
    residual_mode: str = "standard"
    residual_streams: int = 3
    # Saved native GPT checkpoints use this field for the four-stream ablation.
    qwen_gated_streams: bool = False
    experts: int = 0
    expert_top_k: int = 1
    mtp_attention: bool = False
    text_profile: str = "native"
    attention_layout: str = "standard"
    attention_last_readout: str = "periodic"
    attention_readout_stride: int = 4
    shared_expert: bool = False
    shared_expert_hidden_dim: int | None = None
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
    position: RoPEConfig | None = None
    depth_init: str = "legacy"
    attention_output_gate: bool = False
    dsa_backward: Literal["visible", "legacy"] = "visible"
    conditional_embedding: bool = False
    attention_block_size: int = 16
    tpa_rank: int = 2
    qsa_attention_backend: str = "compact"
    qsa_index_backend: str = "legacy"
    qsa_index_tile: int = 512
    qsa_streaming_topk: bool = False
    qsa_selected_backward: bool = False
    qsa_compact_indices: bool = False
    qsa_index_reuse: bool = False
    qsa_dynamic_rope: bool = False

    @property
    def latent_dsa(self):
        return self.dsa_mla or self.attention_variant == "kda+mla+dsa"

    def __post_init__(self):
        if self.ffn_hidden_dim == "auto":
            self.ffn_hidden_dim = resolve_ffn_width(self.n_embd, self.ffn_activation)
        if self.expert_hidden_dim == "auto":
            self.expert_hidden_dim = (resolve_ffn_width(self.expert_latent_dim, self.ffn_activation)
                                      if self.expert_latent_dim else None)
        if isinstance(self.position, dict):
            self.position = RoPEConfig.from_dict(self.position)
        if self.text_profile == "minimind3" and self.position is None:
            self.position = RoPEConfig(base=1_000_000, max_position_embeddings=32768)

    @property
    def attention_head_dim(self):
        width = self.n_embd // self.n_head
        return 2 * width if self.resolved_attention_layout == "grouped-qsa" else width

    @property
    def uses_learned_rms_norm(self):
        return self.learned_rms_norm or self.text_profile == "minimind3"

    @property
    def resolved_attention_layout(self):
        return ("grouped-qsa" if self.text_profile == "qwen4" else "standard") if self.attention_layout == "auto" else self.attention_layout

    @property
    def resolved_attention_last_readout(self):
        return self.text_profile == "kimi-pro" if self.attention_last_readout == "auto" else self.attention_last_readout == "readout"


_CONFIG_FIELDS = frozenset(field.name for field in fields(GPTConfig))
_DIMENSIONS = ("sequence_len", "vocab_size", "n_layer", "n_head", "n_kv_head", "n_embd")


def ffn_width(config):
    return 4 * config.n_embd if config.ffn_hidden_dim is None else config.ffn_hidden_dim


def validate_model_config(config, *, allow_legacy_float16=False):
    """Validate dimensions and policies before allocating any model tensors."""
    for key in _DIMENSIONS:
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
    if type(config.conditional_embedding) is not bool:
        raise ValueError("conditional_embedding must be a boolean")
    if type(config.tie_word_embeddings) is not bool:
        raise ValueError("tie_word_embeddings must be a boolean")
    variant = config.attention_variant
    if variant is not None:
        if variant not in VARIANTS or config.use_mla or config.qsa_budget is not None or config.dsa_top_k is not None:
            raise ValueError("Invalid or conflicting attention variant")
        minimum = MIN_LAYERS.get(variant, 4)
        if config.n_layer < minimum or config.window_pattern != "L":
            raise ValueError(f"{variant} needs >= {minimum} layers and window_pattern='L'; it sets its own windows")
        if variant not in ("swa-gqa", *BLOCKS) and config.n_head != config.n_kv_head:
            raise ValueError(f"{variant} needs equal configured query and KV head counts")
        if variant in (*LATENT, "kda+gated-mla", "kda+mla+dsa") and config.n_embd // config.n_head < 4:
            raise ValueError("MLA needs head_dim >= 4")
    if type(config.attention_block_size) is not int or not 1 <= config.attention_block_size <= max(16, config.sequence_len):
        raise ValueError("attention_block_size must be positive and fit the context or the default block size")
    if config.attention_block_size != 16 and variant not in (*BLOCKS, *PATTERNS):
        raise ValueError("attention_block_size requires a block or pattern attention variant")
    if type(config.tpa_rank) is not int or config.tpa_rank < 1 or (variant != "tpa" and config.tpa_rank != 2):
        raise ValueError("tpa_rank must be positive and requires TPA")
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
    if config.embedding_precision not in ("A", "C"):
        raise ValueError("embedding_precision must be A or C")
    if config.compute_dtype not in (None, "float32", "bfloat16") and not (
            allow_legacy_float16 and config.compute_dtype == "float16"):
        raise ValueError(f"Unknown compute dtype {config.compute_dtype!r}")
    if config.backout_mode not in ("legacy", "midpoint"):
        raise ValueError("backout_mode must be 'legacy' or 'midpoint'")
    validate_extensions(config)


def model_config_document(config, *, allow_legacy_float16=False, schema_version=MODEL_CONFIG_SCHEMA_VERSION):
    validate_model_config(config, allow_legacy_float16=allow_legacy_float16)
    values = asdict(config)
    if config.attention_variant is None:
        del values["attention_variant"]
    if config.attention_variant not in BUDGETED:
        del values["sparse_budget"]
    if config.qsa_budget is None:
        del values["qsa_budget"]
    if config.dsa_top_k is None:
        del values["dsa_top_k"]
    if config.dsa_top_k is None and config.attention_variant not in _DSA_VARIANTS:
        del values["dsa_backward"]
    if not config.use_mla:
        del values["use_mla"]
    if not config.conditional_embedding:
        del values["conditional_embedding"]
    for key, default in DEFAULTS.items():
        if (values[key] == default and key not in
                ("attention_layout", "attention_last_readout", "attention_readout_stride")
                and not (key == "qsa_attention_backend" and config.qsa_budget is not None)
                and not (key == "shared_expert" and schema_version >= 2)):
            del values[key]
    if (schema_version == 1 and config.attention_layout == config.attention_last_readout == "auto"
            and config.attention_readout_stride == 4):
        for key in ("attention_layout", "attention_last_readout", "attention_readout_stride"):
            del values[key]
    if config.text_profile == "qwen4":
        values["qwen_gated_streams"] = config.qwen_gated_streams
    return {
        "model_config_schema_version": schema_version,
        "architecture": "nanochat_moe_gpt" if config.experts else MODEL_ARCHITECTURE,
        "model_config": values | {"window_pattern": config.window_pattern.upper()},
    }


def bind_model_config(config, *, allow_legacy_float16=False, schema_version=MODEL_CONFIG_SCHEMA_VERSION):
    """Return the canonical payload and its digest, excluding the digest itself."""
    document = model_config_document(config, allow_legacy_float16=allow_legacy_float16, schema_version=schema_version)
    return document | {"model_config_sha256": _model_config_digest(document)}


def _model_config_digest(document):
    content = json.dumps(document, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def legacy_qsa_runtime(document):
    """Read runtime options from an already validated v1/v2 model binding."""
    if document.get("model_config_schema_version") not in _LEGACY_CONFIG_VERSIONS:
        return False, False
    values = document["model_config"]
    return values.get("qsa_paged_cache", False), values.get("qsa_attention_backend") == "flashinfer"


def parse_model_config(document, *, require_digest=False, allow_legacy_float16=False):
    """Read a current model configuration. Checkpoint readers always require its digest."""
    if not isinstance(document, dict) or not isinstance(document.get("model_config"), dict):
        raise ValueError("model_config must be a JSON object")
    values = dict(document["model_config"])
    schema_version = document.get("model_config_schema_version", MODEL_CONFIG_SCHEMA_VERSION)
    legacy_paged, legacy_flashinfer = legacy_qsa_runtime(document)
    if schema_version in _LEGACY_CONFIG_VERSIONS:
        values.pop("qsa_paged_cache", None)
        if type(legacy_paged) is not bool or ((legacy_paged or legacy_flashinfer) and values.get("qsa_budget") is None):
            raise ValueError("Invalid legacy QSA runtime options")
        if legacy_flashinfer:
            values["qsa_attention_backend"] = "compact"
    legacy_mx_disabled = values.get("mx_qat") is False
    # Old ordinary checkpoints may have serialized this disabled default.
    # The former training mode is removed; never reinterpret an active QAT model.
    if values.pop("mx_qat", False) is not False:
        raise ValueError("MX-QAT checkpoints are no longer supported")
    # Historical text metadata sometimes serialized every dataclass default.
    for field, default in (("vision_image_size", 0), ("vision_patch_size", 16)):
        value = values.pop(field, default)
        if type(value) is not int or value != default:
            raise ValueError("This checkpoint requires the removed visual model")
    if not {"attention_layout", "attention_last_readout", "attention_readout_stride"} <= values.keys():
        if document.get("model_config_schema_version") == 1:
            values.setdefault("attention_layout", "auto")
            values.setdefault("attention_last_readout", "auto")
            values.setdefault("attention_readout_stride", 4)
        else:
            raise ValueError("model_config requires explicit attention layout and schedule")
    unknown = values.keys() - _CONFIG_FIELDS
    if unknown:
        raise ValueError(f"unknown GPTConfig fields: {sorted(unknown)}")
    binding = MODEL_CONFIG_BINDING_FIELDS.intersection(document)
    if binding or require_digest:
        required = MODEL_CONFIG_BINDING_FIELDS if require_digest else MODEL_CONFIG_BINDING_FIELDS - {"model_config_sha256"}
        if not required <= binding:
            raise ValueError("incomplete model config binding")
        version = document["model_config_schema_version"]
        if type(version) is not int or version not in (*_LEGACY_CONFIG_VERSIONS, MODEL_CONFIG_SCHEMA_VERSION):
            raise ValueError(f"unsupported model config schema version {version!r}")
        if version >= 2 and type(values.get("shared_expert")) is not bool:
            raise ValueError(f"schema {version} requires explicit shared_expert")
        if document["architecture"] != ("nanochat_moe_gpt" if values.get("experts") else MODEL_ARCHITECTURE):
            raise ValueError(f"unsupported model architecture {document['architecture']!r}")
    missing = _CONFIG_FIELDS - values.keys() - DEFAULTS.keys() - {
        "use_mla", "dsa_top_k", "dsa_backward", "qsa_budget", "attention_variant", "sparse_budget",
        "conditional_embedding"}
    if values.get("qsa_budget") is not None and "qsa_attention_backend" not in values:
        missing.add("qsa_attention_backend")
    if values.get("dsa_top_k") is not None or values.get("attention_variant") in _DSA_VARIANTS:
        if "dsa_backward" not in values:
            missing.add("dsa_backward")
    if missing:
        raise ValueError(f"missing GPTConfig fields: {sorted(missing)}")
    if values.get("text_profile") == "qwen4" and "qwen_gated_streams" not in values:
        raise ValueError("Qwen4 requires explicit qwen_gated_streams")
    values.setdefault("expert_hidden_dim", DEFAULTS["expert_hidden_dim"])
    if any(values.get(k) == "auto" for k in ("ffn_hidden_dim", "expert_hidden_dim")):
        raise ValueError("Stored FFN widths must be concrete or null")
    config = GPTConfig(**values)
    validate_model_config(config, allow_legacy_float16=allow_legacy_float16)
    config.window_pattern = config.window_pattern.upper()
    if "model_config_sha256" in document:
        expected = document["model_config_sha256"]
        canonical_document = model_config_document(config, allow_legacy_float16=allow_legacy_float16,
                                                   schema_version=schema_version)
        # Reproduce the original wire format before exposing migrated settings.
        if legacy_paged:
            canonical_document["model_config"]["qsa_paged_cache"] = True
        if legacy_flashinfer:
            canonical_document["model_config"]["qsa_attention_backend"] = "flashinfer"
        canonical = _model_config_digest(canonical_document)
        legacy = None
        if legacy_mx_disabled:
            original = {key: value for key, value in document.items() if key != "model_config_sha256"}
            legacy = _model_config_digest(original)
        if (not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)
            or expected not in (canonical, legacy)):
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
