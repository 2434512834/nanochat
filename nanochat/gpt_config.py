"""Architecture configuration and validation for the dense GPT model."""

import math
from dataclasses import dataclass
from typing import ClassVar


@dataclass
class GPTConfig:
    MODEL_TYPE: ClassVar[str] = "gpt_dense"
    ARCH_VERSION: ClassVar[str] = "affine_rmsnorm_v2"

    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    qk_norm: bool = True
    mlp_activation: str = "swiglu"
    mlp_hidden_mult: float | None = None
    tie_embedding: bool = False
    lm_head_bias: bool = False
    norm_eps: float | None = 1e-6
    rope_theta: float = 100000.0
    rope_scaling: str = "none"
    rope_scale: float = 1.0
    attention_pattern: str = "full"
    local_attention_window: int = 0
    global_attention_tokens: int = 0
    pad_vocab_size_to: int = 64
    qkv_fusion: bool = False
    residual_init: str = "standard"
    activation_checkpointing_mode: str = "none"
    activation_checkpointing_interval: int = 1
    activation_checkpointing_layers: tuple[int, ...] = ()

    @classmethod
    def from_cli(cls, values, **resolved):
        fields = {
            "sequence_len": values["max_seq_len"],
            "norm_eps": values["norm_eps"],
            "rope_theta": values["rope_theta"],
            "rope_scaling": values["rope_scaling"],
            "rope_scale": values["rope_scale"],
            "attention_pattern": values["attention_pattern"],
            "local_attention_window": values["local_attention_window"],
            "global_attention_tokens": values["global_attention_tokens"],
            "qk_norm": values["qk_norm"],
            "mlp_activation": values["mlp_activation"],
            "mlp_hidden_mult": values["mlp_hidden_mult"],
            "tie_embedding": values["tie_embedding"],
            "lm_head_bias": values["lm_head_bias"],
            "qkv_fusion": values["qkv_fusion"],
            "residual_init": values["residual_init"],
            "activation_checkpointing_mode": values["activation_checkpointing_mode"],
            "activation_checkpointing_interval": values["activation_checkpointing_interval"],
            "activation_checkpointing_layers": values["activation_checkpointing_layers"],
        }
        fields.update(resolved)
        return cls(**fields)

    def validate(self):
        for name in (
            "sequence_len",
            "vocab_size",
            "n_layer",
            "n_head",
            "n_kv_head",
            "n_embd",
            "pad_vocab_size_to",
        ):
            _positive_integer(name, getattr(self, name))
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_kv_head > self.n_head or self.n_head % self.n_kv_head:
            raise ValueError("n_kv_head must divide n_head and cannot exceed it")
        if (self.n_embd // self.n_head) % 2:
            raise ValueError("RoPE requires an even head_dim")
        for name in ("qk_norm", "tie_embedding", "lm_head_bias", "qkv_fusion"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        _positive_number("norm_eps", self.norm_eps, allow_none=True)
        _positive_number("rope_theta", self.rope_theta)
        _positive_number("rope_scale", self.rope_scale)
        if self.mlp_activation not in {"gelu", "relu2", "swiglu"}:
            raise ValueError("mlp_activation must be 'gelu', 'relu2', or 'swiglu'")
        _positive_number("mlp_hidden_mult", self.mlp_hidden_mult, allow_none=True)
        if self.mlp_activation != "swiglu" and self.mlp_hidden_mult is not None:
            raise ValueError("mlp_hidden_mult is only valid when mlp_activation='swiglu'")
        if self.residual_init not in {"standard", "depth_scaled"}:
            raise ValueError("residual_init must be 'standard' or 'depth_scaled'")
        if self.rope_scaling not in {"none", "linear"}:
            raise ValueError("rope_scaling must be 'none' or 'linear'")
        if self.rope_scaling == "none" and self.rope_scale != 1.0:
            raise ValueError("rope_scale must be 1.0 when rope_scaling='none'")
        if self.rope_scaling == "linear" and self.rope_scale < 1.0:
            raise ValueError("linear rope_scale must be >= 1.0")
        if self.attention_pattern not in {
            "full",
            "alternating_local_global",
            "local_global_tokens",
        }:
            raise ValueError(
                "attention_pattern must be 'full', 'alternating_local_global', "
                "or 'local_global_tokens'"
            )
        if isinstance(self.local_attention_window, bool) or not isinstance(
            self.local_attention_window, int
        ):
            raise TypeError("local_attention_window must be an integer")
        if isinstance(self.global_attention_tokens, bool) or not isinstance(
            self.global_attention_tokens, int
        ):
            raise TypeError("global_attention_tokens must be an integer")
        if self.global_attention_tokens < 0:
            raise ValueError("global_attention_tokens must be non-negative")
        if (
            self.attention_pattern in {"alternating_local_global", "local_global_tokens"}
            and self.local_attention_window < 1
        ):
            raise ValueError("local_attention_window must be positive with local attention")
        if self.attention_pattern == "full" and self.local_attention_window != 0:
            raise ValueError("local_attention_window must be 0 with full attention")
        if self.attention_pattern == "local_global_tokens" and self.global_attention_tokens < 1:
            raise ValueError("global_attention_tokens must be positive with global token attention")
        if self.attention_pattern != "local_global_tokens" and self.global_attention_tokens != 0:
            raise ValueError("global_attention_tokens is only valid with local_global_tokens")
        if self.activation_checkpointing_mode not in {"none", "full", "selective"}:
            raise ValueError("activation_checkpointing_mode must be 'none', 'full', or 'selective'")
        _positive_integer(
            "activation_checkpointing_interval",
            self.activation_checkpointing_interval,
        )
        if (
            self.activation_checkpointing_mode != "selective"
            and self.activation_checkpointing_interval != 1
        ):
            raise ValueError(
                "activation_checkpointing_interval is only configurable with "
                "activation_checkpointing_mode='selective'"
            )
        if not isinstance(self.activation_checkpointing_layers, (tuple, list)):
            raise TypeError("activation_checkpointing_layers must be a tuple or list")
        normalized_checkpoint_layers = []
        for layer_idx in self.activation_checkpointing_layers:
            if isinstance(layer_idx, bool) or not isinstance(layer_idx, int):
                raise TypeError(
                    "activation_checkpointing_layers must contain integer layer indices"
                )
            if not 0 <= layer_idx < self.n_layer:
                raise ValueError(
                    "activation_checkpointing_layers contains out-of-range layer "
                    f"index {layer_idx} for n_layer={self.n_layer}"
                )
            normalized_checkpoint_layers.append(layer_idx)
        if len(set(normalized_checkpoint_layers)) != len(normalized_checkpoint_layers):
            raise ValueError("activation_checkpointing_layers must not contain duplicates")
        if normalized_checkpoint_layers and self.activation_checkpointing_mode != "selective":
            raise ValueError(
                "activation_checkpointing_layers requires activation_checkpointing_mode='selective'"
            )
        if normalized_checkpoint_layers and self.activation_checkpointing_interval != 1:
            raise ValueError(
                "explicit activation_checkpointing_layers cannot be combined with "
                "activation_checkpointing_interval other than 1"
            )
        self.activation_checkpointing_layers = tuple(sorted(normalized_checkpoint_layers))
        return self


def _positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _positive_number(name, value, *, allow_none=False, allow_zero=False):
    if value is None and allow_none:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive finite number")
    numeric = float(value)
    invalid = numeric < 0.0 if allow_zero else numeric <= 0.0
    if not math.isfinite(numeric) or invalid:
        raise ValueError(f"{name} must be a positive finite number")


def resolve_padded_vocab_size(vocab_size, alignment):
    _positive_integer("vocab_size", vocab_size)
    _positive_integer("pad_vocab_size_to", alignment)
    return ((vocab_size + alignment - 1) // alignment) * alignment
