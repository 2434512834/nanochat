"""Compatibility imports for projections and dense attention."""

from nanochat.attention.dense import AttentionBase, CausalSelfAttention, Linear, apply_rotary_emb

__all__ = ["AttentionBase", "CausalSelfAttention", "Linear", "apply_rotary_emb"]
