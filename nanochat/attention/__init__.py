"""Attention experiments share the same training and cached decoding selection."""

from .config import (
    BLOCKS, LINEAR, LINEAR_HYBRIDS, PATTERNS, SHARED_KV,
    BUDGETED as BUDGETED, RECURRENT as RECURRENT, SHARED as SHARED,
    VARIANTS as VARIANTS, VENDORS as VENDORS, hybrid_readout_layer,
)


def attention_class(config, layer_idx):
    from .dense import CausalSelfAttention
    from .mla import MultiHeadLatentAttention
    from .dsa import DeepSeekSparseAttention
    from .gated import GatedSelfAttention
    from .gdn import GatedDeltaNet
    from .qsa import QwenSparseAttention
    from .hybrids import DeltaProduct, GatedDSA, GatedDeltaProduct, GatedMLA, KimiDeltaAttention, SparseMQA
    from .csa2 import CompressedSparseAttention

    variant = config.attention_variant
    readout = hybrid_readout_layer(layer_idx, config.attention_readout_stride)
    if layer_idx == config.n_layer - 1 and variant in ("kda+dsa", "kda+gated-mla"):
        if config.attention_last_readout == "auto":
            readout = readout or config.resolved_attention_last_readout
        elif config.attention_last_readout != "periodic":
            readout = config.attention_last_readout == "readout"
    if variant in BLOCKS:
        from .blocks import CLASSES
        return CLASSES[variant]
    if variant in PATTERNS:
        from .patterns import CLASSES
        return CLASSES[variant]
    if variant in LINEAR:
        from .linear import CLASSES
        if variant in LINEAR_HYBRIDS and readout:
            return CausalSelfAttention
        return CLASSES[LINEAR_HYBRIDS.get(variant, variant)]
    if variant in SHARED_KV:
        from .sharing import SharedKVAttention
        return SharedKVAttention
    if variant == "chunked+nope":
        from .sharing import ChunkedAttention, NoPEAttention
        return NoPEAttention if readout else ChunkedAttention
    if variant == "differential":
        from .projections import DifferentialAttention
        return DifferentialAttention
    if variant == "tpa":
        from .projections import TensorProductAttention
        return TensorProductAttention
    if variant == "kda+mla+dsa":
        return DeepSeekSparseAttention if readout else KimiDeltaAttention
    if variant == "swa-gqa":
        return CausalSelfAttention
    if variant == "gdn+gated-full":
        return GatedSelfAttention if readout else GatedDeltaNet
    if variant == "gdn+swa":
        return CausalSelfAttention if readout else GatedDeltaNet
    if variant == "kda+mla":
        return MultiHeadLatentAttention if readout else KimiDeltaAttention
    if variant == "kda+mha":
        return CausalSelfAttention if readout else KimiDeltaAttention
    if variant == "kda":
        return KimiDeltaAttention
    if variant == "gdn":
        return GatedDeltaNet
    if variant == "csa2":
        return CompressedSparseAttention
    if variant == "gated-dsa+indexcache":
        return GatedDSA
    if variant == "gdp":
        return GatedDeltaProduct
    if variant == "delta-product":
        return DeltaProduct
    if variant == "gdp+sparse-mqa":
        return SparseMQA if readout else GatedDeltaProduct
    if variant in ("kda+dsa", "kda+gated-mla"):
        if not readout:
            return KimiDeltaAttention
        return GatedDSA if variant == "kda+dsa" else GatedMLA
    if variant is not None:
        raise ValueError(f"Unknown attention variant {variant!r}")

    if config.qsa_budget is not None:
        return QwenSparseAttention if readout else GatedDeltaNet
    if config.dsa_top_k is not None:
        return DeepSeekSparseAttention
    if getattr(config, "attention_output_gate", False):
        return GatedSelfAttention
    return MultiHeadLatentAttention if config.use_mla else CausalSelfAttention
