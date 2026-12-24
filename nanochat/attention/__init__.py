"""Attention experiments share the same training and cached decoding selection."""

VENDORS = {
    "gdn": "Gated DeltaNet (recurrent only)",
    "gdn+qsa": "Alibaba Qwen4",
    "dsa": "DeepSeek / Z.ai GLM-5.3",
    "gated-dsa+indexcache": "Tencent Hy4 Preview",
    "kda+dsa": "Moonshot AI Kimi K3.1 Pro (gated DSA)",
    "kda+gated-mla": "Moonshot AI Kimi K3",
    "gdp": "Mistral 5 GDP-only ablation",
    "gdp+sparse-mqa": "Mistral 5 Nano / Flash",
    "csa2": "DeepSeek V4.1 Flash",
}
VARIANTS = tuple(k for k in VENDORS if k not in ("dsa", "gdn+qsa"))
RECURRENT = ("gdn", "kda+dsa", "kda+gated-mla", "gdp", "gdp+sparse-mqa")
SHARED = ("csa2", "gated-dsa+indexcache")
BUDGETED = (*SHARED, "kda+dsa", "gdp+sparse-mqa")


def attention_class(config, layer_idx):
    from nanochat.attention_common import CausalSelfAttention
    from nanochat.mla import MultiHeadLatentAttention

    from .dsa import DeepSeekSparseAttention
    from .gdn import GatedDeltaNet
    from .qsa import QwenSparseAttention
    from .hybrids import GatedDSA, GatedDeltaProduct, GatedMLA, KimiDeltaAttention, SparseMQA
    from .csa2 import CompressedSparseAttention

    variant = config.attention_variant
    if variant == "gdn":
        return GatedDeltaNet
    if variant == "csa2":
        return CompressedSparseAttention
    if variant == "gated-dsa+indexcache":
        return GatedDSA
    if variant == "gdp":
        return GatedDeltaProduct
    if variant == "gdp+sparse-mqa":
        return SparseMQA if layer_idx % 4 == 3 else GatedDeltaProduct
    if variant in ("kda+dsa", "kda+gated-mla"):
        if layer_idx % 4 != 3 and not (config.text_profile == "kimi-pro" and layer_idx == config.n_layer - 1):
            return KimiDeltaAttention
        return GatedDSA if variant == "kda+dsa" else GatedMLA

    if config.qsa_budget is not None:
        return QwenSparseAttention if layer_idx % 4 == 3 else GatedDeltaNet
    if config.dsa_top_k is not None:
        return DeepSeekSparseAttention
    if getattr(config, "attention_output_gate", False):
        from nanochat.experiments.attention_gate import GatedSelfAttention
        return GatedSelfAttention
    return MultiHeadLatentAttention if config.use_mla else CausalSelfAttention
