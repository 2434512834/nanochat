"""Attention choices, head counts, and layer layouts for the experiment runs."""

VENDORS = {
    "gdn": "Gated DeltaNet (recurrent only)",
    "gdn+qsa": "Qwen4-style GDN and QSA",
    "dsa": "DeepSeek-style DSA",
    "gated-dsa+indexcache": "Hy4-style gated DSA and shared indices",
    "kda+dsa": "Kimi-style KDA and gated DSA",
    "kda+gated-mla": "Kimi-style KDA and gated MLA",
    "gdp": "Gated DeltaProduct (recurrent only)",
    "delta-product": "DeltaProduct without inter-token decay",
    "gdp+sparse-mqa": "Mistral-style GDP and sparse MQA",
    "csa2": "DeepSeek-style compressed and sliding-window attention",
    "swa-gqa": "Sliding-window GQA at every layer",
    "gdn+swa": "Gated DeltaNet with sliding-window attention",
    "gdn+gated-full": "Qwen3.5-style GDN and gated full attention",
    "kda+mla": "Kimi Linear-style KDA and MLA",
    "kda+mla+dsa": "GLM-style KDA with latent DSA",
    "csa+hca+swa": "DeepSeek-style compressed sparse and highly compressed attention",
    "msa": "MiniMax block sparse attention",
    "lightning+full": "Lightning Attention with full attention",
    "gemma-kv": "Sliding and global attention sharing KV across layers",
    "chunked+nope": "Chunked RoPE and full NoPE",
    "nsa": "Native sparse attention",
    "moba": "Mixture of block attention",
    "gla": "Gated linear attention",
    "retnet": "Multi-scale retention",
    "longnet": "Dilated attention",
    "differential": "Differential attention",
    "mamba+swa": "Samba-style selective state space and sliding attention",
    "rg-lru+swa": "RecurrentGemma-style RG-LRU and local attention",
    "infini": "Segment attention with compressive memory",
    "bigbird": "Local, random and global attention",
    "reformer": "LSH attention",
    "performer": "FAVOR+ positive random features",
    "linformer": "Causal low-rank sequence projection",
    "longformer": "Sliding window with global tokens",
    "yoco": "Local self-decoder and shared cross-decoder",
    "tpa": "Tensor product attention",
    "gsa": "Gated slot attention",
    "mamba+full": "Jamba-style selective state space and global attention",
    "h-transformer": "Hierarchical attention",
}

GQA_KV_HEADS = {"gqa-2": 2, "gqa-4": 4}
ATTENTION_KV_HEADS = {**GQA_KV_HEADS, "mqa": 1, "swa-gqa": 2}
ATTENTION_CHOICES = ("mha", "mqa", "mla", *VENDORS, *GQA_KV_HEADS)
DEFAULT_TRAIN_ATTENTION = "gqa-2"

VARIANTS = tuple(name for name in VENDORS if name not in ("dsa", "gdn+qsa"))
RECURRENT = ("gdn", "kda+dsa", "kda+gated-mla", "gdp", "delta-product", "gdp+sparse-mqa",
             "gdn+swa", "gdn+gated-full", "kda+mla", "kda+mla+dsa")
LINEAR_HYBRIDS = {
    "lightning+full": "lightning", "mamba+full": "mamba",
    "mamba+swa": "mamba", "rg-lru+swa": "rg-lru",
}
LINEAR = ("gla", "retnet", "gsa", "performer", *LINEAR_HYBRIDS)
BLOCKS = ("moba", "msa", "nsa", "csa+hca+swa", "h-transformer")
PATTERNS = ("longnet", "bigbird", "longformer", "reformer", "linformer", "infini")
SHARED_KV = ("gemma-kv", "yoco")
SHARED = ("csa2", "gated-dsa+indexcache", *SHARED_KV)
BUDGETED = ("csa2", "gated-dsa+indexcache", "kda+dsa", "gdp+sparse-mqa",
            "kda+mla+dsa", "moba", "msa", "nsa", "csa+hca+swa")
LATENT = ("kda+mla",)
LOCAL = ("swa-gqa", "gdn+swa", "mamba+swa", "rg-lru+swa")
REFERENCE = (*LINEAR, *BLOCKS, *PATTERNS, *SHARED_KV, "chunked+nope", "differential", "tpa")
MIN_LAYERS = {
    **dict.fromkeys((*REFERENCE, "gdn", "gdp", "delta-product", "swa-gqa"), 1),
    **dict.fromkeys((*LINEAR_HYBRIDS, "gemma-kv", "chunked+nope"), 4),
    "gated-dsa+indexcache": 2, "csa2": 3, "csa+hca+swa": 2, "yoco": 3,
}


def hybrid_readout_layer(layer_idx):
    return layer_idx % 4 == 3


def attention_window_lengths(config):
    long_window = config.sequence_len if config.long_window is None else config.long_window
    short_window = config.short_window
    if short_window is None:
        short_window = (max(1, config.sequence_len // 4) if config.attention_variant in (*LOCAL, *SHARED_KV)
                        else min(long_window, -(-long_window // 4 // 128) * 128))
    return long_window, short_window


def attention_window_sizes(config):
    """Resolve causal (left, right) windows for each layer."""
    long_window, short_window = attention_window_lengths(config)
    long, short = (long_window, 0), (short_window, 0)
    if config.attention_variant == "swa-gqa":
        return [short] * config.n_layer
    if config.attention_variant in LOCAL:
        return [short if hybrid_readout_layer(i) else long for i in range(config.n_layer)]
    if config.attention_variant == "yoco":
        return [short if i < config.n_layer // 2 else long for i in range(config.n_layer)]
    if config.attention_variant == "gemma-kv":
        # Each half ends in a global layer, including shallow four-layer runs.
        return [long if gemma_global(i, config.n_layer) else short for i in range(config.n_layer)]
    pattern = config.window_pattern.upper()
    windows = [short if pattern[i % len(pattern)] == "S" else long for i in range(config.n_layer)]
    # Legacy window patterns finish with a full-context layer.
    windows[-1] = long
    return windows


def gemma_global(i, depth):
    return hybrid_readout_layer(i) or i in (depth // 2 - 1, depth - 1)
