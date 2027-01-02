"""Attention choices, head counts, and layer layouts for the experiment runs."""

QSA_BACKEND_STATUS = {"reference": "reference", "compact": "default", "triton": "experimental",
                      "flashinfer": "experimental_unverified"}
DSA_BACKEND_STATUS = {"compact": "default", "indexed": "experimental"}
QSA_INFERENCE_BACKENDS = tuple(QSA_BACKEND_STATUS)
QSA_TRAIN_BACKENDS = tuple(name for name in QSA_INFERENCE_BACKENDS if name != "flashinfer")
DSA_TRAIN_BACKENDS = tuple(DSA_BACKEND_STATUS)
QSA_INDEX_BACKENDS = ("legacy", "tiled", "triton")
QSA_DEFAULTS = dict(qsa_attention_backend="compact", qsa_index_backend="legacy",
                    qsa_index_tile=512, qsa_streaming_topk=False, qsa_selected_backward=False,
                    qsa_compact_indices=False, qsa_index_reuse=False,
                    qsa_dynamic_rope=False)


def optimized_selector(c):
    return c.qsa_index_backend != "legacy" or c.qsa_streaming_topk or c.qsa_selected_backward


def validate_qsa_options(c):
    for key, default in QSA_DEFAULTS.items():
        value = getattr(c, key)
        if type(value) is not type(default):
            raise ValueError(f"{key} must be {type(default).__name__}")
        if value != default and c.qsa_budget is None:
            raise ValueError(f"{key} requires GDN+QSA")
    if c.qsa_attention_backend not in QSA_TRAIN_BACKENDS or c.qsa_index_backend not in QSA_INDEX_BACKENDS:
        raise ValueError("Unknown QSA attention or index backend")
    if c.qsa_attention_backend == "reference" and (
            optimized_selector(c) or c.qsa_index_reuse or c.qsa_compact_indices):
        raise ValueError("QSA reference uses the original dense selector and mask")
    if c.qsa_index_tile < 1 or (c.qsa_index_tile != 512 and not (
            c.qsa_index_backend == "tiled" or c.qsa_streaming_topk)):
        raise ValueError("qsa_index_tile must be positive and requires tiling or streaming")
    if c.qsa_multiscale and optimized_selector(c):
        raise ValueError("The optimized QSA selector does not support multiscale score gradients")
    if (c.qsa_streaming_topk or c.qsa_index_backend == "triton") and c.qsa_tie_policy != "stable":
        raise ValueError("Streaming and Triton QSA require stable tie ordering")
    if c.qsa_dynamic_rope and c.position is not None:
        raise ValueError("Custom position settings already specify the rotary cache policy")


VENDORS = {
    "gdn": "Gated DeltaNet (recurrent only)",
    "kda": "Kimi Delta Attention (recurrent only)",
    "kda+mha": "Kimi Delta Attention with full multi-head attention",
    "gdn+qsa": "Gated DeltaNet with QSA sparse readout",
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
    "gdn+gated-full": "Gated DeltaNet with gated full attention",
    "kda+mla": "Kimi Linear-style KDA and MLA",
    "kda+mla+dsa": "GLM-style KDA with latent DSA",
    "csa+hca+swa": "DeepSeek-style compressed sparse and highly compressed attention",
    "msa": "MiniMax block sparse attention",
    "lightning+full": "Lightning Attention with full attention",
    "gemma-kv": "Sliding and global attention sharing KV across layers",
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
RECURRENT = ("gdn", "kda", "kda+mha", "kda+dsa", "kda+gated-mla", "gdp", "delta-product", "gdp+sparse-mqa",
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
REFERENCE = (*LINEAR, *BLOCKS, *PATTERNS, *SHARED_KV, "differential", "tpa")
GATED_READOUT_VARIANTS = ("kda+dsa", "kda+gated-mla")
CONFIGURABLE_READOUT_VARIANTS = (*GATED_READOUT_VARIANTS, "kda+mla", "kda+mha", "gdn+swa", "gdn+gated-full")

# Release status for the architecture choice. Kernel eligibility stays in the runtime.
ATTENTION_STATUS = {
    **dict.fromkeys(ATTENTION_CHOICES, "pending_acceptance"),
    **dict.fromkeys(REFERENCE, "experimental"),
    **dict.fromkeys(("mha", "mqa", *GQA_KV_HEADS), "mainline"),
    **dict.fromkeys(("moba", "nsa", "kda+mha"), "validated_on_sm89"),
}
MIN_LAYERS = {
    **dict.fromkeys((*REFERENCE, "gdn", "kda", "gdp", "delta-product", "swa-gqa"), 1),
    **dict.fromkeys((*LINEAR_HYBRIDS, "gemma-kv"), 4),
    "gated-dsa+indexcache": 2, "csa2": 3, "csa+hca+swa": 2, "yoco": 3,
}


def hybrid_readout_layer(layer_idx, stride=4):
    return layer_idx % stride == stride - 1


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
        return [short if hybrid_readout_layer(i, config.attention_readout_stride) else long for i in range(config.n_layer)]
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
