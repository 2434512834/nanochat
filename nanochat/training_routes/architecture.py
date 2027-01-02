import argparse
import math

from nanochat.attention.config import (
    CONFIGURABLE_READOUT_VARIANTS, GATED_READOUT_VARIANTS, QSA_TRAIN_BACKENDS, QSA_DEFAULTS,
    QSA_INDEX_BACKENDS, validate_qsa_options,
)
from .rotary import parse_position, validate_rotary

NATIVE_MIXING_OPTIONS = ("smear", "backout", "residual_lambda")
NATIVE_MIXING_PROFILES = ("native", "kimi-pro")

# Default fields are omitted from canonical JSON to preserve existing SHA-256 bindings.
DEFAULTS = dict(**QSA_DEFAULTS, depth_init="legacy", attention_block_size=16, tpa_rank=2,
                attention_output_gate=False,
                qsa_tie_policy="stable", qsa_reference_graph=False, ngram_eos_id=None, mtp_attention=False, text_profile="native", attention_layout="standard", attention_last_readout="periodic", attention_readout_stride=4, dsa_mla=False, dsa_index_heads=None, dsa_index_dim=None, dsa_index_pattern=None,
                qsa_index_dim=None, qsa_rope_dim=None, qsa_kv_heads=None,
                attention_dropout=0.0, position=None, tie_word_embeddings=False,
                learned_rms_norm=False, learned_qk_norm=None, rms_norm_eps=1e-6,
                smear=False, backout=False, residual_lambda=False,
                first_dense_layers=0, expert_hidden_dim=None, shared_expert_hidden_dim=None, expert_latent_dim=None,
                router_bias_rate=0., residual_mode="standard", residual_streams=3, qwen_gated_streams=False,
                dsa_score_gap=None, index_refresh_threshold=None, qsa_multiscale=False, qsa_adaptive=False, csa_learned_pool=False,
                ngram_buckets=0, gated_residual=False, residual_span=0, experts=0, expert_top_k=1, shared_expert=False, rope_mode="native", rope_factor=1.0)


def residual_options(parser):
    parser.add_argument("--residual-mode", choices=("standard", "attention", "attention-gated", "learned", "streams"),
                        default=DEFAULTS["residual_mode"], help="Residual strategy (default: standard single stream)")
    parser.add_argument("--residual-streams", type=int, default=DEFAULTS["residual_streams"],
                        help="Number of streams in streams mode (default: 3)")
    parser.add_argument("--gated-residual", action="store_true", help="Gate the extra residual across each span")
    parser.add_argument("--residual-span", type=int, default=0, help="Extra residual every N layers (0 disables)")


def architecture_options(parser):
    parser.add_argument("--attention-block-size", type=int, default=16,
                        help="Block or segment length for reference attention mechanisms")
    parser.add_argument("--tpa-rank", type=int, default=2, help="Contextual factor rank for TPA Q/K/V")
    parser.add_argument("--attention-output-gate", action="store_true",
                        help="Native dense MHA/GQA sigmoid gate before output projection")
    parser.add_argument("--depth-init", choices=("legacy", "scaled", "identity"), default="legacy",
                        help="Initialization only, never overwrite a loaded residual coefficient.")
    parser.add_argument("--text-profile", choices=("native", "plain", "qwen4", "kimi-pro", "minimind3"),
                        default="native", help="Select the text model's normalization, RoPE, and residual rules")
    for name, help_text in (
        ("smear", "Mix in the previous token embedding"),
        ("backout", "Subtract a learned fraction of the mid-layer residual"),
        ("residual_lambda", "Learn per-layer residual scaling and input embedding mixing"),
    ):
        parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction,
                            default=DEFAULTS[name], help=f"{help_text} (default: off)")
    parser.add_argument("--tie-word-embeddings", action=argparse.BooleanOptionalAction, default=False,
                        help="Share the token embedding with the output projection")
    parser.add_argument("--learned-rms-norm", action=argparse.BooleanOptionalAction,
                        default=DEFAULTS["learned_rms_norm"],
                        help="Learn block and final RMSNorm scales, and dense Q/K scales unless overridden (default: off)")
    parser.add_argument("--learned-qk-norm", action=argparse.BooleanOptionalAction,
                        default=DEFAULTS["learned_qk_norm"],
                        help="Override whether dense Q/K normalization has learned scales")
    parser.add_argument("--rms-norm-eps", type=float, default=DEFAULTS["rms_norm_eps"],
                        help="Epsilon for learned RMSNorm (default: 1e-6)")
    parser.add_argument("--attention-layout", choices=("standard", "grouped-qsa"), default="standard")
    parser.add_argument("--attention-last-readout", choices=("periodic", "recurrent", "readout"), default="periodic")
    parser.add_argument("--attention-readout-stride", type=int, default=4,
                        help="Place a readout layer after each N recurrent/readout layers")
    parser.add_argument("--attention-dropout", type=float, default=0.0,
                        help="Training dropout probability on attention weights (default: 0, disabled)")
    parser.add_argument("--first-dense-layers", type=int, default=0)
    parser.add_argument("--expert-hidden-dim", type=int)
    parser.add_argument("--shared-expert-hidden-dim", type=int)
    parser.add_argument("--expert-latent-dim", type=int)
    parser.add_argument("--router-bias-rate", type=float, default=0.,
                        help="Per-update selection bias step (0 disables auxiliary-free balancing)")
    residual_options(parser)
    parser.add_argument("--qwen-gated-streams", action="store_true",
                        help="Enable four gated residual streams with the qwen4 text profile")
    parser.add_argument("--dsa-mla", action="store_true")
    parser.add_argument("--dsa-index-heads", type=int)
    parser.add_argument("--dsa-index-dim", type=int)
    parser.add_argument("--dsa-index-pattern", type=str, help="Per-layer F (full) or S (shared) indexer schedule")
    parser.add_argument("--qsa-tie-policy", choices=("stable", "upstream"), default="stable",
                        help="Stable preserves cache and packing parity; upstream uses backend topk tie ordering")
    parser.add_argument("--qsa-index-dim", type=int)
    parser.add_argument("--qsa-rope-dim", type=int)
    parser.add_argument("--qsa-kv-heads", type=int)
    parser.add_argument("--qsa-attention-backend", choices=QSA_TRAIN_BACKENDS,
                        default=QSA_DEFAULTS["qsa_attention_backend"],
                        help="QSA training: reference, compact (default), or experimental Triton readout")
    parser.add_argument("--qsa-index-backend", choices=QSA_INDEX_BACKENDS, default="legacy",
                        help="legacy (default), or experimental tiled and Triton Top-K paths")
    parser.add_argument("--qsa-index-tile", type=int, default=512, help="Number of index groups per key tile")
    parser.add_argument("--qsa-streaming-topk", action="store_true", help="Merge stable Top-K across key tiles")
    parser.add_argument("--qsa-selected-backward", action="store_true", help="Differentiate selected scores only")
    parser.add_argument("--qsa-compact-indices", action="store_true", help="Store selected positions as int32")
    parser.add_argument("--qsa-index-reuse", action="store_true", help="Share index buffers within one forward")
    parser.add_argument("--qsa-dynamic-rope", action="store_true", help="Allocate rotary tables as needed")
    parser.add_argument("--dsa-score-gap", type=float, help="Keep top-k keys within this score gap of the winner")
    parser.add_argument("--index-refresh-threshold", type=float,
                        help="Refresh cached DSA indices below this per-token cosine similarity")
    parser.add_argument("--csa-learned-pool", action="store_true", help="Learn 4-token CSA2 pooling weights")
    parser.add_argument("--qsa-adaptive", action="store_true", help="Adapt multiscale mixing to local score spread")
    parser.add_argument("--qsa-multiscale", action="store_true", help="Blend 4- and 16-token QSA scores")
    parser.add_argument("--ngram-eos-id", type=int, help="EOS boundary token for Qwen layer n-grams")
    parser.add_argument("--ngram-buckets", type=int, default=0, help="Hashed bigram table size (0 disables)")
    parser.add_argument("--moe", action="store_true",
                        help="Enable MoE FFNs (default: dense; 8 experts unless specified).")
    # Keep omission distinct from explicit zero until previews and BASE resolve the model type.
    parser.add_argument("--experts", type=int)
    parser.add_argument("--expert-top-k", type=int)
    parser.add_argument("--shared-expert", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--position", type=parse_position,
                        help="RoPE geometry and cache settings as a JSON object (native MHA/GQA)")


def resolve_expert_count(moe, experts):
    """Use dense FFNs unless MoE was explicitly enabled."""
    if experts is not None and type(experts) is not int:
        raise ValueError("--experts must be an integer")
    if not moe:
        if experts not in (None, 0):
            raise ValueError("--experts requires --moe")
        return 0
    if experts is None:
        return 8
    if experts < 2:
        raise ValueError("--moe requires at least two experts")
    return experts


def resolve_expert_options(moe, experts, top_k, shared):
    """Normalize and validate fresh expert options for preview and training."""
    count = resolve_expert_count(moe, experts)
    if top_k is None:
        top_k = min(2, count - 1) if count else 1
    if shared is None:
        shared = bool(count)
    if type(top_k) is not int or type(shared) is not bool:
        raise ValueError("Invalid expert types")
    if not count and (shared or top_k != 1):
        raise ValueError("Expert options require --moe")
    if count and not 1 <= top_k < count:
        raise ValueError("Require 1 <= expert_top_k < experts")
    return count, top_k, shared


def resolve_model_type(parser, args, *, experts_supplied, checkpoint=None):
    """Keep expert count as the single source of truth in checkpoint configs."""
    if checkpoint is None:
        try:
            count, args.expert_top_k, args.shared_expert = resolve_expert_options(
                args.moe, args.experts, args.expert_top_k, args.shared_expert)
        except ValueError as error:
            parser.error(str(error))
    else:
        count = checkpoint.experts
        if experts_supplied and args.experts != count:
            parser.error("--experts conflicts with the checkpoint architecture")
        if args.moe and not count:
            parser.error("--moe conflicts with the checkpoint architecture")
        if args.shared_expert is not None and args.shared_expert != checkpoint.shared_expert:
            parser.error("--shared-expert conflicts with the checkpoint architecture")
        if args.shared_expert_hidden_dim is not None and args.shared_expert_hidden_dim != checkpoint.shared_expert_hidden_dim:
            parser.error("--shared-expert-hidden-dim conflicts with the checkpoint architecture")
        if args.expert_top_k is not None and args.expert_top_k != checkpoint.expert_top_k:
            parser.error("--expert-top-k conflicts with the checkpoint architecture")
        args.shared_expert = checkpoint.shared_expert
        args.shared_expert_hidden_dim = checkpoint.shared_expert_hidden_dim
        args.expert_top_k = checkpoint.expert_top_k
    args.model_type, args.experts = ("moe" if count else "dense"), count


def validate_extensions(c):
    for name in NATIVE_MIXING_OPTIONS:
        enabled = getattr(c, name)
        if type(enabled) is not bool:
            raise ValueError(f"{name} must be boolean")
        if enabled and c.text_profile not in NATIVE_MIXING_PROFILES:
            raise ValueError(f"{name} requires the native or kimi-pro text profile")
    if type(c.learned_rms_norm) is not bool:
        raise ValueError("learned_rms_norm must be boolean")
    if c.learned_qk_norm is not None and type(c.learned_qk_norm) is not bool:
        raise ValueError("learned_qk_norm must be boolean or null")
    if c.text_profile == "minimind3" and c.learned_qk_norm is False:
        raise ValueError("minimind3 requires learned Q/K normalization")
    if (type(c.rms_norm_eps) not in (int, float)
            or not float.fromhex("0x1p-126") <= c.rms_norm_eps <= float.fromhex("0x1.fffffep127")):
        raise ValueError("rms_norm_eps must be a positive normal FP32 value")
    if not (c.uses_learned_rms_norm or c.uses_learned_qk_norm) and c.rms_norm_eps != DEFAULTS["rms_norm_eps"]:
        raise ValueError("rms_norm_eps requires learned_rms_norm, learned_qk_norm, or the minimind3 profile")
    if type(c.attention_output_gate) is not bool or c.attention_output_gate and (
            c.text_profile != "native" or c.experts
            or c.use_mla or c.dsa_top_k or c.qsa_budget or c.attention_variant):
        raise ValueError("attention_output_gate requires native dense MHA/GQA")
    if c.depth_init not in ("legacy", "scaled", "identity"):
        raise ValueError("unknown depth_init")
    if c.depth_init != "legacy" and c.text_profile != "native":
        raise ValueError("depth_init is only defined for native residuals")
    if type(c.mtp_attention) is not bool:
        raise ValueError("mtp_attention must be boolean")
    validate_qsa_options(c)
    if c.attention_layout not in ("auto", "standard", "grouped-qsa"):
        raise ValueError("Invalid attention_layout")
    if c.attention_last_readout not in ("auto", "periodic", "recurrent", "readout"):
        raise ValueError("Invalid attention_last_readout")
    if type(c.attention_readout_stride) is not int or c.attention_readout_stride < 1:
        raise ValueError("attention_readout_stride must be a positive integer")
    if c.qsa_budget is not None and c.attention_readout_stride > c.n_layer:
        raise ValueError("GDN+QSA requires attention_readout_stride <= n_layer to install a QSA layer")
    if c.attention_readout_stride != 4 and not (c.qsa_budget is not None
                                               or c.attention_variant in CONFIGURABLE_READOUT_VARIANTS):
        raise ValueError("attention_readout_stride requires a recurrent/readout composition")
    if (c.attention_variant in CONFIGURABLE_READOUT_VARIANTS and c.attention_readout_stride > c.n_layer
            and not (c.attention_variant in GATED_READOUT_VARIANTS and c.resolved_attention_last_readout)):
        raise ValueError(f"{c.attention_variant} needs a readout layer: reduce attention_readout_stride "
                         "or select a final readout where supported")
    if c.resolved_attention_layout == "grouped-qsa" and c.qsa_budget is None:
        raise ValueError("grouped-qsa layout requires GDN+QSA")
    if c.attention_last_readout not in ("auto", "periodic") and c.attention_variant not in GATED_READOUT_VARIANTS:
        raise ValueError("attention_last_readout requires KDA with gated readout")
    if c.qsa_tie_policy not in ("stable", "upstream") or (c.qsa_tie_policy == "upstream" and c.qsa_budget is None):
        raise ValueError("upstream QSA tie ordering requires GDN+QSA")
    if type(c.qsa_reference_graph) is not bool or (c.qsa_reference_graph and
            (c.resolved_attention_layout != "grouped-qsa" or c.qsa_budget is None)):
        raise ValueError("qsa_reference_graph requires grouped-qsa GDN+QSA")
    if c.text_profile not in ("native", "plain", "qwen4", "kimi-pro", "minimind3"):
        raise ValueError("Invalid text_profile")
    if c.text_profile in ("plain", "minimind3") and (
            c.use_mla or c.dsa_top_k is not None or c.qsa_budget is not None or c.attention_variant is not None
            or c.experts or c.ngram_buckets or c.mtp_attention
            or c.residual_mode != "standard" or c.residual_span or c.gated_residual
            or c.ffn_activation not in ("swiglu", "relu2") or c.backout_mode != "midpoint"):
        raise ValueError(f"{c.text_profile} requires dense text MHA/GQA, standard residuals and SwiGLU or ReLU2")
    if c.text_profile == "minimind3" and (
            not c.tie_word_embeddings or c.ffn_activation != "swiglu" or c.attention_dropout or c.conditional_embedding
            or c.window_pattern.upper() != "L" or c.attention_output_gate):
        raise ValueError("minimind3 requires tied embeddings, SwiGLU, full causal attention and zero dropout")
    if type(c.qwen_gated_streams) is not bool:
        raise ValueError("qwen_gated_streams must be boolean")
    if c.qwen_gated_streams and (c.text_profile != "qwen4" or c.residual_mode != "standard" or c.residual_span):
        raise ValueError("qwen_gated_streams requires qwen4 with standard residual_mode and no residual_span")
    dsa_hybrid = c.attention_variant in ("kda+dsa", "gated-dsa+indexcache", "kda+mla+dsa")
    dsa_budget = c.sparse_budget if dsa_hybrid else c.dsa_top_k
    for name in ("dsa_index_heads", "dsa_index_dim", "qsa_index_dim", "qsa_rope_dim", "qsa_kv_heads"):
        value = getattr(c, name)
        budget = dsa_budget if name.startswith("dsa") else c.qsa_budget
        if value is not None and (budget is None or type(value) is not int or value < 1):
            raise ValueError(f"Invalid {name} for selected attention")
    dim = c.attention_head_dim
    if type(c.dsa_mla) is not bool or c.dsa_mla and (dsa_budget is None or dim < 4):
        raise ValueError("dsa_mla requires DSA and head dimension >= 4")
    if c.dsa_index_pattern is not None and (c.dsa_top_k is None or not isinstance(c.dsa_index_pattern, str)
            or len(c.dsa_index_pattern) != c.n_layer or set(c.dsa_index_pattern) - set("FS")
            or not c.dsa_index_pattern.startswith("F")):
        raise ValueError("dsa_index_pattern needs one F/S per layer and an initial F")
    if c.dsa_index_pattern and "S" in c.dsa_index_pattern and c.window_pattern.upper() != "L":
        raise ValueError("Shared DSA indices require full windows across the layer schedule")
    if c.qsa_kv_heads is not None and c.qsa_kv_heads != c.n_kv_head:
        raise ValueError("qsa_kv_heads must match the KV cache layout")
    if c.qsa_rope_dim and (c.qsa_rope_dim % 2 or c.qsa_rope_dim > dim):
        raise ValueError("Invalid QSA rotary dimension")
    if c.qsa_index_dim and (c.qsa_index_dim % 2 or c.qsa_index_dim > dim):
        raise ValueError("QSA index dimension must be even and fit the rotary table")
    if type(c.attention_dropout) not in (float, int) or not 0 <= c.attention_dropout < 1:
        raise ValueError("attention_dropout must be in [0, 1)")
    if c.attention_dropout and (c.dsa_top_k is not None or c.qsa_budget is not None
                                or c.attention_variant not in (None, "kda+gated-mla")):
        raise ValueError("attention_dropout requires dense or MLA attention")
    if c.index_refresh_threshold is not None and (
            c.attention_variant != "gated-dsa+indexcache" or c.dsa_mla or
            type(c.index_refresh_threshold) not in (int, float) or not -1 <= c.index_refresh_threshold <= 1):
        raise ValueError("index_refresh_threshold requires non-latent gated DSA and a cosine in [-1, 1]")
    if type(c.csa_learned_pool) is not bool or (c.csa_learned_pool and c.attention_variant != "csa2"):
        raise ValueError("csa_learned_pool requires CSA2")
    if c.dsa_score_gap is not None and (c.dsa_top_k is None or type(c.dsa_score_gap) not in (float, int)
                                        or not 0 <= c.dsa_score_gap < math.inf):
        raise ValueError("dsa_score_gap requires DSA and a finite nonnegative gap")
    if type(c.qsa_adaptive) is not bool or (c.qsa_adaptive and not c.qsa_multiscale):
        raise ValueError("qsa_adaptive requires qsa_multiscale")
    if type(c.qsa_multiscale) is not bool or (c.qsa_multiscale and c.qsa_budget is None):
        raise ValueError("qsa_multiscale requires GDN+QSA")
    if c.ngram_eos_id is not None and (c.text_profile != "qwen4" or not c.ngram_buckets or
            type(c.ngram_eos_id) is not int or not 0 <= c.ngram_eos_id < c.vocab_size):
        raise ValueError("ngram_eos_id requires a Qwen layer n-gram table and valid token ID")
    if type(c.ngram_buckets) is not int or c.ngram_buckets < 0 or c.ngram_buckets == 1:
        raise ValueError("ngram_buckets must be zero or >= 2")
    if type(c.gated_residual) is not bool or (c.gated_residual and not c.residual_span):
        raise ValueError("gated_residual requires residual_span")
    if type(c.residual_span) is not int or (c.residual_span != 0 and not 2 <= c.residual_span <= c.n_layer):
        raise ValueError("residual_span must be zero or between 2 and n_layer")
    if type(c.experts) is not int or type(c.expert_top_k) is not int or type(c.shared_expert) is not bool:
        raise ValueError("Invalid expert types")
    if type(c.first_dense_layers) is not int or not 0 <= c.first_dense_layers < c.n_layer:
        raise ValueError("first_dense_layers must leave at least one routed layer")
    if c.expert_hidden_dim is not None and (type(c.expert_hidden_dim) is not int or c.expert_hidden_dim < 1):
        raise ValueError("expert_hidden_dim must be positive")
    if c.shared_expert_hidden_dim is not None and (type(c.shared_expert_hidden_dim) is not int or c.shared_expert_hidden_dim < 1 or not c.shared_expert):
        raise ValueError("shared_expert_hidden_dim requires a shared expert and a positive width")
    if c.expert_latent_dim is not None and (type(c.expert_latent_dim) is not int or
                                            not 0 < c.expert_latent_dim < c.n_embd):
        raise ValueError("expert_latent_dim must be positive and smaller than model width")
    if type(c.router_bias_rate) not in (int, float) or not 0 <= c.router_bias_rate <= 1:
        raise ValueError("router_bias_rate must be in [0, 1]")
    if c.residual_mode not in ("standard", "learned", "attention", "attention-gated", "streams"):
        raise ValueError("Unknown residual_mode")
    if (type(c.residual_streams) is not int or c.residual_streams < 2 or
            (c.residual_mode != "streams" and c.residual_streams != 3)):
        raise ValueError("residual_streams requires streams mode and at least two streams")
    if c.residual_mode != "standard" and c.residual_span:
        raise ValueError("Select residual_mode or residual_span, not both")
    if c.residual_mode in ("attention", "attention-gated") and c.n_layer < 2:
        raise ValueError("Attention residuals require two or more layers")
    if c.experts == 0:
        if c.first_dense_layers or c.expert_hidden_dim or c.expert_latent_dim or c.router_bias_rate:
            raise ValueError("Expert extensions require MoE")
        if c.shared_expert or c.shared_expert_hidden_dim or c.expert_top_k != 1:
            raise ValueError("Expert options require --experts")
    elif not 1 <= c.expert_top_k < c.experts:
        raise ValueError("Require 1 <= expert_top_k < experts")
    validate_rotary(c)
