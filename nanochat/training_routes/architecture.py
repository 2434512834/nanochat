import math

# Default fields are omitted from canonical JSON to preserve existing SHA-256 bindings.
DEFAULTS = dict(ngram_buckets=0, gated_residual=False, residual_span=0, experts=0, expert_top_k=1, shared_expert=False, rope_mode="native", rope_factor=1.0)


def architecture_options(parser):
    parser.add_argument("--ngram-buckets", type=int, default=0, help="Hashed bigram table size (0 disables)")
    parser.add_argument("--gated-residual", action="store_true")
    parser.add_argument("--residual-span", type=int, default=0, help="Extra residual every N layers (0 disables)")
    parser.add_argument("--model-type", choices=("dense", "moe"),
                        help="FFN type (default: dense, or inherit on resume). moe defaults to 8 experts.")
    parser.add_argument("--experts", type=int, default=0)
    parser.add_argument("--expert-top-k", type=int, default=1)
    parser.add_argument("--shared-expert", action="store_true")
    parser.add_argument("--rope-mode", choices=("native", "linear", "ntk"), default="native")
    parser.add_argument("--rope-factor", type=float, default=1.0)


def resolve_model_type(parser, args, *, experts_supplied, checkpoint=None):
    """Keep expert count as the single source of truth in checkpoint configs."""
    if checkpoint is not None:
        count = checkpoint.experts
        if experts_supplied and args.experts != count:
            parser.error("--experts conflicts with the checkpoint architecture")
    elif args.model_type == "moe" and not experts_supplied:
        count = 8
    else:
        count = args.experts
    kind = "moe" if count else "dense"
    if args.model_type is not None and args.model_type != kind:
        parser.error("--model-type conflicts with the checkpoint architecture" if checkpoint is not None
                     else "--model-type dense requires zero experts, moe requires at least two")
    args.model_type, args.experts = kind, count
    if not count and (args.shared_expert or args.expert_top_k != 1):
        parser.error("Expert options require --model-type moe or --experts")
    if count and not 1 <= args.expert_top_k < count:
        parser.error("Require 1 <= expert_top_k < experts")


def validate_extensions(c):
    if type(c.ngram_buckets) is not int or c.ngram_buckets < 0 or c.ngram_buckets == 1:
        raise ValueError("ngram_buckets must be zero or >= 2")
    if type(c.gated_residual) is not bool or (c.gated_residual and not c.residual_span):
        raise ValueError("gated_residual requires residual_span")
    if type(c.residual_span) is not int or (c.residual_span != 0 and not 2 <= c.residual_span <= c.n_layer):
        raise ValueError("residual_span must be zero or between 2 and n_layer")
    if type(c.experts) is not int or type(c.expert_top_k) is not int or type(c.shared_expert) is not bool:
        raise ValueError("Invalid expert types")
    if c.experts == 0:
        if c.shared_expert or c.expert_top_k != 1:
            raise ValueError("Expert options require --experts")
    elif not 1 <= c.expert_top_k < c.experts:
        raise ValueError("Require 1 <= expert_top_k < experts")
    if (type(c.rope_factor) not in (int, float) or not math.isfinite(c.rope_factor)
            or c.rope_factor < 1 or c.rope_mode not in ("native", "linear", "ntk")
            or (c.rope_mode == "native" and c.rope_factor != 1)
            or (c.rope_mode == "ntk" and c.n_embd // c.n_head <= 2)):
        raise ValueError("Invalid rotary scaling parameters")
