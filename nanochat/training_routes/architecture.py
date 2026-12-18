import math

# Default fields are omitted from canonical JSON to preserve existing SHA-256 bindings.
DEFAULTS = dict(experts=0, expert_top_k=1, shared_expert=False, rope_mode="native", rope_factor=1.0)


def architecture_options(parser):
    parser.add_argument("--experts", type=int, default=0)
    parser.add_argument("--expert-top-k", type=int, default=1)
    parser.add_argument("--shared-expert", action="store_true")
    parser.add_argument("--rope-mode", choices=("native", "linear", "ntk"), default="native")
    parser.add_argument("--rope-factor", type=float, default=1.0)


def validate_extensions(c):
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
