"""Load an explicit attention composition for a fresh training run."""

import json
from pathlib import Path


_PAIRS = {
    ("gdn", "qsa"): "gdn+qsa",
    ("kda", "gated-dsa"): "kda+dsa",
    ("kda", "gated-mla"): "kda+gated-mla",
    ("kda", "mla"): "kda+mla",
    ("gdn", "gated-full"): "gdn+gated-full",
    ("gdn", "swa"): "gdn+swa",
    ("kda", "mha"): "kda+mha",
}
_OPTIONS = frozenset(("qsa_budget", "sparse_budget", "qsa_index_dim", "qsa_rope_dim",
                      "qsa_kv_heads", "dsa_index_heads", "dsa_index_dim", "dsa_mla",
                      "attention_layout", "attention_last_readout", "attention_readout_stride", "qsa_tie_policy",
                      "qsa_reference_graph"))


def load_attention_composition(path):
    """Return (attention name, option overrides) from a standalone JSON file."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate attention key: {key}")
            result[key] = value
        return result

    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(data, dict) or set(data) != {"recurrent", "readout", "options"}:
        raise ValueError("attention JSON needs recurrent, readout, and options")
    pair = (data["recurrent"], data["readout"])
    if pair not in _PAIRS:
        raise ValueError(f"unsupported attention composition: {pair!r}")
    options = data["options"]
    if not isinstance(options, dict) or options.keys() - _OPTIONS:
        raise ValueError("unknown attention composition options")
    if not {"attention_layout", "attention_last_readout", "attention_readout_stride"} <= options.keys():
        raise ValueError("attention composition requires explicit layout and schedule")
    if options["attention_layout"] == "auto" or options["attention_last_readout"] == "auto":
        raise ValueError("auto attention policies are reserved for old checkpoints")
    return _PAIRS[pair], options
