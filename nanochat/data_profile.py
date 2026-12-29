"""Load data-policy presets through each stage's existing CLI parser."""

import argparse
import json
from pathlib import Path
import sys


_COMMON = {"--max-seq-len", "--tokenized-cache-dir"}
_OPTIONS = {
    "base": _COMMON | {
        "--dataset-path", "--data-shuffle-seed", "--shuffle-buffer-size", "--shuffle-active-groups",
        "--shuffle-buffer-bytes", "--packing-buffer-size", "--row-group-cache-mib",
        "--tokenized-cache-dir", "--fair-packing", "--no-fair-packing",
        "--independent-documents", "--no-independent-documents", "--context-overlap",
    },
    "cpt": _COMMON | {
        "--train", "--validation", "--replay", "--replay-validation", "--replay-fraction",
        "--task", "--corpus-context", "--sampling-schedule", "--sampler", "--example-storage",
        "--token-weighted-sampling", "--no-token-weighted-sampling", "--data-guard", "--reject-overlap-tokens",
    },
    "sft": _COMMON | {"--sft-sampling-recipe", "--sft-shuffle-seed", "--sft-packing-policy"},
}


def parse_data_profile(parser, stage, argv=None):
    """Prepend profile options so explicit scalar CLI arguments take precedence."""
    parser.add_argument("--data-profile", nargs=2, metavar=("JSON", "PRESET"),
                        default=argparse.SUPPRESS, help="Named data preset from a shared JSON file")
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--data-profile", nargs=2)
    known, remaining = selector.parse_known_args(sys.argv[1:] if argv is None else argv)
    if known.data_profile is None:
        return parser.parse_args(remaining)
    path, preset = known.data_profile
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        if config["version"] != 1:
            raise ValueError("Unsupported data profile version")
        selected = config["presets"][preset]
        groups = (config.get("defaults", {}).get(stage, []), selected.get(stage, []))
        if any(not isinstance(group, list) or any(not isinstance(option, str) for option in group)
               for group in groups):
            raise ValueError("Stage data options must be arrays of CLI arguments")
        length = selected["context_tokens"]
        if type(length) is not int or length < 1:
            raise ValueError("context_tokens must be a positive integer")
        options = ["--max-seq-len", str(length), *groups[0], *groups[1]]
        for option in options:
            if (option.startswith("--") or option == "-h") and option.split("=", 1)[0] not in _OPTIONS[stage]:
                raise ValueError(f"Option {option!r} is outside the {stage} data profile")
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"Invalid data profile {path} preset {preset!r}: {error}")
    return parser.parse_args([*options, *remaining])
