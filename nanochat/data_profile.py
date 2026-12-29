"""Load data-policy presets through each stage's existing CLI parser."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


_COMMON = {"--max-seq-len", "--tokenized-cache-dir"}
_OPTIONS = {
    "base": _COMMON | {
        "--dataset-path", "--data-shuffle-seed", "--shuffle-buffer-size", "--shuffle-active-groups",
        "--shuffle-buffer-bytes", "--packing-buffer-size", "--packing-policy", "--row-group-cache-mib",
        "--independent-documents", "--no-independent-documents", "--context-overlap",
    },
    "cpt": _COMMON | {
        "--train", "--validation", "--replay", "--replay-validation", "--replay-fraction",
        "--task", "--corpus-context", "--sampling-schedule", "--sampler", "--example-storage",
        "--token-weighted-sampling", "--no-token-weighted-sampling", "--data-guard", "--reject-overlap-tokens",
        "--fim-source",
    },
    "sft": _COMMON | {"--sft-sampling-recipe", "--sft-shuffle-seed", "--sft-packing-policy"},
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate data profile key: {key}")
        result[key] = value
    return result


def _profile_options(config, stage, preset):
    """Validate one preset and return its data-only CLI overrides."""
    if config["version"] != 1:
        raise ValueError("Unsupported data profile version")
    if set(config) - {"version", "defaults", "presets"}:
        raise ValueError("Unknown data profile top-level field")
    defaults = config.get("defaults", {})
    if not isinstance(defaults, dict) or set(defaults) - set(_OPTIONS):
        raise ValueError("Unknown data profile defaults stage")
    selected = config["presets"][preset]
    if not isinstance(selected, dict) or set(selected) - {"context_tokens", *_OPTIONS}:
        raise ValueError("Unknown data profile preset field")

    default_options = defaults.get(stage, [])
    preset_options = selected.get(stage, [])
    for group in (default_options, preset_options):
        if not isinstance(group, list) or any(not isinstance(option, str) for option in group):
            raise ValueError("Stage data options must be arrays of CLI arguments")
    length = selected["context_tokens"]
    if type(length) is not int or length < 1:
        raise ValueError("context_tokens must be a positive integer")

    options = ["--max-seq-len", str(length), *default_options, *preset_options]
    for option in options:
        if option.startswith("--") or option == "-h":
            if option.split("=", 1)[0] not in _OPTIONS[stage]:
                raise ValueError(f"Option {option!r} is outside the {stage} data profile")
    return options


def expand_data_profile(parser, stage, argv=None, *, identity=None):
    """Resolve one data profile for both audits and the training entry point."""
    parser.add_argument("--data-profile", nargs=2, metavar=("JSON", "PRESET"),
                        default=argparse.SUPPRESS, help="Named data preset from a shared JSON file")
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--data-profile", nargs=2)
    known, remaining = selector.parse_known_args(sys.argv[1:] if argv is None else argv)
    if known.data_profile is None:
        return remaining
    path, preset = known.data_profile
    try:
        payload = Path(path).read_bytes()
        config = json.loads(payload, object_pairs_hook=_unique_object)
        options = _profile_options(config, stage, preset)
        if identity is not None:
            identity.update(path=str(Path(path).resolve()), preset=preset,
                            sha256=hashlib.sha256(payload).hexdigest())
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"Invalid data profile {path} preset {preset!r}: {error}")
    return [*options, *remaining]


def parse_data_profile(parser, stage, argv=None):
    """Prepend profile options so explicit scalar CLI arguments take precedence."""
    identity = {}
    args = parser.parse_args(expand_data_profile(parser, stage, argv, identity=identity))
    if identity:
        args.data_profile_identity = identity
    return args
