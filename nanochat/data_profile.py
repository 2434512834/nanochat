"""Resolve training options through each stage's existing CLI parser."""

import argparse
import hashlib
from pathlib import Path
import sys

from nanochat.training_routes.admission import parse_training_row


_COMMON = {"--max-seq-len", "--tokenized-cache-dir"}
_OPTIONS = {
    "base": _COMMON
    | {
        "--dataset-path",
        "--data-shuffle-seed",
        "--shuffle-buffer-size",
        "--shuffle-active-groups",
        "--shuffle-buffer-bytes",
        "--packing-buffer-size",
        "--packing-policy",
        "--row-group-cache-mib",
        "--independent-documents",
        "--no-independent-documents",
        "--context-overlap",
    },
    "cpt": _COMMON
    | {
        "--train",
        "--validation",
        "--replay",
        "--replay-validation",
        "--replay-fraction",
        "--task",
        "--corpus-context",
        "--sampling-schedule",
        "--sampler",
        "--example-storage",
        "--token-weighted-sampling",
        "--no-token-weighted-sampling",
        "--data-guard",
        "--reject-overlap-tokens",
        "--fim-source",
    },
    "sft": _COMMON | {"--sft-sampling-recipe", "--sft-shuffle-seed", "--sft-packing-policy"},
}


def expand_data_profile(parser, stage, argv=None, *, identity=None):
    """Resolve one data profile for both audits and the training entry point."""
    parser.add_argument(
        "--data-profile",
        nargs=2,
        metavar=("JSON", "PRESET"),
        default=argparse.SUPPRESS,
        help="Named data preset from a shared JSON file",
    )
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--data-profile", nargs=2)
    known, remaining = selector.parse_known_args(sys.argv[1:] if argv is None else argv)
    if known.data_profile is None:
        return remaining
    path, preset = known.data_profile
    try:
        payload = Path(path).read_bytes()
        config = parse_training_row(payload)
        if type(config["version"]) is not int or config["version"] != 1:
            raise ValueError("Unsupported data profile version")
        if set(config) - {"version", "defaults", "presets"}:
            raise ValueError("Unknown data profile top-level field")
        defaults = config.get("defaults", {})
        if not isinstance(defaults, dict) or set(defaults) - set(_OPTIONS):
            raise ValueError("Unknown data profile defaults stage")
        selected = config["presets"][preset]
        if not isinstance(selected, dict) or set(selected) - {"context_tokens", *_OPTIONS}:
            raise ValueError("Unknown data profile preset field")
        groups = (defaults.get(stage, []), selected.get(stage, []))
        if any(
            not isinstance(group, list) or any(not isinstance(option, str) for option in group) for group in groups
        ):
            raise ValueError("Stage data options must be arrays of CLI arguments")
        length = selected["context_tokens"]
        if type(length) is not int or length < 1:
            raise ValueError("context_tokens must be a positive integer")
        options = ["--max-seq-len", str(length), *groups[0], *groups[1]]
        for option in options:
            if (option.startswith("--") or option == "-h") and option.split("=", 1)[0] not in _OPTIONS[stage]:
                raise ValueError(f"Option {option!r} is outside the {stage} data profile")
        if identity is not None:
            identity.update(path=str(Path(path).resolve()), preset=preset, sha256=hashlib.sha256(payload).hexdigest())
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"Invalid data profile {path} preset {preset!r}: {error}")
    return [*options, *remaining]


def _config_arguments(parser, options):
    """Translate a JSON object to CLI options without duplicating defaults or choices."""
    if not isinstance(options, dict):
        raise ValueError("stage options must be an object")
    actions = {
        action.option_strings[0][2:]: action
        for action in parser._actions
        if action.option_strings and action.option_strings[0].startswith("--")
    }
    arguments = []
    for key, value in options.items():
        action = actions.get(key)
        if (
            action is None
            or key in {"data-profile", "training-config", "help"}
            or action.help == argparse.SUPPRESS
            and key != "strict-fp32"
        ):
            raise ValueError(f"unknown training setting {key!r}")
        option = action.option_strings[0]
        if isinstance(action, argparse.BooleanOptionalAction):
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
            arguments.append(option if value else f"--no-{key}")
            continue
        if isinstance(action, argparse._StoreTrueAction):
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
            if value:
                arguments.append(option)
            continue
        types = {int: (int,), float: (int, float)}.get(action.type, (str,))
        repeated = isinstance(action, argparse._AppendAction)
        values = value if repeated else [value]
        if action.nargs is not None or not isinstance(values, list) or any(type(item) not in types for item in values):
            raise ValueError(f"{key} has the wrong JSON type")
        arguments.extend(f"{option}={item}" for item in values)
    return arguments


def parse_data_profile(parser, stage, argv=None, *, provided=None):
    """Apply data preset, training settings and explicit CLI flags in ascending priority."""
    argv = sys.argv[1:] if argv is None else argv
    config_identity = {}
    config_flags = []
    if stage in {"base", "sft"}:
        parser.add_argument(
            "--training-config", metavar="JSON", default=argparse.SUPPRESS, help="Versioned BASE/SFT settings"
        )
        selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        selector.add_argument("--training-config", type=Path)
        selection, argv = selector.parse_known_args(argv)
        path = selection.training_config
        if path is not None:
            try:
                payload = path.read_bytes()
                document = parse_training_row(payload)
                if type(document.get("version")) is not int or document["version"] != 1:
                    raise ValueError("version must be 1")
                if set(document) != {"version", stage}:
                    raise ValueError(f"expected only version and {stage} sections")
                config_flags = _config_arguments(parser, document[stage])
                config_identity = {"path": str(path.resolve()), "sha256": hashlib.sha256(payload).hexdigest()}
            except (OSError, ValueError) as error:
                parser.error(f"Invalid training config {path}: {error}")

    profile_identity = {}
    flags = expand_data_profile(parser, stage, [*config_flags, *argv], identity=profile_identity)
    args = parser.parse_args(flags)
    if provided is not None:
        provided.update(flag.partition("=")[0] for flag in flags if flag.startswith("--"))
    if profile_identity:
        args.data_profile_identity = profile_identity
    if config_identity:
        args.training_config_identity = config_identity
    return args
