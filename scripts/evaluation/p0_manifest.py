"""Freeze and validate the data files used by the P0 capability evaluation."""

import argparse
import json
import sys

from nanochat.eval_artifacts import atomic_write_json, ensure_distinct_paths, validate_output_target
from nanochat.p0_manifest import P0_EVAL_SUITES, build_manifest, verify_manifest


def parse_suite_specs(items):
    suites = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--suite expects NAME=PATH, got {item!r}")
        name, raw_path = item.split("=", 1)
        name = name.strip()
        if name not in P0_EVAL_SUITES:
            raise ValueError(
                f"unknown P0 suite {name!r}; expected one of {', '.join(P0_EVAL_SUITES)}"
            )
        if not raw_path.strip():
            raise ValueError(f"P0 suite {name!r} path cannot be empty")
        suites.setdefault(name, []).append(raw_path.strip())
    return suites


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze", help="hash suite files into an immutable manifest")
    freeze.add_argument(
        "--suite",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="repeat for each suite/file",
    )
    freeze.add_argument("--output", required=True)
    freeze.add_argument(
        "--require-p0-coverage", action="store_true", help="reject a partial manifest"
    )
    freeze.add_argument("--pretty", action="store_true")
    freeze.add_argument(
        "--overwrite", action="store_true", help="replace an existing manifest atomically"
    )
    verify = subparsers.add_parser("verify", help="fail when a frozen suite file changes")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--require-p0-coverage", action="store_true")
    verify.add_argument("--pretty", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            suite_specs = parse_suite_specs(args.suite)
            paths = {"manifest output": args.output}
            input_index = 0
            for suite, suite_paths in sorted(suite_specs.items()):
                for path in suite_paths:
                    paths[f"{suite} input {input_index}"] = path
                    input_index += 1
            ensure_distinct_paths(paths)
            validate_output_target(args.output, overwrite=args.overwrite)
            manifest = build_manifest(suite_specs)
            if args.require_p0_coverage:
                # Re-use the same validation on disk after writing to make the
                # command's success condition identical to a later P0 run.
                missing = [name for name in P0_EVAL_SUITES if name not in manifest["suites"]]
                if missing:
                    raise ValueError("manifest misses required P0 suites: " + ", ".join(missing))
            atomic_write_json(
                args.output,
                manifest,
                pretty=args.pretty,
                overwrite=args.overwrite,
            )
            payload = verify_manifest(args.output, require_p0_coverage=args.require_p0_coverage)
        else:
            payload = verify_manifest(args.manifest, require_p0_coverage=args.require_p0_coverage)
    except Exception as exc:
        parser.error(str(exc))
    print(
        json.dumps(payload, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
