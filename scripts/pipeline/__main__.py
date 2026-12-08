"""Validate, execute and inspect a local NanoChat training pipeline."""

import argparse
import json
from pathlib import Path

from nanochat.fingerprints import canonical_json_sha256
from nanochat.pipeline.config import MODULES, external_path, load, name
from nanochat.pipeline.executor import execute, provenance
from nanochat.pipeline.state import RunStore, lease, now


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("validate", "plan", "run"):
        sub = commands.add_parser(action)
        sub.add_argument("--config", type=Path, required=True)
        if action == "run":
            sub.add_argument("--dry-run", action="store_true")
            sub.add_argument("--root")
            sub.add_argument("--run-id")
    for action in ("status", "report", "resume", "cancel"):
        sub = commands.add_parser(action)
        sub.add_argument("--root", required=True)
        sub.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    try:
        return dispatch(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130


def dispatch(args):
    if args.action in {"validate", "plan", "run"}:
        config, order = load(args.config)
        fingerprint = canonical_json_sha256(config)
        if args.action != "run" or args.dry_run:
            print(json.dumps({
                "configuration_sha256": fingerprint,
                "stages": [{"id": key, "module": MODULES[config["stages"][key]["type"]],
                            **config["stages"][key]} for key in order],
            }, indent=2, ensure_ascii=False))
            return 0
        if not args.root or not args.run_id:
            raise ValueError("execution requires --root and --run-id")
    directory = external_path(args.root).resolve() / name(args.run_id)
    if directory.is_symlink():
        raise ValueError("run directory must not be a symbolic link")
    store = RunStore(directory)
    if args.action == "cancel":
        store.cancel()
        return 0
    if args.action in {"status", "report"}:
        snapshot = store.snapshot()
        if args.action == "status":
            snapshot = {key: snapshot[key] for key in ("run_id", "created", "cancelled", "stages")}
        print(json.dumps(snapshot, indent=2, ensure_ascii=False))
        return 0
    if args.action == "run":
        import os

        if os.name != "posix":
            raise ValueError("pipeline execution requires a POSIX host")
        directory.mkdir(parents=True)
    with lease(directory) as lease_fd:
        current = provenance()
        if args.action == "run":
            store.initialize({
                **current, "run_id": args.run_id, "created": now(), "config": config,
                "order": order, "configuration_sha256": fingerprint,
            }, order)
        else:
            snapshot = store.snapshot()
            if any(snapshot[key] != value for key, value in current.items()):
                raise ValueError("source or runtime identity changed; use a new run")
            if canonical_json_sha256(snapshot["config"]) != snapshot["configuration_sha256"]:
                raise ValueError("stored configuration digest is inconsistent")
            store.cancel(False)
        return execute(directory, store, lease_fd=lease_fd)


if __name__ == "__main__":
    raise SystemExit(main())
