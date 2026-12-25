"""Offline recipe, evidence, recovery, catalog and report commands. No training side effects."""
import argparse
import json
from pathlib import Path
import sys

from nanochat import local_recipe
from nanochat.training_ops import experiments
from nanochat.training_routes.admission import parse_training_row


def _read(path):
    return parse_training_row(path.read_bytes())


def recipe(args):
    from nanochat.training_ops.mixture import adapt, compare_committed
    from nanochat.tokenizer import RustBPETokenizer
    from scripts.sft_cycle import _load
    if args.command == "freeze":
        spec = _read(args.file)
        capacity = args.max_seq_len + 1
        if getattr(args, "prepare_supplement", None):
            from scripts.zh_specialists import publish as publish_specialists
            source_id, config_path = args.prepare_supplement
            sources = [s for s in spec["sources"] if s["id"] == source_id]
            if len(sources) != 1 or source_id not in spec.get("allocation", {}).get("supplements", []):
                raise ValueError("Declare a unique approved supplement ID")
            source = sources[0]
            target = Path(source["path"])
            if (source["kind"] != "jsonl" or source.get("origin") != "SYNTHETIC" or target.name != "sft"
                    or target.parent.exists() or args.output.exists()):
                raise ValueError("Expected a new synthetic bundle directory ending in /sft and a new recipe")
            publish_specialists(_read(Path(config_path)), target.parent)
    else:
        frozen, _ = _load(args.file)
        capacity = frozen["capacity"]
    tok = RustBPETokenizer.from_directory(args.tokenizer_dir)
    if args.command != "freeze":
        local_recipe.replay(frozen, tok, capacity)
        if args.command == "coverage":
            result = dict(expected=frozen["distribution"], source_audit=frozen.get("source_audit"),
                          committed="NOT VERIFIED", recipe_sha256=frozen["recipe_sha256"])
            if "allocation" in frozen:
                from nanochat.training_ops.allocation import exposure_report
                result.update(allocation=frozen["allocation"], exposure=exposure_report(frozen))
            if args.checkpoint:
                from nanochat.checkpoint_manager import _verify_candidate_checkpoint
                path = args.checkpoint
                if not path.stem.startswith("meta_") or not path.stem[5:].isdigit():
                    raise ValueError("Supply meta_NNNNNN.json")
                meta = _verify_candidate_checkpoint(path.parent, int(path.stem[5:]), purpose="resume")
                if meta["sft_resume"]["data_fingerprint"] != frozen["recipe_sha256"]:
                    raise ValueError("Checkpoint belongs to another recipe")
                actual = meta["sft_exposures"]["local_distribution"]
                result.update(committed=actual, tokens=meta["sft_tokens"], coverage=meta["sft_coverage"])
                if "allocation" in frozen:
                    result["exposure"] = exposure_report(frozen, actual)
                if meta["sft_coverage"]["committed_examples"] == len(frozen["indices"]):
                    result["realized_shares"] = compare_committed(frozen, actual)
            return result
        spec = adapt(frozen, _read(args.observation), _read(args.policy))
    if "phases" not in spec:
        spec["freeze_sources"] = True
    plan, _, _ = local_recipe.build(spec, tok, capacity)
    publish(args.output, plan)
    return dict(output=str(args.output), sha256=plan["recipe_sha256"], distribution=plan["distribution"],
                **({"allocation": plan["allocation"]} if "allocation" in plan else {}),
                source_audit=plan.get("source_audit"))


def publish(path, value):
    from tempfile import TemporaryDirectory
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / "payload"
        with pending.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, path)  # fail if another publisher won the name


def status(root):
    from nanochat.training_ops.resource_budget import read_budget
    result = {}
    if (root / "training_status.json").exists():
        result["attempt"] = _read(root / "training_status.json")
    if (root / "training_budget.json").exists():
        result["budget"] = read_budget(root / "training_budget.json")
        forecast = result["budget"]["forecast"]
        if forecast["remaining_steps"] is None and (root / "preflight.json").is_file():
            estimate = _read(root / "preflight.json").get("cycle_estimate", {})
            if "planned_updates_floor" in estimate:
                steps = max(0, estimate["planned_updates_floor"] - result["budget"]["state"]["used"]["steps"])
                seconds = forecast["observed_step_seconds"].get("p50", forecast["expected_step_seconds"])
                result["cycle_projection"] = dict(remaining_updates_floor=steps,
                                                  estimated_seconds=steps*seconds + forecast["reserve_seconds"],
                                                  basis="minimum scheduled updates less charged steps")
    failures = [p for p in (root / "failures").glob("*.json") if p.is_file() and not p.is_symlink()]
    if failures:
        result["last_worker_failure"] = _read(max(failures, key=lambda p: p.stat().st_mtime_ns))
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
    checkpoints = {}
    for family in set(CHECKPOINT_FAMILIES.values()):
        for folder in (root / family).glob("*"):
            if folder.is_symlink() or not folder.is_dir():
                continue
            candidates = [(int(p.stem[5:]), p) for p in folder.glob("meta_*.json")
                          if p.stem[5:].isdigit() and not p.is_symlink()]
            if candidates:
                step, path = max(candidates)
                meta = _read(path)
                checkpoints[str(folder)] = dict(step=step, metadata=str(path), checkpoint_id=meta["checkpoint_id"],
                                                kind=meta.get("checkpoint_kind"), integrity="NOT VERIFIED")
    if checkpoints:
        result["latest_published"] = checkpoints
    events = {}
    for path in root.rglob("events.jsonl"):
        if path.parent.parent.parent.name != "run_records":
            continue
        with path.open("rb") as stream:
            latest = {}
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                row = parse_training_row(line)
                if row["event"] in {"update", "health", "health_validation", "finished", "checkpoint"}:
                    latest[row["event"]] = row
            events[str(path)] = latest
    if not events and not result:
        raise ValueError("No run records or budget ledger")
    result["latest_events"] = events
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("freeze", "coverage", "adapt"):
        sub = commands.add_parser(action)
        sub.add_argument("file", type=Path)
        sub.add_argument("--tokenizer-dir", required=True, type=Path)
        if action == "freeze":
            sub.add_argument("--max-seq-len", required=True, type=int)
            sub.add_argument("--prepare-supplement", nargs=2, metavar=("SOURCE_ID", "ZH_CONFIG"),
                             help="Explicitly materialize an approved specialist source before freezing")
        if action == "coverage":
            sub.add_argument("--checkpoint", type=Path)
        else:
            sub.add_argument("output", type=Path)
        if action == "adapt":
            sub.add_argument("--observation", required=True, type=Path)
            sub.add_argument("--policy", required=True, type=Path)
    for action in ("index", "list", "compare", "lineage", "archive", "export"):
        sub = commands.add_parser(action)
        sub.add_argument("index", type=Path)
        if action == "index":
            sub.add_argument("roots", type=Path, nargs="+")
        elif action == "archive":
            sub.add_argument("run_id")
            sub.add_argument("--restore", action="store_true")
        elif action == "lineage":
            sub.add_argument("checkpoint_id")
        else:
            sub.add_argument("--run-id", nargs="+", default=[])
            sub.add_argument("--stage")
            sub.add_argument("--status")
            sub.add_argument("--archived", action="store_true")
            sub.add_argument("--export", type=Path, required=action == "export")
    commands.add_parser("status").add_argument("root", type=Path)
    external = commands.add_parser("import-eval")
    external.add_argument("root", type=Path)
    external.add_argument("file", type=Path)
    external.add_argument("--checkpoint", type=Path, required=True)
    external.add_argument("--sha256", required=True)
    report = commands.add_parser("report")
    report.add_argument("root", type=Path)
    report.add_argument("output", type=Path)
    report.add_argument("--comparison", type=Path)
    args = parser.parse_args(argv)
    if args.command in ("freeze", "coverage", "adapt"):
        result = recipe(args)
    elif args.command == "import-eval":
        from nanochat.training_ops.evaluation import import_evaluation
        path, result = import_evaluation(args.root, args.file, args.sha256, args.checkpoint)
        publish(path, result)
        result = dict(output=str(path), checkpoint_id=result["checkpoint_id"], task_id=result["task_id"])
    elif args.command == "index":
        result = {str(root): experiments.catalog(args.index, root) for root in args.roots}
    elif args.command == "lineage":
        result = experiments.lineage(args.index, args.checkpoint_id)
    elif args.command == "archive":
        experiments.archive(args.index, args.run_id, not args.restore)
        result = dict(run_id=args.run_id, archived=not args.restore)
    elif args.command in ("list", "compare", "export"):
        result = experiments.query(args.index, run_ids=args.run_id, stage=args.stage,
                                   status=args.status, archived=args.archived)
        if args.command == "compare":
            from nanochat.training_ops.comparison import compare
            result = compare(result)
        if args.command == "export":
            from nanochat.training_ops.registry_export import export_table
            export_table(result, args.export)
            result = dict(rows=len(result), output=str(args.export))
        elif args.export:
            publish(args.export, result)
    elif args.command == "report":
        from nanochat.training_ops.report import build_report
        data = build_report(args.root, args.output, comparison=_read(args.comparison) if args.comparison else None)
        result = dict(output=str(args.output), status=data["status"], warnings=data.get("warnings"),
                      missing_sections=data.get("missing_sections"))
    else:
        result = status(args.root)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError, TypeError, OverflowError) as exc:
        print(json.dumps(dict(status="BLOCKED", error=str(exc)), ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from exc
