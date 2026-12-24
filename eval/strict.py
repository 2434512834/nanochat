"""Development-only selection and separate single-checkpoint holdout reporting."""
import argparse
import hashlib
import json
import re
import secrets
from pathlib import Path

from filelock import FileLock

from .capabilities import CATALOG, LOWER, decide, digest, number

REQUIRED = {name for group in CATALOG.values() for name in group} - {"agent"} | {"terminal_bench"}


def validate_policy(policy):
    metrics = policy["metrics"]
    if set(metrics) != REQUIRED:
        raise ValueError("Strict evaluation requires the full benchmark matrix")
    for name, rule in metrics.items():
        lower = name in LOWER
        if (not isinstance(rule["protocol"], str) or not rule["protocol"].strip()
                or type(rule["min_samples"]) is not int or rule["min_samples"] < 2
                or not number(rule["ceiling" if lower else "floor"], float("inf") if lower else 1)
                or number(rule["max_regression"]) > .05):
            raise ValueError(f"Invalid strict threshold for {name}")
    return metrics


def read(path):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate report field")
        return dict(pairs)
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def hashes(values):
    if not isinstance(values, list) or not values or not all(
            isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in values):
        raise ValueError("Expected nonempty SHA-256 sample inventory")
    return set(values)


def training_hashes(stages, cases, repair, continual):
    """Include validation, replay and repair, since all can affect model selection."""
    from nanochat.training_routes.admission import parse_training_row, questions
    from nanochat.training_routes.pipeline_audit import stage_sources
    paths = {Path(path) for stage in stages for _, path, _ in stage_sources(stage)}
    if repair:
        paths.update(Path(repair[key]) for key in ("train", "validation", "dev"))
    if continual:
        from nanochat.training_routes.continual import files
        paths.update(path for cfg in continual for _, _, path in files(cfg))
    used = {key.hex() for case in cases for key in questions(case["messages"])}
    for path in paths:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                if line.strip():
                    row = parse_training_row(line)
                    value = row.get("messages") or row.get("prompt") or row.get("text")
                    used.update(k.hex() for k in questions(value))
    return sorted(used)


def inventory_keys(paths):
    from nanochat.training_routes.admission import parse_training_row, questions
    import pyarrow.parquet as pq

    def records(path):
        if path.suffix == ".jsonl":
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    if line.strip():
                        yield parse_training_row(line)
        else:
            with pq.ParquetFile(path) as file:
                cols = [k for k in ("text", "messages", "prompt", "turns") if k in file.schema_arrow.names]
                if not cols:
                    raise ValueError(f"No text or prompt columns in {path}")
                for batch in file.iter_batches(batch_size=256, columns=cols):
                    yield from batch.to_pylist()

    for source in paths:
        files = sorted(source.rglob("*.parquet")) if source.is_dir() else [source]
        if not files:
            raise ValueError(f"No Parquet shards in {source}")
        for path in files:
            for row in records(path):
                values = [row[k] for k in ("messages","prompt","text") if row.get(k)]
                if row.get("turns"):
                    values.extend(row["turns"][::2])
                if not values:
                    raise ValueError(f"Empty training sample in {path}")
                for value in values:
                    for key in questions(value):
                        yield key.hex()


def check_inventory(path, *, samples=()):
    # Stream pretraining fingerprints without loading the entire corpus into RAM.
    fingerprint = hashlib.sha256()
    with path.open("rb") as source:
        for line in source:
            fingerprint.update(line)
            value = line.strip().decode("ascii")
            if not re.fullmatch("[a-f0-9]{64}", value):
                raise ValueError("Expected one training SHA-256 per line")
            if value in samples:
                raise ValueError("Evaluation samples overlap training inventory")
        if not source.tell():
            raise ValueError("Empty training inventory")
    return fingerprint.hexdigest()


def check_split(root, pool, inventory, samples, *, final):
    """Compare across splits, allowing shared corpora between metrics in one split."""
    fingerprint = check_inventory(inventory, samples=samples)
    if final:
        if fingerprint != pool["inventory_digest"]:
            raise ValueError("Training inventory changed after selection")
        if "exclusions_digest" not in pool:
            raise ValueError("Legacy selection lacks frozen development sample hashes")
        excluded = read(root / "selection_exclusions.json")
        if digest(excluded) != pool["exclusions_digest"]:
            raise ValueError("Evaluation exclusions changed after selection")
        if not samples.isdisjoint(hashes(excluded)):
            raise ValueError("Final samples overlap training probes or development samples")
    else:
        if "inventory_digest" in pool and fingerprint != pool["inventory_digest"]:
            raise ValueError("Training inventory changed before selection")
        probes = pool.get("training_probes")
        if not isinstance(probes, list):
            raise ValueError("Missing training probe list")
        if probes and not samples.isdisjoint(hashes(probes)):
            raise ValueError("Development samples overlap training probes")
    return fingerprint


def report_samples(report):
    return {key for row in report["results"].values() for key in row["sample_hashes"]}


def inspect_report(report, metrics, uid, split, previous=None):
    if report["split"] != split or report["checkpoint_id"] != uid or set(report["results"]) != set(metrics):
        raise ValueError("Wrong split, checkpoint or incomplete matrix")
    readings = {}
    for name, cfg in metrics.items():
        row = report["results"][name]
        ids = hashes(row["sample_hashes"])
        if len(ids) != len(row["sample_hashes"]) or len(ids) != row["total"]:
            raise ValueError(f"Duplicate or missing samples in {name}")
        hashes([row["dataset_sha256"]])
        if row["protocol"] != cfg["protocol"]:
            raise ValueError(f"Unexpected protocol for {name}")
        if name in LOWER and row["score"] == 0:
            raise ValueError(f"Zero loss measurement in {name}")
        readings[name] = dict(score=row["score"], total=row["total"],
                              protocol=digest([cfg["protocol"], row["dataset_sha256"], sorted(ids)]))
    if split == "final":
        # The holdout has no thresholds, regression history or promotion decision.
        for name, row in readings.items():
            number(row["score"], float("inf") if name in LOWER else 1)
            if type(row["total"]) is not int or row["total"] < metrics[name]["min_samples"]:
                raise ValueError(f"Insufficient final samples for {name}")
        return dict(results=readings)
    return decide(metrics, readings, previous)


def verify(entry):
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint
    meta = _verify_candidate_checkpoint(Path(entry["dir"]), entry["step"], purpose="model")
    if meta["checkpoint_id"] != entry["checkpoint_id"]:
        raise ValueError("Checkpoint changed since training")


def publish(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def select(root, reports, inventory):
    if (root/"selection.json").exists() or (root/"final.json").exists():
        raise ValueError("Selection already frozen")
    pool = read(root/"training_candidates.json")
    metrics = validate_policy(pool["policy"])
    previous, best, best_score = None, None, -1
    decisions = []
    protocol = None
    samples = set()
    for entry in pool["candidates"]:
        uid = entry["checkpoint_id"]
        if not re.fullmatch("[a-zA-Z0-9_-]+", uid):
            raise ValueError("Invalid checkpoint ID")
        verify(entry)
        report = read(reports/(uid+".json"))
        result = inspect_report(report, metrics, uid, "dev", previous)
        samples.update(report_samples(report))
        binding = {k:v["protocol"] for k,v in result["results"].items()}
        if protocol is not None and binding != protocol:
            raise ValueError("Development samples changed between candidates")
        protocol = binding
        decisions.append(dict(checkpoint_id=uid, **result))
        if result["passed"]:
            previous = result
            if result["composite"] > best_score:
                best, best_score = entry, result["composite"]
    inventory_digest = check_split(root, pool, inventory, samples, final=False)
    publish(root/"development.json", decisions)
    if best is None:
        raise ValueError("No checkpoint passed all development gates")
    excluded = sorted(samples.union(pool["training_probes"]))
    publish(root/"selection_exclusions.json", excluded)
    frozen = dict(selected=best, policy=pool["policy"], selection_id=secrets.token_hex(16),
                  exclusions_digest=digest(excluded),
                  inventory=str(inventory.resolve()), inventory_digest=inventory_digest,
                  development_digest=digest(decisions))
    publish(root/"selection.json", frozen)
    return dict(selected=best, selection_id=frozen["selection_id"])


def final(root, path):
    # No candidate list, baseline, gate callback or training entry point here.
    if (root/"final.json").exists():
        raise ValueError("Final report already recorded")
    frozen = read(root/"selection.json")
    decisions = read(root/"development.json")
    if digest(decisions) != frozen["development_digest"]:
        raise ValueError("Development decisions changed after selection")
    entry = frozen["selected"]
    winner = max((d for d in decisions if d["passed"]), key=lambda d:d["composite"])
    if winner["checkpoint_id"] != entry["checkpoint_id"]:
        raise ValueError("Frozen selection differs from development winner")
    verify(entry)
    report = read(path)
    if report["selection_id"] != frozen["selection_id"]:
        raise ValueError("Final evaluation must reference the frozen selection")
    metrics = validate_policy(frozen["policy"])
    result = inspect_report(report, metrics, entry["checkpoint_id"], "final")
    check_split(root, frozen, Path(frozen["inventory"]), report_samples(report), final=True)
    summary = dict(checkpoint_id=entry["checkpoint_id"], selection_id=frozen["selection_id"],
                   split="final", evidence=digest(report),
                   results={k:dict(score=r["score"], total=r["total"], protocol=r["protocol"])
                            for k,r in result["results"].items()})
    publish(root/"final.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    inventory = commands.add_parser("inventory")
    inventory.add_argument("inputs", nargs="+", type=Path)
    dev = commands.add_parser("select")
    dev.add_argument("reports", type=Path)
    dev.add_argument("inventory", type=Path)
    commands.add_parser("final").add_argument("report", type=Path)
    args = parser.parse_args()
    if args.action == "inventory":
        args.root.mkdir(parents=True, exist_ok=True)
        path = args.root/"training.sha256"
        with FileLock(str(args.root/".cycle.lock"), timeout=0):
            if path.exists() or (args.root/"selection.json").exists():
                parser.error("Use an unfrozen run without a training inventory")
            tmp = path.with_suffix(".pending")
            with tmp.open("w", encoding="ascii") as stream:
                for key in inventory_keys(args.inputs):
                    print(key, file=stream)
                if not stream.tell():
                    parser.error("Empty inventory")
            tmp.replace(path)
        return
    with FileLock(str(args.root/".cycle.lock"), timeout=0):
        result = (select(args.root, args.reports, args.inventory) if args.action == "select"
                  else final(args.root, args.report))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
