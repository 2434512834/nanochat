"""Development-only selection and separate single-checkpoint holdout reporting."""
import argparse
import hashlib
import json
import re
import secrets
from pathlib import Path

from filelock import FileLock

from data.session_identity import SESSION_VERSION, compact_hash
from .capabilities import CATALOG, LOWER, decide, digest, number
from .training_text import training_texts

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


def session_binding(pool):
    if "session_isolation" not in pool:
        return {}
    if pool["session_isolation"] != SESSION_VERSION:
        raise ValueError("Unsupported session isolation version")
    return {"session_isolation": SESSION_VERSION}


def _row_keys(row, *, session_isolation=False):
    from nanochat.training_routes.admission import prompt_key
    for text in training_texts(row):
        yield prompt_key(text).hex()
        if session_isolation:
            yield compact_hash(text)


def _jsonl_keys(path, *, session_isolation=False):
    from nanochat.training_routes.admission import parse_training_row
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            if raw.strip():
                try:
                    yield from _row_keys(parse_training_row(raw.decode("utf8")), session_isolation=session_isolation)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc


def training_hashes(stages, cases, repair, continual, *, session_isolation=False):
    """Include validation, replay and repair, since all can affect model selection."""
    from nanochat.training_routes.admission import questions
    from nanochat.training_routes.pipeline_audit import stage_sources
    paths = {Path(path) for stage in stages for _, path, _ in stage_sources(stage)}
    if repair:
        paths.update(Path(repair[key]) for key in ("train", "validation", "dev"))
    if continual:
        from nanochat.training_routes.continual import files
        paths.update(path for cfg in continual for _, _, path in files(cfg))
    used = set()
    for case in cases:
        used.update(key.hex() for key in questions(case["messages"]))
        if session_isolation:
            used.update(questions(case["messages"], key=compact_hash))
    for path in paths:
        used.update(_jsonl_keys(path, session_isolation=session_isolation))
    return sorted(used)


def inventory_keys(paths, *, session_isolation=False):
    import pyarrow.parquet as pq

    for source in paths:
        files = sorted(source.rglob("*.parquet")) if source.is_dir() else [source]
        if not files:
            raise ValueError(f"No Parquet shards in {source}")
        for path in files:
            if path.suffix == ".jsonl":
                yield from _jsonl_keys(path, session_isolation=session_isolation)
                continue
            with pq.ParquetFile(path) as file:
                cols = [k for k in ("text", "messages", "prompt", "turns") if k in file.schema_arrow.names]
                if not cols:
                    raise ValueError(f"No text or prompt columns in {path}")
                number = 0
                for batch in file.iter_batches(batch_size=256, columns=cols):
                    for row in batch.to_pylist():
                        number += 1
                        try:
                            yield from _row_keys(row, session_isolation=session_isolation)
                        except ValueError as exc:
                            raise ValueError(f"{path}:{number}: {exc}") from exc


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
    binding = session_binding(pool)
    fingerprint = check_inventory(inventory, samples=samples)
    if final:
        if fingerprint != pool["inventory_digest"]:
            raise ValueError("Training inventory changed after selection")
        if "exclusions_digest" not in pool:
            raise ValueError("Legacy selection lacks frozen development sample hashes")
        excluded = read(root / "selection_exclusions.json")
        if digest(excluded) != pool["exclusions_digest"]:
            raise ValueError("Evaluation exclusions changed after selection")
        if binding:
            if not isinstance(excluded, dict) or session_binding(excluded) != binding:
                raise ValueError("Frozen session isolation mismatch")
            excluded = excluded["hashes"]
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


def session_fields(name, path, kind, sha, ids):
    """Recompute both per-question keys from the same pinned bytes, including on import."""
    from nanochat.training_routes.admission import parse_training_row, prompt_key, questions
    from .strict_run import question

    path = Path(path).resolve()
    if not path.is_file() or kind not in ("raw", "language", "runner", "fixed"):
        raise ValueError(f"Missing session source for {name}")
    if kind != "raw" and (kind == "language") != (name in LOWER):
        raise ValueError(f"Wrong session source type for {name}")
    fingerprint = hashlib.sha256()
    compact = []
    with path.open("rb") as stream:
        for line in stream:
            fingerprint.update(line)
            if not line.strip() and kind in ("language", "fixed"):
                continue
            row = parse_training_row(line.decode("utf8"))
            if kind == "raw":
                text = question(name, row)
            elif kind == "language":
                text = row.get("text")
            else:
                field = "messages" if kind == "fixed" else "prompt"
                texts = list(questions(row.get(field), key=lambda value: value))
                if len(texts) != 1:
                    raise ValueError(f"Expected one canonical prompt for {name}")
                text = texts[0]
            if len(compact) >= len(ids) or prompt_key(text).hex() != ids[len(compact)]:
                raise ValueError(f"Session source prompt mismatch for {name}")
            compact.append(compact_hash(text))
    if fingerprint.hexdigest() != sha or len(compact) != len(ids) or len(set(compact)) != len(ids):
        raise ValueError(f"Changed, duplicate or incomplete session source for {name}")
    return dict(compact_hashes=compact, session_source=dict(kind=kind, path=str(path)))


def report_samples(report):
    fields = ("sample_hashes", "compact_hashes") if session_binding(report) else ("sample_hashes",)
    return {key for row in report["results"].values() for field in fields for key in row[field]}


def inspect_report(report, metrics, uid, split, previous=None, *, session_isolation=None):
    if session_binding(report).get("session_isolation") != session_isolation:
        raise ValueError("Missing or inconsistent report session isolation")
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
        protocol = [cfg["protocol"], row["dataset_sha256"], sorted(ids)]
        if session_isolation:
            source = row.get("session_source")
            if (not isinstance(source, dict) or not isinstance(source.get("path"), str)
                    or not Path(source["path"]).is_absolute()
                    or len(hashes(row.get("compact_hashes"))) != len(ids)):
                raise ValueError(f"Missing or incomplete session evidence for {name}")
            fields = session_fields(name, source["path"], source.get("kind"),
                                    row["dataset_sha256"], row["sample_hashes"])
            if row["compact_hashes"] != fields["compact_hashes"]:
                raise ValueError(f"Incorrect compact hashes for {name}")
            protocol.extend([session_isolation, source["kind"],
                             sorted(zip(row["sample_hashes"], row["compact_hashes"], strict=True))])
        readings[name] = dict(score=row["score"], total=row["total"], protocol=digest(protocol))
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
    return meta.get("tokenizer", {}).get("sha256")


def publish(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def select(root, reports, inventory):
    from . import strict_evidence
    if (root/"selection.json").exists() or (root/"final.json").exists():
        raise ValueError("Selection already frozen")
    pool = read(root/"training_candidates.json")
    binding_fields = session_binding(pool)
    metrics = validate_policy(pool["policy"])
    previous, best, best_score = None, None, -1
    decisions = []
    protocol = None
    receipt_protocols = None
    samples = set()
    for entry in pool["candidates"]:
        uid = entry["checkpoint_id"]
        if not re.fullmatch("[a-zA-Z0-9_-]+", uid):
            raise ValueError("Invalid checkpoint ID")
        tokenizer = verify(entry)
        report = read(reports/(uid+".json"))
        result = inspect_report(report, metrics, uid, "dev", previous, **binding_fields)
        raw = report.get("receipt_schema") == strict_evidence.SCHEMA
        archives = list((reports/uid).glob("*.receipts.json"))
        if (raw != bool(archives) or ("receipt_schema" in report and not raw)
                or raw != any("receipt_protocol" in row for row in report["results"].values())):
            raise ValueError("Missing raw evidence or inconsistent development mode")
        current = strict_evidence.verify_archives(reports/uid, report, tokenizer) if raw else {}
        if receipt_protocols is not None and current != receipt_protocols:
            raise ValueError("External evaluation mode or sampling changed across candidates")
        receipt_protocols = current
        if raw:
            result["raw_evidence_digest"] = digest(report)
            result["receipt_protocols"] = current
        samples.update(report_samples(report))
        binding = {k:v["protocol"] for k,v in result["results"].items()}
        if protocol is not None and binding != protocol:
            raise ValueError("Development samples changed between candidates")
        protocol = binding
        decisions.append(dict(checkpoint_id=uid, **result, **binding_fields))
        if result["passed"]:
            previous = result
            if result["composite"] > best_score:
                best, best_score = entry, result["composite"]
    inventory_digest = check_split(root, pool, inventory, samples, final=False)
    publish(root/"development.json", decisions)
    if best is None:
        raise ValueError("No checkpoint passed all development gates")
    excluded = sorted(samples.union(pool["training_probes"]))
    if binding_fields:
        excluded = dict(hashes=excluded, **binding_fields)
    publish(root/"selection_exclusions.json", excluded)
    frozen = dict(selected=best, policy=pool["policy"], selection_id=secrets.token_hex(16),
                  exclusions_digest=digest(excluded),
                  inventory=str(inventory.resolve()), inventory_digest=inventory_digest,
                  development_digest=digest(decisions), **binding_fields)
    if receipt_protocols:
        frozen["receipt_protocols"] = receipt_protocols
    publish(root/"selection.json", frozen)
    return dict(selected=best, selection_id=frozen["selection_id"])


def final(root, path, *, receipts=None):
    from . import strict_evidence
    # No candidate list, baseline, gate callback or training entry point here.
    if (root/"final.json").exists():
        raise ValueError("Final report already recorded")
    frozen = read(root/"selection.json")
    binding_fields = session_binding(frozen)
    decisions = read(root/"development.json")
    if digest(decisions) != frozen["development_digest"]:
        raise ValueError("Development decisions changed after selection")
    entry = frozen["selected"]
    winner = max((d for d in decisions if d["passed"]), key=lambda d:d["composite"])
    if (winner["checkpoint_id"] != entry["checkpoint_id"]
            or session_binding(winner) != binding_fields
            or winner.get("receipt_protocols") != frozen.get("receipt_protocols")):
        raise ValueError("Frozen selection differs from development winner")
    verify(entry)
    report = read(path)
    raw = "receipt_protocols" in frozen
    if raw != ("receipt_schema" in report) or (raw and (
            report.get("receipt_schema") != strict_evidence.SCHEMA or
            not receipts or set(receipts) != set(frozen["receipt_protocols"]))):
        raise ValueError("Final evidence differs from the frozen evaluation protocol")
    if raw:
        for name, protocol in frozen["receipt_protocols"].items():
            row, record = report["results"][name], receipts[name]
            if (row["receipt_protocol"] != protocol or strict_evidence.protocol_id(record) != protocol
                    or row["receipt_sha256"] != record["receipt_sha256"] or row["score"] != record["score"]):
                raise ValueError("Final result differs from verified receipts")
    if report["selection_id"] != frozen["selection_id"]:
        raise ValueError("Final evaluation must reference the frozen selection")
    metrics = validate_policy(frozen["policy"])
    result = inspect_report(report, metrics, entry["checkpoint_id"], "final", **binding_fields)
    check_split(root, frozen, Path(frozen["inventory"]), report_samples(report), final=True)
    summary = dict(checkpoint_id=entry["checkpoint_id"], selection_id=frozen["selection_id"],
                   split="final", evidence=digest(report), **binding_fields,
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
                pool = args.root/"training_candidates.json"
                enabled = pool.exists() and bool(session_binding(read(pool)))
                for key in inventory_keys(args.inputs, session_isolation=enabled):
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
