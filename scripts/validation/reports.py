"""Report identity, atomic publication and conservative run comparisons."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import tempfile

from nanochat.training_routes.admission import parse_training_row

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "configs/validation/profiles.json"
STATUSES = {"PASS", "FAIL", "SKIP", "PARTIAL", "NOT VERIFIED", "BLOCKED", "PENDING INTEGRATION"}
SCHEMA = "validation-v1"


def read(path):
    return parse_training_row(Path(path).read_bytes())


def encode(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stage:
        try:
            stage.write(content.encode("utf-8"))
            stage.flush()
            os.fsync(stage.fileno())
            os.replace(stage.name, path)
        finally:
            Path(stage.name).unlink(missing_ok=True)


def save(path, data):
    atomic(path, encode(data) + "\n")


def source_id():
    # Include uncommitted tests and configuration. Never walk outputs, caches or checkpoints.
    files = [ROOT / "pyproject.toml", ROOT / "uv.lock"]
    for name in ("scripts", "nanochat", "tests", "data", "eval", "tasks", "experiments", "configs", "runs"):
        directory = ROOT / name
        suffixes = {".py", ".sh"}
        if name in {"configs", "runs", "tests", "experiments", "eval"}:
            suffixes.update({".json", ".jsonl", ".yaml", ".yml", ".args", ".patch"})
        files.extend(p for p in directory.rglob("*") if p.suffix in suffixes)
    # Do not hash a user's full parquet corpus here. CLI data inputs are
    # bound separately by runner.inputs.
    files.extend((ROOT / "data").glob("*.json"))
    for folder in ("examples", "continual"):
        files.extend((ROOT / "data" / folder).glob("*.jsonl"))
    files.append(ROOT / "data/zh_skills/catalog.json")
    return digest({str(p.relative_to(ROOT)): sha256(p) for p in files if p.is_file()})


def overall(rows):
    states = {row["status"] for row in rows}
    if not states or not states <= STATUSES:
        raise ValueError("Empty run or unknown result state")
    if len(states) == 1:
        return states.pop()
    for state in ("FAIL", "BLOCKED"):
        if state in states:
            return state
    return "PARTIAL"


def load_report(path):
    data = read(path)
    checksum = data.pop("sha256")
    if checksum != digest(data) or data["schema"] != SCHEMA:
        raise ValueError(f"Invalid validation report {path}")
    rows = data["results"]
    keys = [f"{r['seed']}/{r['module']}" for r in rows]
    if (len(set(keys)) != len(rows) or keys != data["plan"]
            or data["status"] != overall(rows)):
        raise ValueError(f"Invalid or incomplete result inventory in {path}")
    return data


def comparison(report, baseline):
    before = {(r["module"], r["seed"]): r for r in baseline["results"]}
    changes = []
    for row in report["results"]:
        old = before.pop((row["module"], row["seed"]), None)
        change = {"module": row["module"], "seed": row["seed"], "now": row["status"],
                  "before": old["status"] if old else None, "delta": {}}
        if old:
            change["same_protocol"] = baseline["protocol"] == report["protocol"]
            change["regressed"] = old["status"] == "PASS" and row["status"] != "PASS"
            if change["same_protocol"]:
                for key, now in row["metrics"].items():
                    prior = old["metrics"].get(key)
                    if type(now) in (int, float) and type(prior) in (int, float):
                        change["delta"][key] = now - prior
        changes.append(change)
    for (module, seed), old in before.items():
        changes.append(dict(module=module, seed=seed, before=old["status"], now=None))
    return changes


def by_seed(rows):
    """Only summarize numeric metrics that exist for every requested seed."""
    groups = {}
    for row in rows:
        groups.setdefault(row["module"], []).append(row)
    summary = {}
    for module, group in groups.items():
        if len(group) < 2:
            continue
        metrics = {}
        if all(row["status"] in {"PASS", "PARTIAL", "FAIL"} for row in group):
            for key in group[0]["metrics"]:
                values = [r["metrics"].get(key) for r in group]
                if all(type(v) in (int, float) for v in values):
                    metrics[key] = dict(mean=statistics.fmean(values), median=statistics.median(values),
                                        std=statistics.pstdev(values), min=min(values), max=max(values))
        summary[module] = dict(seeds=[r["seed"] for r in group], status=overall(group), metrics=metrics)
    return summary


def publish(directory, report, baseline=None):
    rows = report["results"]
    report["status"] = overall(rows)
    report["by_seed"] = by_seed(rows)
    if baseline:
        report["comparison"] = comparison(report, baseline)
    header = ("module", "seed", "status", "seconds", "cpu_seconds", "max_rss_bytes", "peak_cuda_bytes",
              "reason", "attempt")
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow((*header, "metrics"))
    md = [f"# Validation · {report['status']}", "", f"Source `{report['source']}`", "",
          "| Module | Seed | Result | Seconds | CPU seconds | RSS bytes | CUDA bytes | Reason | Evidence |",
          "|---|---:|---|---:|---:|---:|---:|---|---|"]
    for row in rows:
        values = [str(row.get(k) if row.get(k) is not None else "") for k in header]
        writer.writerow([("'" + s if s.startswith(("=", "+", "-", "@")) else s) for s in values]
                        + [encode(row["metrics"])])
        md.append("| " + " | ".join(s.replace("|", r"\|").replace("\n", " ") for s in values) + " |")
    if report.get("comparison"):
        md.extend(["", "## Comparison", "", "```json", encode(report["comparison"]), "```"])
    save_rows = [encode(row) for row in rows if row["status"] != "PASS"]
    atomic(directory / "failures.jsonl", "".join(line + "\n" for line in save_rows))
    atomic(directory / "results.csv", stream.getvalue())
    atomic(directory / "summary.md", "\n".join(md) + "\n")
    save(directory / "report.json", {**report, "sha256": digest(report)})
