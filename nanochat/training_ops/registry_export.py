"""Portable projections of the existing experiment catalog. No new database."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from nanochat.local_recipe import digest
from nanochat.training_ops.report import _csv, _safe


def project(record):
    row = _safe(record)
    config = row.get("configuration") or {}
    metrics = row.get("metrics") or {}
    params = row.get("hyperparameters") or {}
    data = row.get("dataset_version")
    if isinstance(data, dict):
        # Digest the identity manifest, not a pathname or dataset nickname.
        dataset_digest = digest(data) if data else None
    elif isinstance(data, str) and len(data) == 64 and all(c in "0123456789abcdef" for c in data):
        dataset_digest = data
    else:
        dataset_digest = None
    result = {key: row.get(key) for key in (
        "run_id", "attempt_id", "status", "git_commit", "branch", "dirty_state", "working_tree_changes",
        "start_time", "end_time", "supervised_tokens", "checkpoint_id", "fixture")}
    result.update(
        experiment_name=config.get("experiment_name") or row.get("experiment_id"),
        working_tree_digest=row.get("source_fingerprint"),
        config_sha256=digest([config, params]) if config or params else None,
        dataset_sha256=dataset_digest, tokenizer_sha256=row.get("tokenizer_version"),
        model_config=row.get("model_config") or config.get("model_config"),
        model_parameters=config.get("model_parameters"), device=row.get("hardware") or config.get("device_type"),
        precision=config.get("compute_dtype"), attention_backend=config.get("attention_backend"),
        optimizer="muon+adamw" if row.get("stage") in ("base", "sft", "rl") else None,
        learning_rate=row.get("learning_rate"), batch_size=config.get("total_batch_size"),
        sequence_length=config.get("max_seq_len"), seed=row.get("random_seed"), training_stage=row.get("stage"),
        parent_checkpoint=row.get("parent_checkpoint_id") or (row.get("source_checkpoint") or {}).get("checkpoint_id"),
        training_tokens=row.get("input_tokens"), peak_memory=metrics.get("peak_memory_bytes"),
        throughput=metrics.get("input_tokens_per_second"), final_metrics=metrics,
        failure_reason=row.get("failure_reason") or row.get("error_summary"), sampling=row.get("sampling"))
    return result


def export_table(records, path):
    rows = [project(row) for row in records]
    path = Path(path)
    if not rows or path.suffix not in {".json", ".jsonl", ".csv", ".md"}:
        raise ValueError("Export requires records and a .json, .jsonl, .csv or .md destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    def dump(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    def cell(value):
        return value if isinstance(value, str) else dump(value)
    with TemporaryDirectory(dir=path.parent) as work:
        pending = Path(work) / "export"
        with pending.open("x", encoding="utf-8", newline="") as out:
            if path.suffix == ".json":
                out.write(dump(rows) + "\n")
            elif path.suffix == ".jsonl":
                out.writelines(dump(row) + "\n" for row in rows)
            elif path.suffix == ".csv":
                writer = csv.writer(out)
                writer.writerow(rows[0])
                for row in rows:
                    writer.writerow(_csv(cell(v)) for v in row.values())
            else:
                from html import escape
                out.write("# 训练实验记录\n")
                for i, row in enumerate(rows, 1):
                    out.write(f"\n## {i}\n\n| 字段 | 值 |\n|---|---|\n")
                    for k, v in row.items():
                        value = escape(cell(v)).replace("|", "&#124;").replace("\n", "<br>").replace("\r", "")
                        out.write(f"| {k} | {value} |\n")
            out.flush()
            os.fsync(out.fileno())
        os.link(pending, path)
