"""Join recorded arithmetic evaluations into checkpoint and small-sample receipts."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

if __package__:
    from .arithmetic_acceptance import TARGETS
else:
    from arithmetic_acceptance import TARGETS
from eval.fixed_scoring import sha256_file
from nanochat.run_identity import _write_json_atomic


PRIMARY_STAGES = ("initial", "base", "cpt", "sft")
SMALL = re.compile(r"small-n(1|5|10|20)-seed([0-9]+)")
HELDOUT_SPLITS = {"test", "small_test"}


def load_records(path, expected_sha256):
    if not isinstance(expected_sha256, str) or sha256_file(path) != expected_sha256:
        raise ValueError(f"Prediction SHA256 differs for {path}")
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def load_evaluation(directory):
    summary = json.loads((directory / "summary.json").read_bytes())
    direct = load_records(directory / "predictions.jsonl", summary.get("predictions_sha256"))
    ids = {row["id"] for row in direct}
    if len(ids) != len(direct) or len(direct) != summary["all"]["count"]:
        raise ValueError(f"Invalid recorded case count for {directory}")
    chain = {}
    if summary.get("chain_status") == "completed":
        rows = load_records(directory / "chain_predictions.jsonl", summary.get("chain_predictions_sha256"))
        chain = {row["id"]: row for row in rows}
        if len(chain) != len(rows) or chain.keys() != ids:
            raise ValueError(f"Chain and direct cases differ for {directory}")
    return summary, direct, chain


def stage_status(summary, field="status"):
    if summary["split"] != "test" or not summary.get("full_suite"):
        return "PARTIAL"
    statuses = [summary["by_kind"].get(kind, {}).get(field, "NOT RUN") for kind in TARGETS]
    if all(status == "PASS" for status in statuses):
        return "PASS"
    return "PARTIAL" if "PASS" in statuses or "PARTIAL" in statuses or "NOT RUN" in statuses else "FAIL"


def _small_training_from_receipts(run_dir):
    native_pointer = run_dir / "native-input-dir.txt"
    if not native_pointer.is_file():
        return {}
    native = Path(native_pointer.read_text(encoding="utf-8").strip())
    stages = {}
    for directory in sorted((native / "small").glob("small-n*-seed*")):
        identity = SMALL.fullmatch(directory.name)
        if identity is None:
            continue
        checkpoints = sorted((directory / "base_checkpoints" / "arithmetic-small").glob("meta_*.json"))
        database = directory / "exposure" / "exposures_rank0.sqlite3"
        if not checkpoints or not database.is_file():
            continue
        metadata = json.loads(checkpoints[-1].read_bytes())
        step = int(checkpoints[-1].stem.removeprefix("meta_"))
        n, seed = map(int, identity.groups())
        receipt_file = native / "metrics" / f"{directory.name}.jsonl"
        records = [json.loads(line) for line in receipt_file.read_text(encoding="utf-8").splitlines()]
        end = next((row for row in reversed(records) if row["event"] == "process_end"), {})
        with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as connection:
            committed, documents = connection.execute(
                "SELECT COUNT(*), SUM(documents) FROM committed_steps WHERE step <= ?", (step,),
            ).fetchone()
            rows = connection.execute("""
                SELECT sample_id, COUNT(*), SUM(input_tokens), SUM(supervised_tokens)
                FROM exposures WHERE step <= ? GROUP BY sample_id ORDER BY sample_id
            """, (step,)).fetchall()
            fragments, starts = connection.execute("""
                SELECT COUNT(f.step), SUM(s.documents - f.continuations)
                FROM committed_steps s LEFT JOIN fragment_counts f ON f.step = s.step WHERE s.step <= ?
            """, (step,)).fetchone()
        observed = sum(row[1] for row in rows)
        if committed != step or observed != documents or len(rows) > n:
            raise ValueError(f"Packed exposure receipts disagree for {directory.name}")
        stages[directory.name] = {
            "n": n, "seed": seed, "initialization": "random",
            "optimizer_steps": committed, "unique_train_examples": len(rows),
            "committed_document_windows": observed,
            "committed_document_starts": starts if fragments == committed else None,
            "repeated_document_starts": starts - len(rows) if fragments == committed else None,
            "supervised_tokens": sum(row[3] for row in rows), "train_seconds": end.get("elapsed_sec"),
            "checkpoint_id": metadata["checkpoint_id"], "checkpoint_step": step,
            "peak_allocated_bytes": end.get("peak_allocated_bytes"), "peak_reserved_bytes": end.get("peak_reserved_bytes"),
            "source_database": str(database), "source_database_sha256": sha256_file(database),
            "update_receipt": str(receipt_file), "update_receipt_sha256": sha256_file(receipt_file),
            "per_sample": [dict(zip(("sample_id", "document_windows", "input_tokens", "supervised_tokens"), row))
                           for row in rows],
        }
    return stages


def _small_summary(by_stage, training):
    result = []
    for stage in sorted(by_stage.keys() | training.keys()):
        if (identity := SMALL.fullmatch(stage)) is None:
            continue
        count, seed = map(int, identity.groups())
        stage_summaries = by_stage.get(stage, [])
        selected = {entry["split"]: entry for entry in stage_summaries}
        if len(selected) != len(stage_summaries):
            raise ValueError(f"Ambiguous small-sample evidence for {stage}")
        seen = selected.get("seen", {}).get("all")
        heldout = selected.get("small_test", selected.get("test", {})).get("all")
        training_record = training.get(stage)
        if training_record and training_record.get("n", count) != count:
            raise ValueError(f"Training sample count differs for {stage}")
        complete_training = training_record and training_record.get("unique_train_examples") == count
        stats = {
            "stage": stage, "n": count, "seed": seed,
            "status": "PASS" if seen and heldout and complete_training else "PARTIAL" if seen or heldout else "NOT RUN",
            "status_scope": "measurement completeness only",
            "training": training_record,
            "seen": seen, "heldout": heldout,
            "exact_generalization_gap": seen["exact_success"] - heldout["exact_success"] if seen and heldout else None,
            "answer_generalization_gap": (seen["answer_content_correct"] - heldout["answer_content_correct"]
                                          if seen and heldout else None),
            "evaluations": stage_summaries,
        }
        result.append(stats)
    for n in (1, 5, 10, 20):
        if not any(row["n"] == n for row in result):
            result.append({"n": n, "status": "NOT RUN", "reason": "No small-sample evaluation artifact"})
    return sorted(result, key=lambda row: (row["n"], row.get("seed", 0)))


def report(run_dir, *, small_training=None):
    by_stage = defaultdict(list)
    evaluations = run_dir / "evaluation"
    candidates = sorted(evaluations.glob("*/summary.json"))
    test_suite_sha = None
    test_tokenizer = None
    aggregated = []
    for path in candidates:
        summary, direct, chain = load_evaluation(path.parent)
        protocol = summary["protocol"]
        if summary["stage"] in PRIMARY_STAGES and summary["split"] == "test" and summary.get("full_suite"):
            current = protocol["suite_sha256"]
            if test_suite_sha is not None and test_suite_sha != current:
                raise ValueError("Primary checkpoints used different sealed Test suites")
            if test_tokenizer is not None and test_tokenizer != protocol["tokenizer_sha256"]:
                raise ValueError("Primary checkpoints used different tokenizers")
            test_suite_sha, test_tokenizer = current, protocol["tokenizer_sha256"]
        status = stage_status(summary)
        strict_status = stage_status(summary, "strict_status")
        examples = []
        for row in direct:
            if not row["generation"]["exact_success"] and len(examples) < 6:
                examples.append({key: row[key] for key in ("id", "kind", "prompt", "expected", "generation")})
            if summary["split"] in HELDOUT_SPLITS:
                result = {"evaluation_stage": summary["stage"], "evaluation_split": summary["split"],
                          "evaluation_checkpoint_id": protocol["checkpoint_id"],
                          "evaluation_suite_sha256": protocol["suite_sha256"], **row}
                if row["id"] in chain:
                    result["chain"] = chain[row["id"]]["chain"]
                aggregated.append(result)
        by_stage[summary["stage"]].append({**summary, "status": status, "strict_status": strict_status,
                                          "failure_examples": examples,
                                          "evidence": str(path.relative_to(run_dir))})
    ordered = [*PRIMARY_STAGES, *sorted(set(by_stage) - set(PRIMARY_STAGES))]
    comparison = {stage: by_stage[stage] or [{"status": "NOT RUN"}] for stage in ordered}
    final = [entry for entry in by_stage["sft"] if entry["split"] == "test" and entry.get("full_suite")]
    if len(final) > 1:
        raise ValueError("Ambiguous main-model Test evaluation")
    final_result = final[0]["status"] if final else "NOT RUN"
    final_strict = final[0]["strict_status"] if final else "NOT RUN"
    _write_json_atomic(run_dir / "stage_comparison.json", {
        "final_primary_arithmetic_status": final_result, "final_primary_strict_status": final_strict,
        "formal_test_suite_sha256": test_suite_sha,
        "note": "Numeric qualification uses unique explicit final integers or standalone integers. The strict gate also requires the specified format and native EOS. Chain results remain separate.",
        "stages": comparison,
    })
    training = _small_training_from_receipts(run_dir)
    if small_training:
        for stage, extra in json.loads(small_training.read_bytes()).items():
            training[stage] = {**training.get(stage, {}), **extra}
    _write_json_atomic(run_dir / "small_sample_results.json", {
        "experiments": _small_summary(by_stage, training),
        "note": "Each status reports measurement completeness, whereas the accuracies are the actual generalization results.",
    })
    # Omit an empty prediction artifact when the sealed evaluation never ran.
    if aggregated:
        with (run_dir / "heldout_predictions.jsonl").open("x", encoding="utf-8") as stream:
            for row in aggregated:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"final_primary_arithmetic_status": final_result, "final_primary_strict_status": final_strict,
                      "evaluations": len(candidates),
                      "heldout_prediction_rows": len(aggregated)}, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--small-training", type=Path)
    args = parser.parse_args(argv)
    report(args.run_dir, small_training=args.small_training)


if __name__ == "__main__":
    main()
