"""Offline audit of saved data and model traces. No model imports."""

import argparse
from collections import Counter
from pathlib import Path
import re
from experiments.arithmetic.common.dataset import read_json, read_jsonl, write_audit_report
from experiments.arithmetic.common.pairs import expression_key, history_pairs, operand, pair


PLACES = "ABCDEFGHIJKL"
RAW = re.compile("".join(tag + r"([0-9]):([01])" for tag in PLACES))


def read(path):
    return read_jsonl(path)


def key(terms):
    return expression_key(terms)


def audit(run, previous_train=()):
    train_path = run / "train.jsonl"
    train_paths = (train_path.resolve(),) if train_path.is_file() else ()
    inherited_paths = ()
    provenance_file = run / "evaluation.json"
    evaluation = read_json(provenance_file) if provenance_file.exists() else {}
    provenance = "unverified"
    if evaluation.get("checkpoint"):
        from experiments.arithmetic.common.provenance import resolve

        lineage = resolve(evaluation["checkpoint"], evaluation.get("tokenizer_sha256"))
        if evaluation.get("checkpoint_sha256") != lineage["sha256"]:
            raise ValueError("Evaluation checkpoint fingerprint mismatch")
        if lineage["status"] == "verified":
            from data.parquet.quality import sha256_file

            if train_paths and sha256_file(train_path) != lineage["manifest"]["train_data_sha256"]:
                raise ValueError("Evaluation train records disagree with the checkpoint's frozen history")
            train_paths, inherited_paths = lineage["train"][:1], lineage["train"][1:]
            provenance = "verified"
    verify_tokens = None
    reference_path = run / "val.jsonl"
    if evaluation.get("schema_version") == 2:
        from data.parquet.quality import sha256_file
        from experiments.arithmetic.common.generation import verify_generation_record
        from experiments.arithmetic.common.provenance import validated_artifact
        from experiments.arithmetic.common.tokenizer import load_tokenizer, special_ids

        if sha256_file(reference_path) != evaluation["reference_sha256"]:
            raise ValueError("Sum evaluation reference digest mismatch")
        tokenizer = load_tokenizer(evaluation["tokenizer"], evaluation["tokenizer_sha256"])
        _, eos = special_ids(tokenizer)

        def verify_tokens(event):
            verify_generation_record(tokenizer, eos, event, "raw")

        external = [validated_artifact(record, run) for record in evaluation.get("previous_train", [])]
        previous_train = (*previous_train, *external)
        previous_eval = history_pairs(
            validated_artifact(record, run) for record in evaluation.get("previous_eval", []))[0]
    else:
        previous_eval = set()
    if evaluation.get("data_provenance") == "unverified_external_history" and provenance == "verified":
        provenance = "unverified_external_history"
    historical_paths = tuple(dict.fromkeys([*inherited_paths, *(Path(path).resolve() for path in previous_train)]))
    historical_paths = tuple(path for path in historical_paths if path not in train_paths)
    train, train_count = history_pairs(train_paths)
    historical, historical_count = history_pairs(historical_paths)
    seen = train | historical
    val = read(reference_path)
    results = read_json(run / "results.json")
    if not val or not isinstance(results, list) or len(val) != len(results):
        raise ValueError("Validation reference and prediction counts must match and be nonempty")
    counts, correct = Counter(), Counter()
    failed = skipped = 0
    steps = subtotal_ok = trace_ok = carries = ended_count = legacy = formatted_count = expression_exact = 0
    failure_types = Counter()
    keys = set()
    for r, pred in zip(val, results, strict=True):
        terms = [operand(value) for value in r["terms"]]
        if len(terms) < 2:
            raise ValueError("An audited sum requires at least two terms")
        expression = key(terms)
        if terms != [operand(value) for value in pred["terms"]] or expression in keys or expression in seen:
            raise ValueError("Mismatched, duplicate or overlapping validation terms")
        keys.add(expression)
        n = len(terms)
        counts[n] += 1
        total = int(terms[0])
        predicted_input = total
        trace = pred["trace"]
        input_overflow = any(len(value) > len(PLACES) for value in terms)
        if (not isinstance(trace, list) or len(trace) > n - 1 or (not trace and not input_overflow)
                or (input_overflow and (trace or pred.get("status") != "input_overflow"))
                or any(t["subtotal"] is None for t in trace[:-1])):
            raise ValueError("Invalid prediction trace length or continuation after failure")
        last = trace[-1]["subtotal"] if trace else None
        last = operand(last) if last is not None else None
        output = operand(pred["output"]) if pred["output"] is not None else None
        if ((len(trace) == n - 1 and output != last) or
                (len(trace) < n - 1 and (output is not None or last is not None and
                 (len(operand(last)) <= len(PLACES) or pred.get("status") != "subtotal_overflow")))):
            raise ValueError("Prediction output and trace disagree")
        failed += output is None
        skipped += n - 1 - len(trace)
        exact = len(trace) == n - 1
        failure = "input_overflow" if input_overflow else None
        for j, b in enumerate(map(int, terms[1:])):
            if pair(total, b) in seen:
                raise ValueError("Validation step overlaps training data")
            if evaluation.get("split") in ("holdout", "final") and pair(total, b) in previous_eval:
                raise ValueError("Held-out step overlaps prior evaluations")
            following = total + b
            if j < len(trace):
                event = trace[j]
                if predicted_input >= 10**len(PLACES):
                    raise ValueError("Prediction trace continued after an overflowing subtotal")
                steps += 1
                if not isinstance(event["raw"], str) or ("ended" in event and type(event["ended"]) is not bool):
                    raise ValueError("Invalid raw trace or EOS field")
                if verify_tokens is not None:
                    verify_tokens(event)
                parsed = RAW.fullmatch(event["raw"])
                digits = parsed.groups()[::2] if parsed else ()
                bits = parsed.groups()[1::2] if parsed else ()
                decoded = ((bits[-1] + "".join(reversed(digits))).lstrip("0") or "0") if parsed else None
                declared = operand(event["subtotal"]) if event["subtotal"] is not None else None
                ended = event.get("ended")
                legacy += ended is None
                ended_count += ended is True
                formatted_count += parsed is not None
                if ((declared is not None and (declared != decoded or ended is False)) or
                        (declared is None and decoded is not None and ended is True)):
                    raise ValueError("Raw generation and saved subtotal disagree")
                expected_carries = tuple(str(int(total % (10**i) + b % (10**i) >= 10**i))
                                         for i in range(1, len(PLACES) + 1))
                expected_digits = tuple(reversed(str(following % (10**len(PLACES))).zfill(len(PLACES))))
                carries += sum(actual == expected for actual, expected in zip(bits, expected_carries))
                step_exact = (digits == expected_digits and bits == expected_carries
                              and declared == str(following) and ended is True)
                trace_ok += step_exact
                exact &= step_exact
                subtotal_ok += declared == str(following)
                if declared is None:
                    failure = ("missing_eos" if ended is False else "invalid_format" if parsed is None
                               else "unverified_termination")
                else:
                    predicted_input = int(declared)
                    if predicted_input >= 10**len(PLACES) and j < n - 2:
                        failure = "arithmetic_overflow" if following < 10**len(PLACES) else "capacity_overflow"
                    elif not step_exact and failure is None:
                        failure = "arithmetic_error" if ended is True else "unverified_termination"
            total = following
        if not (str(total) == r["answer"] == pred["answer"]):
            raise ValueError("Incorrect reference sum or mismatched prediction record")
        expression_exact += exact
        correct[n] += output == str(total)
        if failure is not None:
            failure_types[failure] += 1
    expected_steps = steps + skipped
    report = {
        "schema_version": 1,
        "run_id": evaluation.get("run_id", run.name),
        "expressions": len(keys),
        "correct": sum(correct.values()),
        "expression_accuracy": sum(correct.values()) / len(keys),
        "step_accuracy": subtotal_ok / expected_steps,
        "trace_exact_match": expression_exact / len(keys),
        "carry_accuracy": carries / (expected_steps * len(PLACES)),
        "format_accuracy": formatted_count / expected_steps,
        "eos_termination_rate": ended_count / expected_steps if not legacy else None,
        "termination_evidence": ("verified_token_ids" if verify_tokens is not None else
                                 "unverified_legacy" if legacy else "recorded"),
        "legacy_trace_steps": legacy,
        "by_length": dict(correct),
        "totals": dict(counts),
        "steps": steps,
        "expected_steps": expected_steps,
        "failed_predictions": failed,
        "failure_rate": failed / len(keys),
        "failure_types": dict(failure_types),
        "skipped_steps": skipped,
        "previous_train": [str(path) for path in historical_paths],
        "subtotal_ok": subtotal_ok,
        "trace_ok": trace_ok,
        "correct_carries": carries,
        "data_provenance": provenance,
        "complete_leakage_audit": provenance == "verified",
        "unique_training_pairs": len(seen),
        "duplicate_training_pairs": train_count + historical_count - len(seen),
        "current_training_pairs": len(train),
        "historical_training_pairs": len(historical),
    }
    print(report)
    write_audit_report(run / "audit.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous-train", action="append", type=Path, default=[])
    args = parser.parse_args()
    audit(args.run, args.previous_train)
