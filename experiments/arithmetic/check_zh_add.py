"""Independent check of the Chinese arithmetic transcripts and split keys."""

import hashlib
import re
import argparse
from collections import defaultdict
from pathlib import Path
from experiments.arithmetic.common.dataset import read_json, read_jsonl, write_audit_report


def assess(row):
    """Validate the column grammar and derive each digit/carry from the lower prefixes."""
    a, b = row["a"], row["b"]
    if (any(type(value) is not int or not 0 <= value <= 100 for value in (a, b))
            or not isinstance(row.get("output"), str) or type(row.get("ended")) is not bool):
        raise ValueError("Invalid Chinese addition prediction record")
    lines = row["output"].split("\n")
    expected_answer = "答案：" + " ".join(f"{a + b:03d}")
    answer_correct = len(lines) > 0 and lines[-1] == expected_answer
    formatted = len(lines) == 4 and bool(re.fullmatch(r"答案：[0-9] [0-9] [0-9]", lines[-1]))
    trace = carry_ok = len(lines) >= 3
    for i, name in enumerate("个十百"):
        place = 10**i
        pattern = name + r"位：([0-9])\+([0-9])"
        if i:
            pattern += r"\+([01])"
        pattern += r"=(0|[1-9][0-9]?)"
        if i < 2:
            pattern += r"，写([0-9])进([01])"
        match = re.fullmatch(pattern, lines[i]) if i < len(lines) else None
        if match is None:
            trace = carry_ok = formatted = False
            continue
        digits = tuple(map(int, match.groups()))
        x, y = a // place % 10, b // place % 10
        carry = (a % place + b % place) // place
        carry_out = (a % (place * 10) + b % (place * 10)) // (place * 10)
        expected = (x, y) + ((carry,) if i else ()) + (x + y + carry,)
        if i < 2:
            expected += ((a + b) // place % 10, carry_out)
            carry_ok &= digits[-1] == carry_out
        if i:
            carry_ok &= digits[2] == carry
        trace &= digits == expected
    return {"answer_correct": answer_correct, "trace_correct": trace, "carry_correct": carry_ok,
            "format_correct": formatted, "ended": row["ended"],
            "strict_exact_match": bool(formatted and trace and answer_correct and row["ended"])}


def verify(row):
    return assess(row)["strict_exact_match"]


def identity(row):
    return row["a"], row["b"], row.get("template", "columns")


def score(rows, reference=None):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Chinese addition predictions must be a nonempty JSON array")
    expected = {identity(row): row for row in reference} if reference is not None else None
    if expected is not None and len(expected) != len(reference):
        raise ValueError("Duplicate expected records")
    seen, scored = set(), []
    templates, carries, lengths = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        result = assess(row)
        key = identity(row)
        if key in seen:
            raise ValueError(f"Duplicate Chinese addition result for {key}")
        if expected is not None and key in expected and any(
                field in expected[key] and expected[key][field] != row.get(field) for field in ("prompt", "answer")):
            raise ValueError(f"Prediction reference fields differ from the frozen record for {key}")
        if "exact" in row and (type(row["exact"]) is not bool or row["exact"] != result["strict_exact_match"]):
            raise ValueError(f"Saved exact flag disagrees with the independent verifier for {key}")
        seen.add(key)
        scored.append(result)
        a, b, template = key
        templates[template].append(result)
        carries[str(((a % 10 + b % 10) >= 10, (a % 100 + b % 100) >= 100))].append(result)
        lengths[str(max(len(str(a)), len(str(b))))].append(result)
    if expected is not None and seen != expected.keys():
        raise ValueError("Predictions omit or add frozen Chinese addition records")
    names = {"answer_accuracy": "answer_correct", "trace_accuracy": "trace_correct",
             "carry_accuracy": "carry_correct", "format_accuracy": "format_correct",
             "termination_rate": "ended", "strict_exact_match": "strict_exact_match"}
    def metrics(group):
        return {"sample_count": len(group), **{
            name: sum(row[key] for row in group) / len(group) for name, key in names.items()}}

    return {"schema_version": 1, **metrics(scored),
            "by_template": {key: metrics(group) for key, group in templates.items()},
            "by_carry": {key: metrics(group) for key, group in carries.items()},
            "by_operand_length": {key: metrics(group) for key, group in lengths.items()}}


def audit(path):
    if path.is_dir():
        evidence = read_json(path / "evaluation.json")
        reference = path / "reference.jsonl"
        rows = read_json(path / "predictions.json")
        frozen = read_jsonl(reference)
        report = score(rows, frozen)
        report["run_id"] = evidence.get("run_id", path.name)
        report.update(reference_status="unverified", data_provenance="unverified", termination_evidence="recorded")
        if evidence.get("schema_version") == 2:
            from data.parquet.quality import sha256_file
            from experiments.arithmetic.common.generation import verify_generation_record
            from experiments.arithmetic.common.provenance import resolve
            from experiments.arithmetic.common.tokenizer import load_tokenizer, special_ids

            if sha256_file(reference) != evidence["reference_sha256"]:
                raise ValueError("Chinese evaluation reference digest mismatch")
            lineage = resolve(evidence["checkpoint"], evidence["tokenizer_sha256"])
            if lineage["sha256"] != evidence["checkpoint_sha256"]:
                raise ValueError("Chinese evaluation checkpoint digest mismatch")
            if lineage["manifest"] is not None:
                split = evidence["split"]
                key = {"seen": "train", "test": "test", "ood_format": "test",
                       "dev": "validation", "expanded_dev": "validation"}[split]
                originals = read_jsonl(lineage[key][0])
                selected = {identity(row) for row in frozen}
                if split == "ood_format":
                    from experiments.arithmetic.zh_add import TEMPLATES

                    expected = {(row["a"], row["b"], f"alternate-{index}")
                                for row in originals for index in range(1, len(TEMPLATES) + 1)}
                else:
                    expected = {identity(row) for row in originals}
                if split == "expanded_dev":
                    from experiments.arithmetic.zh_add import splits

                    remaining, _, _ = splits(lineage["manifest"]["data_seed"])
                    used = {tuple(sorted((row["a"], row["b"]))) for row in read_jsonl(lineage["train"][0])}
                    expected.update((a, b, "columns") for a, b in remaining if tuple(sorted((a, b))) not in used)
                if expected != selected:
                    raise ValueError("Chinese reference membership differs from the checkpoint's frozen split")
            tokenizer = load_tokenizer(evidence["tokenizer"], evidence["tokenizer_sha256"])
            _, eos = special_ids(tokenizer)
            for row in rows:
                verify_generation_record(tokenizer, eos, row, "output")
            report.update(reference_status="frozen_reference_matched", data_provenance=lineage["status"],
                          termination_evidence="verified_token_ids")
        write_audit_report(path / "audit.json", report)
        print(report)
        return report
    train = read_jsonl(path.with_suffix(".jsonl"))
    for row in train:
        if any(type(row[key]) is not int or not 0 <= row[key] <= 100 for key in ("a", "b")):
            raise ValueError("Invalid training operands")
    if len(train) != len({(row["a"], row["b"]) for row in train}):
        raise ValueError("Duplicate training rows")
    used = {tuple(sorted((r["a"], r["b"]))) for r in train}
    found = set()
    report = {
        "run_id": path.stem,
        "train_rows": len(train),
        "train_pairs": len(used),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "data_provenance": "unverified_legacy",
    }
    for split in ("seen", "dev", "test"):
        rows = read_json(path.with_suffix(f".{split}.json"))
        ordered = {(r["a"], r["b"]) for r in rows}
        keys = {tuple(sorted(k)) for k in ordered}
        if not (len(ordered) == len(rows) and not found & keys):
            raise ValueError("Duplicate or overlapping operand pairs")
        if not (ordered == {(b, a) for a, b in ordered}):
            raise ValueError("Missing reversed operand pair")
        if split == "seen":
            if not (keys == used):
                raise ValueError("Seen split differs from training pairs")
        found.update(keys)
        report[split] = score(rows) | {"both_two_digit": sum(10 <= a <= 99 and 10 <= b <= 99 for a, b in ordered)}
    if not (found == {(a, b) for a in range(101) for b in range(a, 101)}):
        raise ValueError("Incomplete operand coverage")
    print(report)
    write_audit_report(path.with_suffix(".audit.json"), report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path)
    audit(parser.parse_args().transcript)
