"""Compile the eight source tables into native reasoning publications."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from data.arithmetic_keys import problem_key
from data.reasoning_corpus import _encode, _finish_row, publish_splits
from nanochat.reasoning.arithmetic import (
    METHODS, OPERATIONS, integer_answer, plan_for, sign_pair, verification_target,
)
from nanochat.reasoning.verifier import arithmetic_steps


ARMS = ("A", "B", "C")
FIELDS = {"id", "title", "type", "input", "operand_a", "operand_b", "answer"}
INTEGER = r"(?:0|-?[1-9][0-9]*)"
WORDING = {"addition": "加上", "subtraction": "减去", "multiplication": "乘以", "division": "除以"}
SMOKE_TRAIN = (("subtraction", -8, -3), ("division", -8, -2))
HELD_OUT = {
    "dev": (("addition", -6, 3), ("subtraction", 5, -4), ("multiplication", 4, -2), ("division", 8, -4)),
    "test": (("addition", 8, -5), ("addition", 12, 6), ("subtraction", 0, 12),
             ("subtraction", -12, -4), ("multiplication", -8, 4), ("multiplication", 0, 13),
             ("division", -9, 3), ("division", -12, -4)),
}


def _unique_fields(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate JSON key")
    return result


def read_tables(directory):
    """Return ordered problems, per-occurrence provenance and immutable byte identities."""
    cases = {}
    sources = {}
    ids = Counter()
    for sign in ("positive", "negative"):
        domain = range(10) if sign == "positive" else range(-9, 1)
        for operation, symbol in OPERATIONS.items():
            name = f"{sign}_{operation}.jsonl"
            raw = (Path(directory) / name).read_bytes()
            digest = sha256(raw).hexdigest()
            lines = raw.decode("utf-8-sig").splitlines()
            if not lines:
                raise ValueError(f"empty source table: {name}")
            pattern = rf"\s*({INTEGER})\s*{re.escape(symbol)}\s*({INTEGER})\s*"
            for lineno, line in enumerate(lines, 1):
                try:
                    row = json.loads(line, object_pairs_hook=_unique_fields)
                    if (not isinstance(row, dict) or row.keys() != FIELDS or row["type"] != operation
                            or not all(isinstance(row[key], str) and row[key] for key in ("id", "title", "input", "answer"))):
                        raise ValueError("unexpected arithmetic source fields")
                    a, b = row["operand_a"], row["operand_b"]
                    if any(type(value) is not int or value not in domain for value in (a, b)):
                        raise ValueError("operands outside the source domain")
                    match = re.fullmatch(pattern, row["input"])
                    if not match or tuple(map(int, match.groups())) != (a, b):
                        raise ValueError("expression does not match its operands and operator")
                    if not re.fullmatch(INTEGER, row["answer"]) or int(row["answer"]) != integer_answer(operation, a, b):
                        raise ValueError("source answer does not match exact arithmetic")
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{name}:{lineno}: {error}") from error
                ids[row["id"]] += 1
                cases.setdefault((operation, a, b), []).append({
                    "file": name, "line": lineno, "sha256": digest, **row,
                })
            sources[name] = {"sha256": digest, "rows": len(lines), "bytes": len(raw)}
    return cases, sources, ids


def _phrase(value):
    return str(value) if value >= 0 else f"（负{-value}）"


def make_case(problem, arm, split, provenance=()):
    operation, a, b = problem
    if arm not in ARMS:
        raise ValueError(f"unknown arithmetic experiment arm: {arm}")
    answer = str(integer_answer(operation, a, b))
    steps = arithmetic_steps(operation, a, b)
    plan = plan_for(operation, a, b)
    verification = {"ref": f"step:{steps[-1]['id']}", "method": METHODS[operation],
                    "value": verification_target(operation, a, b)}
    parts = [
        {"type": "plan", "text": _encode(plan)},
        {"type": "reasoning", "text": "\n".join(map(_encode, steps))},
        {"type": "verification", "text": _encode(verification)},
        {"type": "final", "text": answer},
    ]
    if arm == "B":
        parts = [parts[1], parts[3]]
    case = {
        "facts": {"a": a, "b": b},
        "goal": {"kind": "arithmetic", "operation": operation, "version": 1, "unit": ""},
        "arithmetic_arm": arm,
        "template_family": "arithmetic_zh_v1",
        "graph_signature": f"arithmetic:{operation}:" + ",".join(step["op"] for step in steps),
        "prompt": f"请计算{_phrase(a)}{WORDING[operation]}{_phrase(b)}（{a} {OPERATIONS[operation]} {b}）。",
        "answer": answer,
        "steps": steps if arm != "A" else [],
        "parts": parts,
        "arithmetic_provenance": list(provenance),
    }
    return _finish_row(case, task="arithmetic", split=split, mode="direct" if arm == "A" else "steps",
                       slice_name=sign_pair(a, b), source="synthetic")


def publish(input_dir, output, *, seed=42, smoke=False):
    output = Path(output).resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite arithmetic corpus: {output}")
    cases, sources, ids = read_tables(input_dir)
    train = tuple(cases)
    if smoke:
        train = SMOKE_TRAIN
        if any(problem not in cases for problem in train):
            raise ValueError("the fixed smoke cohort is absent from the source corpus")
    groups = {name: {problem_key(*problem) for problem in problems}
              for name, problems in {"train": train, **HELD_OUT}.items()}
    if len(set.union(*groups.values())) != sum(map(len, groups.values())):
        raise ValueError("Arithmetic splits share a canonical operand/operator identity")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "publication"
        stage.mkdir()
        for arm in ARMS:
            splits = {"train": [make_case(problem, arm, "train", cases[problem]) for problem in train]}
            for split, problems in HELD_OUT.items():
                splits[split] = [make_case(problem, arm, split) for problem in problems]
            publish_splits(stage / arm / "development", stage / arm / "sealed_test", splits, seed=seed)
        audit = stage / "audit"
        audit.mkdir()
        duplicates = [{"operation": op, "operands": [a, b], "records": rows}
                      for (op, a, b), rows in cases.items() if len(rows) > 1]
        stats = {"original_rows": sum(item["rows"] for item in sources.values()), "unique_problems": len(cases),
                 "source_duplicate_ids": sum(count - 1 for count in ids.values()), "duplicate_equations": len(duplicates)}
        documents = {
            "source_manifest": sources,
            "duplicate_report": {"equations": duplicates, "reused_ids": {x: n for x, n in ids.items() if n > 1}},
            "answer_validation": {**stats, "invalid_rows": 0},
            "compilation_report": {**stats, "arms": list(ARMS), "train_per_arm": len(train),
                                   "dev_per_arm": len(HELD_OUT["dev"]), "test_per_arm": len(HELD_OUT["test"]),
                                   "seed": seed, "smoke_cohort": smoke,
                                   "canonical_problem_counts": {split: len(keys) for split, keys in groups.items()},
                                   "canonical_cross_split_overlap": 0},
        }
        for name, document in documents.items():
            (audit / f"{name}.json").write_text(_encode(document) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"refusing to overwrite arithmetic corpus: {output}")
        stage.rename(output)
    return documents["compilation_report"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-cohort", action="store_true", help="Publish the fixed two-question smoke cohort.")
    args = parser.parse_args(argv)
    print(_encode(publish(args.input_dir, args.output_dir, seed=args.seed, smoke=args.smoke_cohort)))


if __name__ == "__main__":
    main()
