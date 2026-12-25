"""Evaluate literal outputs without removing punctuation, whitespace or Unicode distinctions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .prompt_io import dump, put, read


def predictions(path):
    out = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["task_id"] in out:
                raise ValueError("Duplicate task id")
            if r["output"] is not None and not isinstance(r["output"], str):
                raise ValueError("Answers must be strings")
            out[r["task_id"]] = r
    return out


def score(rows, preds):
    if preds.keys() - {r["task_id"] for r in rows}:
        raise ValueError("Unexpected task id")
    total = defaultdict(lambda: {"n": 0, "correct": 0})
    failures = []
    review = 0
    for row in rows:
        rid = row["task_id"]
        pred = preds.get(rid, {})
        if row["validator"] != "exact":
            review += 1
            continue
        ok = (
            pred.get("output") == row["expected_output"]
            and pred.get("finished", True) is True
        )
        for key in ["all", row["module"], row["case"]]:
            total[key]["n"] += 1
            total[key]["correct"] += int(ok)
        if not ok:
            failures.append(rid)
    return {
        "scores": dict(total),
        "review": review,
        "missing": len(rows) - len(preds),
        "failed_ids": failures,
        "exact_gate": bool(total) and not failures,
    }


def guard(rows, preds):
    from .exact import apply, parse

    output = []
    # The parser only consumes the final user message. No reference or labels.
    for r in rows:
        uid = r["task_id"]
        proposal = preds[uid].get("plan")
        try:
            plan, x = parse(r["messages"][-1]["content"])
            changed = plan != proposal
            final = apply(plan if changed else proposal, x)
        except ValueError:
            final, changed = None, False
        output.append({"mode": "tool_guarded", "task_id": uid, "output": final, "corrected": changed})
    return output


def prediction_mode(preds):
    modes = {r.get("mode", "unattributed") for r in preds.values()}
    if not modes:
        return "unattributed"
    if len(modes) != 1 or not modes <= {"pure_llm", "tool", "tool_guarded", "unattributed"}:
        raise ValueError("Mixed or unknown inference modes")
    mode = modes.pop()
    if mode == "pure_llm" and any(
        set(r) != {"task_id", "mode", "finished", "output"} or type(r["finished"]) is not bool
        for r in preds.values()
    ):
        raise ValueError("Invalid pure LLM prediction")
    return mode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("validation", "test"))
    p.add_argument("predictions", type=Path)
    p.add_argument(
        "--router", action="store_true", help="Only score the 12 executable operations."
    )
    p.add_argument(
        "--guarded",
        type=Path,
        help="Verify proposed plans against the explicit request before executing.",
    )
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    data = read(a.root, a.split, "router" if a.router else "tasks")
    preds = predictions(a.predictions)
    mode = prediction_mode(preds)
    if a.guarded:
        if mode not in ("tool", "unattributed") or any("plan" not in r for r in preds.values()):
            p.error("Guarding requires tool plans")
        if not a.router or set(preds) != {r["task_id"] for r in data}:
            p.error("Guarded operation requires one plan prediction per router case")
        questions = [
            x for x in read(a.root, a.split, "prompts") if x["task_id"] in preds
        ]
        safe = guard(questions, preds)
        put(a.guarded, safe)
        preds = predictions(a.guarded)
    report = score(data, preds)
    report["mode"] = prediction_mode(preds)
    report["corrected"] = sum(bool(x.get("corrected")) for x in preds.values())
    if a.report:
        with a.report.open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    print(dump({k: v for k, v in report.items() if k != "failed_ids"}))
    if not report["exact_gate"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
