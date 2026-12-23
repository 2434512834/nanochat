"""Export verified train/dev data for the existing post-training entry points."""

import argparse
import hashlib
import json
from pathlib import Path

from .reasoning import MODES, SOURCE, audit, cases, prompt, score, target
from .reason_run import _json, _write


def examples(row):
    if row["split"] not in {"train", "dev"}:
        raise ValueError("Held-out data cannot enter a training stage")
    question = prompt(row)
    answer = target(row)
    wrong = str(int(answer) + 1) if answer.isdecimal() else row["steps"][0].split(
        "就读" if row["task"] == "multi_hop" else "早于")[0]
    if not score(row, "direct", answer)["success"] or score(row, "direct", wrong)["success"]:
        raise ValueError("Invalid outcome pair")
    yield "rlvr", dict(prompt=question, answer=answer)
    yield "outcome", dict(prompt=question, response=answer, label=1)
    yield "outcome", dict(prompt=question, response=wrong, label=0)
    reasoning = prompt(row, "reasoning")
    correct = target(row, "reasoning")
    # Leave the final answer untouched. Swap the operations to break dependency order.
    reversed_steps = row["steps"][::-1]
    faulty = target(dict(row, steps=reversed_steps), "reasoning")
    verdict = score(row, "reasoning", faulty)
    if (not score(row, "reasoning", correct)["success"] or verdict["process_correct"]
            or not verdict["outcome_correct"] or any(verdict["step_scores"])):
        raise ValueError("Invalid process negative")
    yield "process", dict(prompt=reasoning, completions=row["steps"], labels=[1, 1])
    yield "process", dict(prompt=reasoning, completions=reversed_steps, labels=[0, 0])
    yield "dpo", dict(prompt=reasoning, chosen=correct, rejected=faulty)
    yield "distill", dict(prompt=reasoning, response=correct, teacher=SOURCE)


def reject_unverified(controls, rows):
    """Read only training predictions and reverify text, ignoring supplied scores."""
    by_id = {r["id"]: r for r in rows if r["split"] == "train"}
    seen = set()
    accepted = []
    for prediction in controls:
        identity, mode = prediction["id"], prediction["mode"]
        if identity not in by_id or mode not in MODES or (identity, mode) in seen:
            raise ValueError("Invalid training candidate identity")
        seen.add((identity, mode))
        sample = prediction["attempts"][-1]
        row = by_id[identity]
        if sample["stop"] == "eos" and score(row, mode, sample["text"])["success"]:
            accepted.append(dict(prompt=prompt(row, mode), response=sample["text"], teacher="verified-rollout"))
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--controls", type=Path, help="Optional train-only controls.jsonl from reason_run")
    cfg = parser.parse_args()
    splits = {s: cases(s) for s in ("train", "dev", "test")}
    audit(splits)
    cfg.output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for split in ("train", "dev"):
        tasks = {}
        for row in splits[split]:
            for name, record in examples(row):
                tasks.setdefault(name, []).append(record)
        if split == "train" and cfg.controls:
            data = cfg.controls.read_bytes()
            manifest["controls_sha256"] = hashlib.sha256(data).hexdigest()
            tasks["rejection"] = reject_unverified(map(json.loads, data.splitlines()), splits[split])
            if not tasks["rejection"]:
                raise ValueError("All candidates failed verification")
        for name, records in tasks.items():
            path = cfg.output / f"{name}.{split}.jsonl"
            digest = _write(path, "".join(_json(r) + "\n" for r in records))
            manifest[path.name] = dict(sha256=digest, rows=len(records))
    _write(cfg.output / "manifest.json", _json(manifest) + "\n")


if __name__ == "__main__":
    main()
