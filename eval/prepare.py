"""Convert locally licensed benchmark rows to pinned local evaluation suites."""

import argparse
import json
import random
import string
from pathlib import Path
from tempfile import TemporaryDirectory

from .capabilities import CATALOG, LOWER
from .fixed_scoring import GSM8K_FINAL_METRIC, load_suite, sha256_file
from .numeric_answers import gsm8k_reference

CHOICE = {"ceval", "cmmlu", "mmlu_pro", "gpqa_diamond"}


def convert(name, row, index, seed=42):
    domain = next(k for k, v in CATALOG.items() if name in v)
    case = dict(id=f"{name}-{index}", domain=domain, slice="fixed", origin=f"local-{name}", metric="exact")
    if "messages" in row:
        for k in (
            "messages",
            "answer",
            "metric",
            "environment",
            "episode_id",
            "turn_index",
            "family_id",
            "scoring_rule",
        ):
            if k in row:
                case[k] = row[k]
        return case
    question = row.get("question", row.get("Question", row.get("input", row.get("prompt"))))
    answer = row.get("answer", row.get("Answer", row.get("target")))
    if name in CHOICE:
        if name == "gpqa_diamond" and "Correct Answer" in row:
            options = [row["Correct Answer"], *(row[f"Incorrect Answer {i}"] for i in range(1, 4))]
            order = list(range(4))
            random.Random(f"{seed}:{index}").shuffle(order)
            options = [options[i] for i in order]
            answer = string.ascii_uppercase[order.index(0)]
        elif "options" in row:
            options = row["options"]
            if (
                answer is None
                and type(row.get("answer_index")) is int
                and 0 <= row["answer_index"] < len(options)
            ):
                answer = string.ascii_uppercase[row["answer_index"]]
        else:
            options = [row[k] for k in "ABCD"]
        if (
            not isinstance(options, list)
            or not 2 <= len(options) <= 26
            or not all(isinstance(o, str) and o.strip() for o in options)
            or not isinstance(answer, str)
            or answer not in list(string.ascii_uppercase[: len(options)])
        ):
            raise ValueError("Expected a labeled multiple choice item")
        question = question + "\n" + "\n".join(f"{c}. {o}" for c, o in zip(string.ascii_uppercase, options))
        question += (
            "\n只输出正确选项的大写字母。"
            if name in ("ceval", "cmmlu")
            else "\nReply with the option letter only."
        )
    elif name == "gsm8k":
        question = row.get("problem", question)
        answer = format(gsm8k_reference(str(answer)), "f")
        case["metric"] = GSM8K_FINAL_METRIC
        if isinstance(question, str) and question.strip():
            question += "\nOn the final line, write #### followed by the numeric answer."
    elif name == "aime":
        question = row.get("problem", question)
        if answer is None:
            raise ValueError("Missing numeric answer")
        answer = str(answer).split("####")[-1].strip().replace(",", "")
        case["metric"] = "numeric_last"
    elif name == "math":
        question = row.get("problem", question)
        case["metric"] = "math"
        from nanochat.rewards import validate

        answer = str(answer)
        validate("math", [], answer, {})
        question += "\nReturn the final expression only."
    elif name == "longbench":
        question = row["context"] + "\n" + question
        if answer is None and len(row.get("answers", [])) == 1:
            answer = row["answers"][0]
    elif name in (
        "humaneval",
        "mbpp",
        "livecodebench",
        "swe_bench_verified",
        "ifeval",
        "bfcl",
        "agent",
        "terminal_bench",
        "ruler",
    ):
        raise ValueError("Use normalized messages with verifier rules, or import the original harness report")
    if not isinstance(question, str) or not question.strip() or answer is None:
        raise ValueError("Missing input or reference")
    case.update(messages=[{"role": "user", "content": question}], answer=str(answer))
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name", choices=[name for names in CATALOG.values() for name in names if name not in LOWER]
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        target = Path(temp) / "suite.jsonl"
        with args.input.open(encoding="utf8") as stream, target.open("w", encoding="utf8") as dest:
            for i, line in enumerate(stream, 1):
                if line.strip():
                    item = convert(args.name, json.loads(line), i, args.seed)
                    dest.write(json.dumps(item, ensure_ascii=False) + "\n")
        cases, sha = load_suite(target, expected_sha256=sha256_file(target))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as dest:
            dest.write(target.read_bytes())
        print(json.dumps(dict(benchmark=args.name, total=len(cases), suite=str(args.output), sha256=sha)))


if __name__ == "__main__":
    main()
