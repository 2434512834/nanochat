"""Export blinded prompts or pair complete external answers against a local A9 result.

No network clients. Missing questions count as failures. Never use this output to select checkpoints.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from eval.fixed_scoring import score_case

from .checkpoint import record
from .config import unique
from .evaluation import chinese
from .reasoning import MODES, cases, prompt, score
from .web_eval import prompts as web_prompts, score as web_score


def items():
    for case in chinese():
        yield "zh", case["id"], case["messages"], case
    for case in web_prompts("test"):
        yield "web", case["id"], [{"role": "user", "content": case["prompt"]}], None
    for mode in MODES:
        for case in cases("test"):
            yield mode, case["id"], [{"role": "user", "content": prompt(case, mode)}], case


def protocol():
    queries = [{"suite": s, "id": k, "messages": m} for s, k, m, _ in items()]
    policy = dict(
        temperature=0, tools=False, max_new_tokens=512, seed=781, history="fixed", questions=queries
    )
    raw = json.dumps(policy, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return dict(policy, protocol_sha256=hashlib.sha256(raw).hexdigest())


def index(rows):
    responses = {}
    if type(rows) is not list:
        raise ValueError("Expected answer array")
    for r in rows:
        key = r["suite"], r["id"]
        if (
            key in responses
            or not isinstance(r["prediction"], str)
            or r["stop"] not in ("end", "budget", "error")
        ):
            raise ValueError("Invalid or duplicate answer")
        responses[key] = r
    return responses


def grade(rows):
    responses = index(rows)
    results = []
    for suite, k, _, case in items():
        answer = responses.pop((suite, k), None)
        if answer is None or answer["stop"] == "error":
            result, passed = {"error": "missing" if answer is None else "generation"}, False
        elif suite == "zh":
            result = score_case(case, answer["prediction"])
            passed = result["normalized_correct"]
        elif suite == "web":
            result = web_score(k, answer["prediction"])
            passed = result["passed"]
        else:
            result = score(case, suite, answer["prediction"])
            passed = result["success"] and answer["stop"] == "end"
        results.append(
            dict(
                id=k,
                suite=suite,
                passed=passed,
                scoring=result,
                prediction=answer["prediction"] if answer else None,
                stop=answer["stop"] if answer else "missing",
            )
        )
    if responses:
        raise ValueError("Unexpected question(s) in submission")
    return results


def strict(path):
    def reject(value):
        raise ValueError("Invalid JSON number")

    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=reject)


def compare(local, submission):
    spec = protocol()
    baseline = strict(local / "result.json")
    v = baseline["identity"]["config"]["evaluation"]
    if (
        not baseline["completed"]
        or v["max_new_tokens"] != spec["max_new_tokens"]
        or v["seed"] != spec["seed"]
        or not (v["web"] and v["reasoning"])
        or v["long_tasks"]
    ):
        raise ValueError("Use the complete A9 evaluation protocol")
    raw = strict(local / "predictions.json")
    actual = grade(raw)
    if len(raw) != len(actual) or any(
        (r["suite"], r["id"], r["passed"]) != (b["suite"], b["id"], b["passed"])
        for r, b in zip(actual, raw, strict=True)
    ):
        raise ValueError("Incomplete or inconsistent local scores")
    if submission["protocol_sha256"] != spec["protocol_sha256"]:
        raise ValueError("Prompt or policy mismatch")
    if not isinstance(submission["model_version"], str) or not submission["model_version"].strip():
        raise ValueError("Need a model version")
    when = datetime.fromisoformat(submission["generated_at"])
    if when.tzinfo is None:
        raise ValueError("Include timezone")
    external = grade(submission["answers"])
    stats = {}
    for a, b in zip(actual, external, strict=True):
        s = stats.setdefault(a["suite"], dict(total=0, local=0, external=0, missing_or_error=0))
        s["total"] += 1
        s["local"] += int(a["passed"])
        s["external"] += int(b["passed"])
        s["missing_or_error"] += int(b["stop"] in ("missing", "error"))
    for s in stats.values():
        s["gap_percentage_points"] = (
            None if s["missing_or_error"] else 100 * (s["external"] - s["local"]) / s["total"]
        )
    return dict(
        checkpoint=baseline["checkpoint"],
        protocol_sha256=spec["protocol_sha256"],
        external_model=submission["model_version"],
        external_date=when.isoformat(),
        scored_at=datetime.now(timezone.utc).isoformat(),
        scores=stats,
        external=external,
        complete=all(s["missing_or_error"] == 0 for s in stats.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--submission", type=Path)
    args = parser.parse_args()
    if bool(args.local) != bool(args.submission):
        parser.error("Supply both --local and --submission or neither to export")
    record(args.out, compare(args.local, strict(args.submission)) if args.local else protocol())


if __name__ == "__main__":
    main()
