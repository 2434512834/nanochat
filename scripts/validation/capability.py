"""Offline Chinese diagnostics, blind export, answer import and paired comparison."""

import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import re

from eval.faithfulness_review import prepare
from nanochat.training_routes.admission import read_jsonl_snapshot
from .capability_bank import CONTROLS, suite
from .capability_scoring import review_report, score, training_overlap
from .reports import ROOT, atomic, digest, encode, read, save


EXPERIMENTS = ROOT / "configs/eval/validation/experiments.json"


def _jsonl(path, rows):
    atomic(path, "".join(encode(row) + "\n" for row in rows))


def _metadata(path, config, protocol):
    sidecar = path.with_name(path.name + ".meta.json")
    if not sidecar.exists():
        return dict(suite_sha256=protocol)
    meta = read(sidecar)
    if (meta.keys() - {"arm", "model_id", "notes", *config["controls"]}
            or meta.get("suite_sha256") != protocol
            or meta.get("arm") not in (*config["arms"], "external")):
        raise ValueError("Invalid experiment arm, fields or suite identity")
    for key, value in meta.items():
        if key == "generation":
            if (not isinstance(value, dict) or type(value.get("max_new_tokens")) is not int
                    or value["max_new_tokens"] <= 0 or type(value.get("temperature")) not in (int, float)
                    or value["temperature"] < 0 or type(value.get("enable_tools")) is not bool):
                raise ValueError("Invalid generation settings")
        elif key in {"seed", "context_length", "supervised_tokens", "training_steps"}:
            if type(value) is not int or value < int(key != "seed"):
                raise ValueError(f"Invalid {key}")
        elif not isinstance(value, str) or not value.strip() or (
                key.endswith("_sha256") and not re.fullmatch("[0-9a-f]{64}", value)):
            raise ValueError(f"Invalid {key}")
    return meta


def _evaluate(path, cases, config, protocol):
    raw = path.read_bytes()
    report = score(cases, read_jsonl_snapshot(raw, path))
    report["answers_sha256"] = hashlib.sha256(raw).hexdigest()
    report["conditions"] = _metadata(path, config, protocol)
    return report


def _compare(current, reference, config):
    lhs, rhs = current["conditions"], reference["conditions"]
    if lhs["suite_sha256"] != rhs["suite_sha256"]:
        raise ValueError("Different prompt suites")
    if current["answers_sha256"] == reference["answers_sha256"] and lhs == rhs:
        raise ValueError("Cannot compare indistinguishable runs")
    missing = [k for k in config["controls"] if k not in lhs or k not in rhs]
    changed = {k: [lhs[k], rhs[k]] for k in config["controls"]
               if k not in missing and encode(lhs[k]) != encode(rhs[k])}
    changes = {}
    for a, b in zip(current["items"], reference["items"], strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Different item inventories")
        if a["completion"] != b["completion"] or a["finish_reason"] != b["finish_reason"]:
            changes[a["id"]] = {"current": a["status"], "reference": b["status"]}
    domains = {k: s["accuracy"] - reference["domains"][k]["accuracy"]
               for k, s in current["domains"].items() if s["accuracy"] is not None}
    return dict(conditions_matched=not missing and not changed, unknown=missing, differences=changed,
                changed_answers=changes, domain_deltas=domains,
                delta=current["metrics"]["accuracy"] - reference["metrics"]["accuracy"])


def _generate(ctx, questions, protocol):
    from .generation import generator

    # Pass only the public messages. Capture the original terminal event.
    generate = generator(ctx)
    rows = []
    for question in questions:
        response = generate.record(question["messages"])
        rows.append(dict(id=question["id"], answer=response["completion"],
                         finish_reason=response["finish_reason"]))
    path = ctx.output / "local.jsonl"
    _jsonl(path, rows)
    save(path.with_name(path.name + ".meta.json"),
         dict(arm="external", model_id=generate.checkpoint_id, suite_sha256=protocol, seed=ctx.seed,
              generation=dict(temperature=0.0, max_new_tokens=ctx.max_new_tokens, enable_tools=False)))
    return path


def run(ctx):
    cases = suite(ctx.seed, only_transfer=getattr(ctx, "only_transfer", False))
    public = [case.public() for case in cases]
    protocol = digest(public)
    directory = ctx.output
    if getattr(ctx, "export_controls", False):
        controls = [{"messages": [*case.public()["messages"], {"role": "assistant", "content": case.answer}]}
                    for case in cases if case.skill in CONTROLS]
        _jsonl(directory / "training_controls.jsonl", controls)
        return dict(status="NOT VERIFIED", metrics=dict(controls=len(controls)), reason="Control export only")
    config = read(EXPERIMENTS)
    _jsonl(directory / "questions.jsonl", public)
    save(directory / "manifest.json", dict(schema=config["schema"], seed=ctx.seed, suite_sha256=protocol,
                                          cases=len(cases), experiments_sha256=digest(config)))
    overlap = training_overlap(cases, ctx.train_data)
    save(directory / "overlap.json", overlap)
    if overlap["status"] == "BLOCKED":
        return dict(status="BLOCKED", metrics={}, reason="Held-out prompts overlap training data. See overlap.json")
    if not ctx.answers and not ctx.checkpoint:
        if ctx.compare_answers:
            raise ValueError("Need primary answers or checkpoint for comparison")
        return dict(status="NOT VERIFIED", metrics={"cases": len(cases)}, reason="Blind export only")

    primary = ctx.answers or _generate(ctx, public, protocol)
    current = _evaluate(primary, cases, config, protocol)
    metrics = current["metrics"].copy()
    report = dict(current=current, suite_sha256=protocol, scoring_sha256=digest([asdict(c) for c in cases]),
                  training_overlap=overlap["status"], experiments_sha256=digest(config))
    if ctx.compare_answers:
        reference = _evaluate(ctx.compare_answers, cases, config, protocol)
        report["reference"] = reference
        report["comparison"] = _compare(current, reference, config)
        metrics["comparison_delta"] = report["comparison"]["delta"]
    if metrics["review_cases"]:
        reviews = [review_report(cases, report[name], name, protocol)
                   for name in ("current", "reference") if name in report]
        ballots, mapping = prepare(reviews)
        review = directory / "review"
        review.mkdir(mode=0o700)
        save(review / "private.json", mapping)
        _jsonl(review / "ballot.jsonl", ballots)
    failures = [dict(run=label, **row) for label in ("current", "reference") if label in report
                for row in report[label]["items"] if row["status"] == "FAIL"]
    _jsonl(directory / "failures.jsonl", failures)
    confirmed = set(overlap.get("exposure_confirmed", []))
    exposed = [item for item in current["items"] if item["id"] in confirmed]
    metrics["exposure_confirmed"] = len(exposed)
    if exposed:
        metrics["in_sample_accuracy"] = sum(item["status"] == "PASS" for item in exposed) / len(exposed)

    pending = []
    if metrics["review_cases"]:
        pending.append("anonymous review")
    if overlap["status"] != "PASS" or len(exposed) != metrics["control_cases"]:
        pending.append("training exposure")
    if "comparison" in report and not report["comparison"]["conditions_matched"]:
        pending.append("unmatched comparison conditions")
    if any(row["run"] == "current" for row in failures):
        status, reason = "FAIL", "Incorrect or incomplete responses. See failures.jsonl"
    elif pending:
        status, reason = "PARTIAL", ", ".join(pending)
    else:
        status, reason = "PASS", "Closed diagnostics only"
    save(directory / "scores.json", dict(**report, status=status, metrics=metrics, pending=pending))
    return dict(status=status, metrics=metrics, reason=reason)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--compare-answers", type=Path)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--only-transfer", action="store_true")
    parser.add_argument("--export-controls", action="store_true")
    args = parser.parse_args(argv)
    if args.export_controls and any((args.answers, args.compare_answers, args.train_data)):
        parser.error("--export-controls cannot be used with assessment inputs")
    args.checkpoint = None  # Local evaluation goes through the resource-managed validation entry.
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    result = run(args)
    print(encode(result))
    return int(result["status"] in ("FAIL", "BLOCKED"))


if __name__ == "__main__":
    raise SystemExit(main())
