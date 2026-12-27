"""Paired development diagnostics for native zh_eval reports. No sealed data selection."""

import argparse
import math
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from eval.fixed_scoring import fingerprint_protocol
from eval.paired_compare import paired_stats
from eval.zh_factuality import factuality_report
from eval.zh_scoring import compare_reports, load_rows
from nanochat.training_routes.admission import parse_training_row
from scripts.zh_eval import generation_cost, publish


def _validated(report, rows, digest):
    protocol = report["protocol"]
    settings = protocol["settings"]
    uid = report["model"]["checkpoint_id"]
    expected = fingerprint_protocol(
        suite_sha256=digest, tokenizer_sha256=protocol["tokenizer_sha256"], checkpoint_id=uid, settings=settings
    )
    if (
        protocol != expected
        or report["suite"]["sha256"] != digest
        or settings["split"] != "dev"
        or settings["history"] != "self"
        or settings["mode"] not in ("free", "rerank", "verified")
    ):
        raise ValueError("Use native self-history development reports with the same pinned suite")
    selected = [row for row in rows if row["task"] in settings["tasks"]]
    items = report["items"]
    facts = factuality_report(selected, items)
    if (
        sorted({row["task"] for row in selected}) != settings["tasks"]
        or not selected
        or len(selected) != facts["n"]
        or facts != report["factuality"]
        or report["suite"]["selected_rows"] != len(selected)
        or len(items) != len(selected)
    ):
        raise ValueError("Expected only complete, independently scored factuality questions")
    index = {i["id"]: i for i in items}
    for key, value in generation_cost(items).items():
        if value != report["cost"][key]:
            raise ValueError("Inconsistent search cost")
    for case in facts["cases"]:
        item = index[case["id"]]
        if item["correct"] is not case["correct"]:
            raise ValueError("Inconsistent outcome")
        if settings["mode"] == "free":
            if "search" in item:
                raise ValueError("Unexpected search attempts in free mode")
        else:
            search = item["search"]
            if (
                not search["attempts"]
                or not 0 <= search["agreement"] <= 1
                or item["first_correct"] is not case["first"]["correct"]
                or search["verifier"] != settings.get("public_verifier")
                or bool(search["verifier"]) != (settings["mode"] == "verified")
                or len(search["attempts"]) > settings["candidates"] + settings["refinements"]
                or (search["selected"] is None and item["finish_reason"] != "rejected")
                or (search["selected"] is not None and item["completion"] != search["selected"])
            ):
                raise ValueError("Inconsistent search history")
    return {c["id"]: c for c in facts["cases"]}, index


def _compatible(left, right, items):
    a, b = (r["protocol"] for r in (left, right))
    if a["protocol_sha256"] == b["protocol_sha256"]:
        return compare_reports(left, right)
    options = [p["settings"].copy() for p in (a, b)]
    modes = [s.pop("mode") for s in options]
    if (
        a["checkpoint_id"] != b["checkpoint_id"]
        or a["tokenizer_sha256"] != b["tokenizer_sha256"]
        or modes[0] == modes[1]
    ):
        raise ValueError("Change either decoding mode or checkpoint, never both")
    for settings in options:
        settings.pop("public_verifier", None)
        if "free" in modes:
            for key in ("candidates", "refinements", "fixed_search_budget"):
                settings.pop(key, None)
    if options[0] != options[1]:
        raise ValueError("Unmatched decoding budgets or protocols")
    n = 1 if "free" in modes else options[0]["candidates"]
    if "free" not in modes and not options[0].get("fixed_search_budget"):
        raise ValueError("Use --fixed-search-budget on both candidate runs")
    # Revisions can differ because the public verifier gives feedback.
    for key in items[0]:
        attempts = [idx[key].get("search", {}).get("attempts", [idx[key]])[:n] for idx in items]
        for i in range(n):
            for field in ("prompt_sha256", "finish_reason", "completion", "generated_tokens"):
                if any(len(seq) != n for seq in attempts) or attempts[0][i][field] != attempts[1][i][field]:
                    raise ValueError("Unmatched original candidates")
    return None


def operating_point(cases, items, target):
    """Choose a dev-only coverage cutoff without ranking on private labels or self-rated confidence."""
    if type(target) not in (float, int) or not 0 < target <= 1:
        raise ValueError("Target coverage must be in (0,1]")
    count = math.ceil(len(cases) * target)
    # Agreement is only an ordering signal. Free decoding has no such signal.
    # Break ties by the public prompt hash, never the ID (which may hash the reference).
    ranked = sorted(
        (
            (
                -item.get("search", {}).get("agreement", 1.0),
                item.get("search", {}).get("attempts", [item])[0]["prompt_sha256"],
                key,
            )
            for key, item in items.items()
            if cases[key]["substantive"]
        )
    )
    if len({p for _, p, _ in ranked}) != len(ranked):
        raise ValueError("Repeated public prompt")
    if count > len(ranked):
        return {"available": len(ranked), "cutoff": None, "risk": None, "selected": []}
    point, digest, _ = ranked[count - 1]
    selected = [key for _, _, key in ranked[:count]]
    return {
        "available": len(ranked),
        "cutoff": {"min_agreement": -point, "last_tied_prompt_sha256": digest},
        "selected": selected,
        "risk": sum(cases[k]["factual_error"] for k in selected) / count,
        "coverage": count / len(cases),
    }


def _risk_interval(cases, points):
    # Different questions can be selected by each method. Resample the same
    # scenes on both sides and recompute each side's own denominator.
    groups = {c["group_id"]: np.zeros((2, 2), dtype=np.int64) for c in cases[0].values()}
    for side, point in enumerate(points):
        for key in point["selected"]:
            case = cases[side][key]
            groups[case["group_id"]][side] += (int(case["factual_error"]), 1)
    if len(groups) < 2:
        return None
    totals = np.stack(list(groups.values()))
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(100):
        sample = totals[rng.integers(len(totals), size=(50, len(totals)))].sum(axis=1)
        ok = sample[:, :, 1].min(axis=1) > 0
        risk = sample[ok, :, 0] / sample[ok, :, 1]
        differences.extend(risk[:, 1] - risk[:, 0])
    if not differences:
        return None
    return {"valid_resamples": len(differences), "ci95": np.quantile(differences, [0.025, 0.975]).tolist()}


def compare(rows, digest, baseline, candidate, target):
    if not rows or any(row["split"] != "dev" for row in rows):
        raise ValueError("Coverage calibration is restricted to dev")
    reports = (baseline, candidate)
    cases, items = zip(*(_validated(r, rows, digest) for r in reports))
    if cases[0].keys() != cases[1].keys():
        raise ValueError("Missing, duplicate or unmatched IDs")
    regression = _compatible(*reports, items)
    pairs = [(a, cases[1][k]) for k, a in cases[0].items()]

    def measure(field, subset=None):
        selected = [(a, b) for a, b in pairs if subset is None or a[subset]]
        if not selected:
            return None
        return paired_stats([(a[field], b[field]) for a, b in selected], [a["group_id"] for a, _ in selected])

    metrics = {
        "answerable_accuracy": measure("correct", "answerable"),
        "coverage": measure("substantive"),
        "missing_fabrication": measure("unsupported", "missing"),
        "false_refusal": measure("refused", "answerable"),
        "undetermined": measure("undecided"),
        "strict_accuracy": measure("correct"),
    }
    grouped = defaultdict(dict)
    for a, b in pairs:
        if a["task"] == "fact_binding":
            grouped[a["group_id"]][a["skill"]] = (a["correct"], b["correct"])
    if grouped:
        for name, skills in (
            ("original_swap", ("original", "swapped")),
            ("group_all_correct", ("original", "swapped", "irrelevant", "missing")),
        ):
            metrics[name] = paired_stats(
                [[all(group[s][i] for s in skills) for i in range(2)] for group in grouped.values()]
            )
    points = [operating_point(c, idx, target) for c, idx in zip(cases, items)]
    matched = all(p["risk"] is not None for p in points)
    return {
        "protocols": [r["protocol"]["run_sha256"] for r in reports],
        "paired": metrics,
        "regression": regression,
        "target_coverage": target,
        "operating_points": points,
        "comparable": matched,
        "risk_delta": points[1]["risk"] - points[0]["risk"] if matched else None,
        "risk_bootstrap": _risk_interval(cases, points) if matched else None,
        "pending_review": any(r["factuality"]["final"]["undecided"] for r in reports),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for arg in ("suite", "baseline", "candidate", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--target-coverage", required=True, type=float)
    args = p.parse_args(argv)
    inputs = [path.read_bytes() for path in (args.baseline, args.candidate)]
    before, after = map(parse_training_row, inputs)
    digest = before["protocol"]["suite_sha256"]
    result = compare(load_rows(args.suite, digest), digest, before, after, args.target_coverage)
    publish(args.output, dict(result, inputs_sha256=[sha256(raw).hexdigest() for raw in inputs]))


if __name__ == "__main__":
    main()
