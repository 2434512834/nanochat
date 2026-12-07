"""Validate independent opinions and evaluate corpus review gates."""

from collections import Counter, defaultdict

from data.base.semantic_dialogue_audit import VERDICTS, agreement
from nanochat.fingerprints import canonical_json_sha256


def validate_reviews(rows, bundle, reviewer, dimensions, *, require_all=False, adjudication=False):
    identifiers = {row["sample_id"] for row in bundle["samples"]}
    result = {}
    for row in rows:
        if (not isinstance(row, dict) or row.get("reviewer_id") != reviewer
                or row.get("sample_fingerprint") != bundle["report_fingerprint"]):
            raise ValueError("reviewer or review sample identity mismatch")
        key = row.get("sample_id")
        if not isinstance(key, str) or key not in identifiers or key in result:
            raise ValueError("unknown or duplicate review sample ID")
        checks = row.get("checks")
        if (not isinstance(checks, dict) or not checks or checks.keys() - set(dimensions)
                or (require_all and checks.keys() != set(dimensions))):
            raise ValueError("invalid or incomplete review dimensions")
        for value in checks.values():
            if (not isinstance(value, dict) or value.keys() - {"verdict", "reason", "error_category",
                    "evidence", "confidence", "score"} or value.get("verdict") not in VERDICTS):
                raise ValueError("invalid verdict structure")
            for field in ("reason", "error_category", "evidence"):
                if field in value and (not isinstance(value[field], str) or not value[field].strip()):
                    raise ValueError(f"{field} must be nonempty text")
            if (adjudication or value["verdict"] != "pass") and "reason" not in value:
                raise ValueError("adjudication and non-pass verdicts require a reason")
            if value["verdict"] == "flag" and "error_category" not in value:
                raise ValueError("flag verdicts require an error category")
            for field, low, high in (("confidence", 0, 1), ("score", 1, 5)):
                if field in value and (type(value[field]) not in (int, float) or not low <= value[field] <= high):
                    raise ValueError(f"{field} must be in [{low}, {high}]")
        result[key] = checks
    if not result:
        raise ValueError("submission contains no review results")
    return result


def paired_agreements(ai, human, dimensions):
    def group(first, second=None):
        pairings = agreement(first if second is None else first | second, dimensions)
        if second is not None:
            pairings = [pair for pair in pairings if pair["reviewer_a"] in first and pair["reviewer_b"] in second]
        return pairings
    return {"ai": group(ai), "human": group(human), "cross": group(ai, human)}


def evaluate(bundle, config, submissions):
    groups = config["reviewers"]
    dimensions = config["review"]["dimensions"]
    gate = config["quality_gate"]
    samples = bundle["samples"]
    strata = defaultdict(list)
    for row in samples:
        strata[canonical_json_sha256(row["stratum"])].append(row["sample_id"])
    targets = {canonical_json_sha256({key: value for key, value in row.items() if key not in {"population", "selected"}}): row
               for row in bundle["strata"]}
    if strata.keys() != targets.keys() or not strata:
        raise ValueError("sample and strata differ or sample is empty")

    def plain(names, ids):
        return {name: {key: {field: value["verdict"] for field, value in checks.items()}
                       for key, checks in submissions.get(name, {}).items() if key in ids}
                for name in names if name in submissions}

    def opinions(names, key, field):
        return [submissions[name][key][field]["verdict"] for name in names
                if field in submissions.get(name, {}).get(key, {})]

    final = {}
    disputes = []
    failures = []
    cells = []
    weighted = {field: Counter() for field in dimensions}
    for stratum_key, identifiers in strata.items():
        target = targets[stratum_key]
        count = len(identifiers)
        if count != target["selected"] or target["population"] < count:
            raise ValueError("stratum population or selected count is inconsistent")
        weight = target["population"] / count
        ids = set(identifiers)
        pairs = paired_agreements(plain(groups["ai"], ids), plain(groups["human"], ids), dimensions)
        checks = {}
        for field in dimensions:
            tally = Counter()
            adequate = pending = ai_covered = human_covered = 0
            for key in identifiers:
                ai = opinions(groups["ai"], key, field)
                human = opinions(groups["human"], key, field)
                ai_enough = len(ai) >= config["review"]["min_ai"]
                human_enough = len(human) >= config["review"]["min_human"]
                ai_covered += ai_enough
                human_covered += human_enough
                enough = ai_enough and human_enough
                adequate += enough
                adjudicated = [(name, submissions[name][key][field]) for name in groups["adjudicator"]
                               if field in submissions.get(name, {}).get(key, {})]
                if not enough:
                    if adjudicated:
                        raise ValueError("adjudication requires enough independent reviews first")
                    continue
                disputed = any(verdict != "pass" for verdict in ai + human)
                if len(adjudicated) > 1 or (adjudicated and not disputed):
                    raise ValueError("duplicate or unsolicited adjudication")
                if disputed:
                    disputes.append({"sample_id": key, "dimension": field, "resolved": bool(adjudicated)})
                if adjudicated:
                    adjudicator, detail = adjudicated[0]
                    verdict = detail["verdict"]
                    resolution = {**detail, "adjudicator_id": adjudicator}
                elif disputed and gate["require_adjudication"]:
                    pending += 1
                    continue
                else:
                    verdict = human[0] if len(set(human)) == 1 else "uncertain"
                    resolution = {"verdict": verdict, "source": "human_consensus"}
                final.setdefault(key, {})[field] = resolution
                tally[verdict] += 1
            decided = sum(tally.values())
            ratios = {label: tally[label] / decided if decided else None for label in VERDICTS}
            failed = []
            if adequate / count < gate["min_coverage"] or not decided:
                failed.append("insufficient_coverage")
            if ai_covered / count < gate["min_coverage"]:
                failed.append("insufficient_ai_reviewers")
            if human_covered / count < gate["min_coverage"]:
                failed.append("insufficient_human_reviewers")
            for group in ("ai", "human", "cross"):
                agreement_values = [item["checks"][field]["raw_agreement"] for item in pairs[group]]
                threshold = gate[f"min_{group}_agreement"]
                if threshold and (not agreement_values or any(x is None or x < threshold for x in agreement_values)):
                    failed.append(f"insufficient_{group}_agreement")
            if pending:
                failed.append("pending_adjudication")
            for verdict in ("flag", "uncertain"):
                if ratios[verdict] is not None and ratios[verdict] > gate[f"max_{verdict}_ratio"]:
                    failed.append(f"excessive_{verdict}_ratio")
            checks[field] = {"coverage": adequate / count, "decided": decided,
                             "counts": dict(tally), "ratios": ratios, "failures": failed}
            if failed:
                failures.append({"stratum": stratum_key, "dimension": field, "reasons": failed})
            weighted[field].update({label: tally[label] * weight for label in VERDICTS})
            weighted[field]["population"] += target["population"]
        cells.append({**target, "sampling_weight": weight, "checks": checks, "agreement": pairs})
    gold_metrics = {}
    for name in groups["ai"]:
        per_dimension = {}
        for field in dimensions:
            counts = Counter()
            for key, checks in final.items():
                gold = checks.get(field, {})
                predicted = submissions.get(name, {}).get(key, {}).get(field, {}).get("verdict")
                if "adjudicator_id" not in gold or gold["verdict"] == "uncertain":
                    continue
                counts["gold_examples"] += 1
                if predicted in {"pass", "flag"}:
                    counts["comparable"] += 1
                    counts["false_positive"] += predicted == "flag" and gold["verdict"] == "pass"
                    counts["false_negative"] += predicted == "pass" and gold["verdict"] == "flag"
                    counts["true_positive"] += predicted == "flag" and gold["verdict"] == "flag"
                    counts["true_negative"] += predicted == "pass" and gold["verdict"] == "pass"
                else:
                    counts["not_comparable"] += 1
            per_dimension[field] = {metric: counts[metric] for metric in (
                "gold_examples", "comparable", "not_comparable", "true_positive", "true_negative",
                "false_positive", "false_negative",
            )}
        gold_metrics[name] = per_dimension
    return {"status": "accepted" if not failures else "rejected", "strata": cells, "failures": failures,
            "disputes": disputes, "final_results": final, "weighted_counts": dict(weighted),
            "adjudicated_gold": gold_metrics,
            "gold_scope": "adjudicated pass/flag examples only; results are not corpus accuracy estimates",
            "weighted_scope": "eligible indexed population; unresolved weight remains in population denominator"}
