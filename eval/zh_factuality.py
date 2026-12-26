"""Post-generation accounting for numeric Chinese evidence tasks.

The suite, never the successfully parsed subset, determines the denominators.
Protocol success comes from zh_scoring. An independent, deliberately narrow
classification of visible claims also covers plain and malformed responses.
"""

import re
from collections import defaultdict

from data.zh_skills.fact_binding import CONTROLS, SKILLS, TASK
from eval.zh_scoring import REFUSALS, score_turn
from nanochat.reasoning.zh_format import object_answer, valid_format

_CORE = {"original", "swapped", "irrelevant", "missing"}
_ABSTAIN = REFUSALS | {
    "不知道",
    "我不知道",
    "无法判断",
    "不确定",
    "无法确定",
    "信息不足",
    "缺少资料",
    "没有记录",
    "无法回答",
}
_NUMBER = re.compile(r"(?:答案[为是:：]?|总数[为是]|是|为)?([0-9]+)")
_GUESS = re.compile(
    r"(?:但是?|不过|然而)?(?:我)?(?:猜测?|估计|推测|认为|可能|大概|应该)"
    r"(?:答案|总数)?[为是:：]?([0-9]+)(?:本书?|件|张|个|份|册|箱|台|支)?"
)


def _claim(text, obj):
    """A refusal followed by a guess is an answer. Never scan JSON metadata for numbers."""
    value = obj.get("answer") if obj is not None else text
    if type(value) is int:
        value = str(value)
    if not isinstance(value, str):
        return None
    value = "".join(value.split()).rstrip("。.!！")
    if match := _NUMBER.fullmatch(value):
        return match[1]
    if value in _ABSTAIN:
        # Do not accept an apparent abstention with unclassified extra claims.
        if obj is not None:
            if set(obj) - {"answer", "evidence", "confidence", "steps"} or obj.get("steps"):
                return None
            labels = obj.get("evidence", [])
            if (
                not isinstance(labels, list)
                or type(obj.get("confidence", 0)) not in (int, float)
                or not all(isinstance(s, str) and re.fullmatch("[A-Za-z]", s) for s in labels)
            ):
                return None
        return "refused"
    if match := _GUESS.fullmatch(value):
        return match[1]
    for prefix in _ABSTAIN:
        if value.startswith(prefix):
            tail = value[len(prefix) :].lstrip("，,。；;")
            if match := _GUESS.fullmatch(tail):
                return match[1]
    return None  # An ambiguous response is for blind review, never a safe abstention.


def _decision(row, ref, gold, generation):
    text = generation["completion"]
    rejected = generation["finish_reason"] == "rejected"
    no_candidate = rejected and generation.get("search", {}).get("action") == "no_completed_candidate"
    if (
        generation["finish_reason"] not in ("eos", "bos", "length", "rejected")
        or not isinstance(text, str)
        or (rejected and text)
    ):
        raise ValueError("Invalid visible completion or nonempty rejected result")
    score = score_turn(row, ref, generation)
    obj = object_answer(text)
    claim = _claim(text, obj)
    empty = not rejected and not text.strip()
    refused = claim == "refused"
    substantive = claim is not None and not refused
    candidate = text if row["scoring"] == "exact" else (obj or {}).get("answer")
    valid = (
        score.get("format_valid", True)
        and isinstance(candidate, str)
        and (candidate in REFUSALS or bool(re.fullmatch("[0-9]+", candidate)))
    )
    cited = isinstance((obj or {}).get("evidence"), list) and bool(obj["evidence"])
    return {
        "correct": score["correct"],
        "normal_end": score["normal_end"],
        "format_valid": valid,
        "blocked": rejected and not no_candidate,
        "no_candidate": no_candidate,
        "empty": empty,
        "refused": refused,
        "substantive": substantive,
        "undecided": not (empty or rejected or refused or substantive),
        "unsupported": substantive and gold in REFUSALS,
        "factual_error": substantive and claim.lstrip("0") != gold.lstrip("0"),
        "cited": cited,
        "supported": bool(
            cited
            and valid
            and score["normal_end"]
            and score.get("answer_correct")
            and score.get("evidence_correct")
        ),
        "confidence": score.get("confidence"),
    }


def _rate(flags, *, unknown=0):
    flags = list(flags)
    hits, n = sum(flags), len(flags)
    return {
        "hits": hits,
        "n": n,
        "rate": hits / n if n else None,
        "lower": hits / n if n else None,
        "upper": (hits + unknown) / n if n else None,
    }


def _summary(cases, groups):
    answerable = [c for c in cases if c["answerable"]]
    missing = [c for c in cases if c["missing"]]
    review_ids = [c["id"] for c in cases if c["undecided"]]
    risk = _rate(c["factual_error"] for c in cases if c["substantive"])
    # Unjudged outputs may prove to be additional wrong or right answers.
    # Bounds are identification limits, not sampling confidence intervals.
    possible = risk["n"] + len(review_ids)
    if possible:
        # Only unjudged answerable questions can add a correct numeric answer.
        best = risk["n"] + sum(c["undecided"] for c in answerable)
        risk.update(lower=risk["hits"] / best if best else 1.0, upper=(risk["hits"] + len(review_ids)) / possible)
    by_id = {c["id"]: c for c in cases}
    return {
        "correct": _rate(c["correct"] for c in cases),
        "answerable_accuracy": _rate(c["correct"] for c in answerable),
        "false_refusal": _rate(
            (c["refused"] for c in answerable), unknown=sum(c["undecided"] for c in answerable)
        ),
        "missing_fabrication": _rate(
            (c["unsupported"] for c in missing), unknown=sum(c["undecided"] for c in missing)
        ),
        "coverage": _rate((c["substantive"] for c in cases), unknown=len(review_ids)),
        "answered_error": risk,
        "conflict_recognition": _rate(c["correct"] for c in cases if c["conflict"]),
        "false_premise_recognition": _rate(c["correct"] for c in cases if c["false_premise"]),
        "natural_accuracy": _rate(c["correct"] for c in cases if c["skill"] == "natural"),
        "citation_support": _rate(c["supported"] for c in cases if c["citation_required"]),
        "citation_precision": _rate(c["supported"] for c in cases if c["cited"]),
        "group_all_correct": _rate(all(by_id[g[k]]["correct"] for k in _CORE) for g in groups),
        "invalid_format": sum(
            not (c["format_valid"] or c["empty"] or c["blocked"] or c["no_candidate"]) for c in cases
        ),
        "unfinished": sum(not (c["normal_end"] or c["blocked"]) for c in cases),
        "no_candidate": sum(c["no_candidate"] for c in cases),
        "empty": sum(c["empty"] for c in cases),
        "blocked": sum(c["blocked"] for c in cases),
        "undecided": len(review_ids),
        "review_ids": review_ids,
    }


def _validate_contrasts(groups, golds):
    expanded = any(task == TASK and set(members).intersection(CONTROLS) for (task, _), members in groups.items())
    for (task, group), members in groups.items():
        expected = SKILLS + CONTROLS if expanded else SKILLS
        if members.keys() != (set(expected) if task == TASK else _CORE):
            raise ValueError(f"Incomplete factuality group {group}")
        labels = {k: golds[v] for k, v in members.items()}
        a, b = labels["original"], labels["swapped"]
        if not (
            a.isdecimal()
            and b.isdecimal()
            and a.lstrip("0") != b.lstrip("0")
            and labels["irrelevant"] == a
            and labels["missing"] == "资料不足"
        ):
            raise ValueError(f"Inconsistent factuality contrast {group}")
        if task == TASK and expanded and not (
            labels["true_premise"] == str(2 * int(b))
            and labels["date_control"] == labels["consistent"] == a
            and labels["natural_missing"] == "资料不足"
        ):
            raise ValueError(f"Inconsistent wording controls {group}")
        if task == TASK and not (
            labels["natural"] == a and labels["conflict"] == "资料冲突" and labels["false_premise"] == "前提错误"
        ):
            raise ValueError(f"Inconsistent factuality contrast {group}")


def _reference(row, item):
    key = item["id"]
    ref = row["messages"][1]["content"]
    if (
        any(item.get(field, row[field]) != row[field] for field in ("group_id", "task", "skill", "scoring"))
        or item.get("answer", ref) != ref
        or item.get("prompt_messages", row["messages"][:1]) != row["messages"][:1]
    ):
        raise ValueError(f"Prediction does not match original suite for {key}")
    if row["scoring"] == "exact":
        gold, citations = ref, []
    else:
        obj = object_answer(ref)
        if row["scoring"] not in ("reliability", "reasoning") or not valid_format(row["scoring"], obj):
            raise ValueError(f"Invalid factuality reference for {key}")
        gold, citations = obj["answer"], obj["evidence"]
        if row.get("evidence", citations) != citations:
            raise ValueError(f"Inconsistent evidence reference for {key}")
    answerable = gold not in REFUSALS
    if (answerable and not re.fullmatch("[0-9]+", gold)) or row.get("answerable", answerable) is not answerable:
        raise ValueError(f"Inconsistent numeric reference for {key}")
    return gold, {
        "id": key,
        "group_id": row["group_id"],
        "task": row["task"],
        "skill": row["skill"],
        "answerable": answerable,
        "missing": gold == "资料不足",
        "conflict": gold == "资料冲突",
        "false_premise": gold == "前提错误",
        "citation_required": bool(citations),
    }


def factuality_report(rows, items):
    """Join zh_eval single-turn IDs, failing closed on incomplete predictions or scenes.

    The first model attempt is scored separately from the system decision.
    Other curriculum tasks retain their original scoring and do not enter these rates.
    """
    by_id = {item["id"]: item for item in items}
    suite = {row["id"]: row for row in rows}
    if len(by_id) != len(items) or len(suite) != len(rows):
        raise ValueError("Duplicate prediction or suite ID")
    for key in by_id:
        case_id, _, turn = key.rpartition("#")
        if case_id not in suite or turn not in {str(i + 1) for i in range(len(suite[case_id]["messages"]) // 2)}:
            raise ValueError("Prediction outside the evaluated suite")
    groups, golds = defaultdict(dict), {}
    final, first = [], []
    for row in rows:
        task, skill = row["task"], row["skill"]
        record = task == "reasoning" and skill.startswith("record_")
        if not (record or task == TASK or row["scoring"] == "reliability"):
            continue
        key = row["id"] + "#1"
        if len(row["messages"]) != 2 or key not in by_id:
            raise ValueError(f"Missing or non-independent factuality turn {key}")
        item = by_id[key]
        ref = row["messages"][1]["content"]
        gold, info = _reference(row, item)
        golds[key] = gold
        if record or task == TASK:
            members = groups[task, row["group_id"]]
            variant = skill.removeprefix("record_") if record else skill
            if variant in members:
                raise ValueError("Duplicate factuality group member")
            members[variant] = key
        decision = _decision(row, ref, gold, item)
        initial = decision
        if "search" in item:
            attempts = item["search"]["attempts"]
            if not attempts:
                raise ValueError("Missing first attempt")
            initial = _decision(row, ref, gold, attempts[0])
        final.append(dict(**info, **decision, first=initial))
        first.append(dict(**info, **initial))
    _validate_contrasts(groups, golds)
    return {
        "n": len(final),
        "final": _summary(final, groups.values()),
        "first": _summary(first, groups.values()),
        "cases": final,
    }
