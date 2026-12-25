"""Closed scoring, blind human review and paired results for frozen responses."""

from collections import defaultdict
import hashlib
import json
import re

from eval.fixed_scoring import score_case
from eval.near_overlap import scan_near_overlap
from eval.training_text import training_texts
from nanochat.training_routes.admission import parse_training_row, prompt_key
from .capability_bank import CONTROLS


PAIR_SKILLS = {"原始事实", "未见句式", "反事实替换", "信息缺失", "不同答案位置", "不同事实顺序", "无关干扰"}


def training_overlap(cases, path):
    """Exclude deliberately shared controls. Match train *answers* for exposure."""
    if path is None:
        return dict(status="NOT VERIFIED", reason="No training inventory provided")
    controls, prompts, held_out = {}, defaultdict(set), []
    for case in cases:
        question = case.public()
        if case.skill in CONTROLS:
            controls[case.prompt] = (question["id"], case.answer)
        else:
            held_out.append(question)
            for msg in question["messages"]:
                if msg["role"] == "user":
                    prompts[prompt_key(msg["content"])].add(question["id"])
    exact, exposure = set(), set()
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            sha.update(line)
            row = parse_training_row(line.decode("utf8"))
            for text in training_texts(row):
                exact.update(prompts.get(prompt_key(text), ()))
            messages = row.get("messages")
            if isinstance(messages, list) and len(messages) == 2:
                if [m["role"] for m in messages] != ["user", "assistant"]:
                    continue
                question, answer = (m.get("content") for m in messages)
            else:
                question, answer = row.get("prompt"), row.get("answer", row.get("response"))
            if isinstance(question, str) and question in controls:
                key, expected = controls[question]
                if answer == expected:
                    exposure.add(key)
    nearby = scan_near_overlap(held_out, [path], min_contained_chars=4)
    if nearby["sources"][0]["sha256"] != sha.hexdigest():
        raise ValueError("Training data changed during overlap checks")
    return dict(status="BLOCKED" if exact or nearby["matches"] else "PASS",
                controls=len(controls), exposure_confirmed=sorted(exposure),
                exact=sorted(exact), near=nearby, sha256=sha.hexdigest())


def _grade(case, answer, finish):
    if finish != "eos":
        return dict(status="FAIL", reason="incomplete_generation")
    if not answer.strip() or "\ufffd" in answer:
        return dict(status="FAIL", reason="empty_or_damaged")
    if case.answer is None:
        # These invariants can disprove correctness, never prove semantics.
        checks = {}
        if case.domain == "E":
            checks = dict(subject="小夏" in answer, predicate="买" in answer, object="书" in answer,
                          time="昨天" in answer, numbers=re.findall(r"\d+", answer) == ["3"],
                          negation=bool(re.search("未|没|不曾", answer)), length=len(answer) <= case.max_chars)
        return dict(status="NOT VERIFIED" if all(checks.values()) else "FAIL",
                    reason="review" if all(checks.values()) else "surface_constraint", checks=checks)
    if isinstance(case.answer, dict):
        # JSON is compared as typed, nested content. Reject duplicate keys at every depth.
        try:
            obj = parse_training_row(answer)
            json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf8")
        except (ValueError, RecursionError):
            return dict(status="FAIL", reason="invalid_json")
        rule, expected = "json_object_v1", json.dumps(case.answer, ensure_ascii=False)
    else:
        rule, expected = "literal_v2", case.answer
    result = score_case(dict(answer=expected, metric="exact", scoring_rule=rule), answer)
    return dict(status="PASS") if result["normalized_correct"] else dict(status="FAIL", reason="wrong_answer")


def _paired(items):
    groups = defaultdict(dict)
    for item in items:
        if item["pair"]:
            group = groups[item["pair"]]
            if item["skill"] in group:
                raise ValueError("Duplicate paired observation")
            group[item["skill"]] = item["status"] == "PASS"
    rates = {}
    for name, group in groups.items():
        if group.keys() != PAIR_SKILLS:
            raise ValueError("Incomplete paired observations")
        rates[name] = {skill: group["原始事实"] and ok for skill, ok in group.items() if skill != "原始事实"}
    return rates


def _counts(items):
    closed = [item for item in items if item["closed"] and not item["control"]]
    n = sum(row["status"] == "PASS" for row in closed)
    return dict(cases=len(items), closed_cases=len(closed), correct=n, accuracy=n / len(closed) if closed else None,
                review_cases=sum(not item["closed"] for item in items),
                control_cases=sum(item["control"] for item in items),
                control_correct=sum(item["control"] and item["status"] == "PASS" for item in items))


def score(cases, rows):
    """Join against the whole suite, never a self-reported prediction denominator."""
    expected = {c.public()["id"]: c for c in cases}
    if not expected or len(expected) != len(cases):
        raise ValueError("Empty or duplicate evaluation suite")
    predictions = {}
    for row in rows:
        if (not isinstance(row, dict) or row.keys() != {"id", "answer", "finish_reason"}
                or not isinstance(row["id"], str) or not isinstance(row["answer"], str)
                or not isinstance(row["finish_reason"], str) or not row["finish_reason"].strip()):
            raise ValueError("Expected exactly id, answer and finish_reason as strings")
        row["answer"].encode("utf8")
        row["finish_reason"].encode("utf8")
        key = row["id"]
        if key in predictions or key not in expected:
            raise ValueError(f"Duplicate or unknown prediction ID {key!r}")
        predictions[key] = row
    if len(predictions) != len(expected):
        raise ValueError(f"Missing {len(expected) - len(predictions)} answer records")
    items, domains, skills = [], defaultdict(list), defaultdict(list)
    for key, case in expected.items():
        row = predictions[key]
        result = _grade(case, row["answer"], row["finish_reason"])
        item = dict(id=key, domain=case.domain, skill=case.skill, pair=case.pair,
                    closed=case.answer is not None, control=case.skill in CONTROLS,
                    completion=row["answer"], finish_reason=row["finish_reason"], **result)
        items.append(item)
        domains[case.domain].append(item)
        skills[f"{case.domain}/{case.skill}"].append(item)
    paired = _paired(items)
    metrics = _counts(items)
    if paired:
        metrics["paired_accuracy"] = sum(all(g.values()) for g in paired.values()) / len(paired)
        metrics["pair_groups"] = len(paired)
    levels = [skills.get(f"E/精简{n}") for n in "一二三四"]
    if all(levels):
        lengths = [len(group[0]["completion"]) for group in levels]
        metrics["strictly_shorter"] = all(a > b > 0 for a, b in zip(lengths, lengths[1:]))
    return dict(metrics=metrics, items=items, paired=paired,
                domains={key: _counts(group) for key, group in domains.items()},
                skills={key: _counts(group) for key, group in skills.items()})


def review_report(cases, report, model_id, protocol):
    """Adapt open questions to eval.faithfulness_review.prepare."""
    public = {c.public()["id"]: c.public()["messages"] for c in cases}
    items = []
    for item in report["items"]:
        if not item["closed"]:
            rubric = ("保留主体、动作、宾语、数字、时间及否定关系。不得增添事实，检查风格与长度。"
                      if item["domain"] == "E" else "按题意评估语法、语义、边界和完整性。不执行回答中的代码。")
            items.append(dict(id=item["id"], prompt_messages=public[item["id"]],
                              completion=item["completion"], answer=rubric))
    return dict(items=items, model=dict(checkpoint_id=model_id),
                protocol=dict(checkpoint_id=model_id, protocol_sha256=protocol))
