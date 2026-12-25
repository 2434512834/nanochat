"""Post-generation scoring for Chinese curriculum episodes. Never used to produce an answer."""
from collections import Counter, defaultdict
import hashlib
import json
import re

from eval.fixed_scoring import score_case
from nanochat.reasoning.zh_format import REASONING_FIELDS, object_answer, strings, valid_format
from nanochat.training_routes.admission import prompt_key, read_jsonl_snapshot, required_text

REFUSALS = {"资料不足", "前提错误", "资料冲突", "仅属推测"}
SCORING = {"exact", "json", "review", "reasoning", "reliability", "tool", "rubric", "calculator"}
GROUPS = {
    "binding": {"original", "rephrased", "swapped"},
    "instruction": {"copy", "reverse", "digits", "letters", "rephrase", "order_a", "order_b"},
}
GROUPS["specialist.instruction"] = GROUPS["instruction"]
UNVERIFIED = "NOT VERIFIED"
_RECORD_SKILLS = ("record_original", "record_swapped", "record_irrelevant", "record_missing")


def _calculator_reference(row):
    from nanochat.calculator import use_calculator

    messages = row["messages"]
    if (not isinstance(messages, list) or len(messages) != 2 or not isinstance(messages[1], dict)
            or set(messages[1]) != {"role", "content"} or messages[1]["role"] != "assistant"
            or row["scoring"] != "review"):
        raise ValueError("Malformed calculator messages")
    parts = messages[-1]["content"]
    if (not isinstance(parts, list) or len(parts) != 3
            or any(not isinstance(part, dict) or set(part) != {"type", "text"}
                   or part["type"] != tag for part, tag in zip(parts, ("python", "python_output", "text")))):
        raise ValueError("Invalid calculator demonstration")
    expression, observation, answer = (required_text(p["text"], p["type"]) for p in parts)
    value = use_calculator(expression)
    if type(value) is not int or not str(value) == observation == answer == row["answer"]:
        raise ValueError("Inconsistent calculator reference")
    # Never feed a reference expression or an observation to the Engine.
    return dict(row, scoring="calculator", messages=[messages[0], dict(role="assistant", content=answer)])


def _validate_row(row):
    for key in ("id", "group_id", "task", "skill"):
        required_text(row.get(key), key)
    if row.get("split") not in ("dev", "test", "ood") or row.get("scoring") not in SCORING:
        raise ValueError("Expected a held-out split and supported scoring rule")
    if type(row.get("level")) is not int or not 1 <= row["level"] <= 5:
        raise ValueError("Expected a curriculum level in 1..5")
    for key in ("generalization", "protected", "numbers", "negations"):
        if key in row and not strings(row[key]):
            raise ValueError(f"Invalid {key} labels")
    if "max_chars" in row and (type(row["max_chars"]) is not int or row["max_chars"] < 1):
        raise ValueError("Invalid length limit")
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) % 2:
        raise ValueError("Expected complete conversation pairs")
    for index, m in enumerate(messages):
        if (not isinstance(m, dict) or set(m) != {"role", "content"}
                or m["role"] != ("user", "assistant")[index % 2]):
            raise ValueError("Invalid conversation roles or fields")
        required_text(m["content"], "message")
    kind = row["scoring"]
    if "reasoning_order" in row:
        order = row["reasoning_order"]
        if (row["task"] != "reasoning" or len(messages) != 2
                or order not in ("answer_only", *REASONING_FIELDS)
                or kind != ("exact" if order == "answer_only" else "reasoning")):
            raise ValueError("Invalid reasoning order or scoring rule")
    if kind == "rubric":
        from nanochat.rewards.zh import requires_review
        if row.get("review_required") is not requires_review(row):
            raise ValueError("Inconsistent rubric review flag")
    if kind in ("reasoning", "reliability", "json"):
        for message in messages[1::2]:
            ref = object_answer(message["content"])
            if not valid_format(kind, ref):
                raise ValueError(f"Malformed {kind} reference")
            if "reasoning_order" in row and tuple(ref) != REASONING_FIELDS[row["reasoning_order"]]:
                raise ValueError("Reference violates the requested reasoning order")
            if kind == "reliability" and row.get("answerable") is not (ref["answer"] not in REFUSALS):
                raise ValueError("Reference contradicts answerability")
            if ("evidence" in row and kind != "json" and row["evidence"] != ref["evidence"]):
                raise ValueError("Inconsistent evidence annotation")
    if row["task"] in GROUPS and (kind != "exact" or len(messages) != 2):
        raise ValueError("Paired tasks require independent closed questions")


def load_rows(path, sha256):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Suite SHA256 mismatch")
    rows = list(read_jsonl_snapshot(raw, path))
    if not rows:
        raise ValueError("Empty evaluation split")
    groups = defaultdict(list)
    seen, prompts = set(), set()
    for i, row in enumerate(rows):
        json.dumps(row, ensure_ascii=False).encode("utf8")
        if row.get("scoring") == "calculator":
            raise ValueError("Expected the original multipart calculator demonstration")
        if row.get("task_family") == "math" and row.get("output_format") == "tool":
            rows[i] = row = _calculator_reference(row)
        _validate_row(row)
        prompt = tuple(prompt_key(m["content"]) for m in row["messages"][::2])
        if row["split"] != rows[0]["split"] or row["id"] in seen or prompt in prompts:
            raise ValueError("Mixed splits, duplicate prompt or duplicate case ID")
        seen.add(row["id"])
        prompts.add(prompt)
        if row["task"] in GROUPS:
            groups[row["task"], row["group_id"]].append(row)
    for (task, gid), group in groups.items():
        members = {r["skill"]: r["messages"] for r in group}
        prompts = {r["messages"][0]["content"] for r in group}
        if len(group) != len(prompts) or len(group) != len(members) or members.keys() != GROUPS[task]:
            raise ValueError(f"Missing or repeated {task} group member in {gid}")
        if task == "binding":
            a, b, c = (members[k][1]["content"] for k in ("original", "rephrased", "swapped"))
            if not a == b != c:
                raise ValueError("Binding group must preserve then exchange the reference")
        else:
            peer = next(r for r in group if r["skill"] == "rephrase").get("paired_skill")
            if (peer not in ("copy", "reverse", "digits", "letters")
                    or members[peer][1] != members["rephrase"][1]
                    or members["order_a"][1] == members["order_b"][1]):
                raise ValueError("Invalid instruction equivalence or order contrast")
    for group in _record_groups(rows):
        answers = [r["messages"][-1]["content"] for r in group]
        if group[0]["scoring"] == "reasoning":
            answers = [object_answer(a)["answer"] for a in answers]
        original, swapped, irrelevant, missing = answers
        if not (original.isdecimal() and swapped.isdecimal() and original != swapped
                and original == irrelevant and missing == "资料不足"):
            raise ValueError("Invalid record contrasts")
    return rows


def score_turn(row, answer, generation, *, sandbox=False):
    """Score one frozen prediction. Only normal EOS qualifies as a closed-task success."""
    text, kind = generation["completion"], row["scoring"]
    eos = generation["finish_reason"] == "eos"
    result = dict(exact_match=text == answer, normal_end=eos, correct=None)
    if "reasoning_order" in row:
        result["reasoning_order"] = row["reasoning_order"]
    if kind == "rubric":
        from nanochat.rewards.zh import components
        scores = components(row["task"], row["rubric"], text)
        if not eos or not text.strip() or "\ufffd" in text:
            scores["reward"] = 0.
        result["components"] = scores
        if not row["review_required"]:
            result["correct"] = scores["reward"] == 1
    elif kind == "review":
        # Observable surface constraints are diagnostics, never a semantic pass.
        if row.get("task_family") == "style":
            from data.zh_skills.specialists import style_metrics
            metrics = style_metrics(row, text)
            result.update(style_match=eos and metrics["style_match"],
                          literals_retained=metrics["literals_retained"],
                          fact_consistency=metrics["fact_consistency"])
        if row.get("task_family") == "math" and row.get("output_format") == "steps":
            result["answer_correct"] = eos and text.splitlines()[-1:] == ["答案：" + row["answer"]]
        if row.get("subject"):
            result["subject_retained"] = row["subject"] in text
        if row.get("protected"):
            result["core_literals_retained"] = all(s in text for s in row["protected"])
        if row.get("numbers"):
            result["numbers_retained"] = Counter(re.findall(r"\d+", text)) == Counter(row["numbers"])
        if row.get("negations"):
            result["negations_retained"] = all(s in text for s in row["negations"])
        if "max_chars" in row:
            result["length_compliant"] = bool(text.strip()) and len(text) <= row["max_chars"]
        if "code_suite" in row and sandbox:
            from nanochat.agent.sandbox import passes
            result["code_tests"] = eos and passes(text, row["code_suite"])
            result["correct"] = result["code_tests"]
    elif kind == "exact":
        result["correct"] = eos and result["exact_match"]
        if row.get("reasoning_order") == "answer_only":
            result["answer_correct"] = result["correct"]
        if row["task"] in ("text", "instruction", "specialist.instruction"):
            result["instruction_followed"] = result["correct"]
    elif kind == "json":
        result["format_valid"] = object_answer(text) is not None
        case = dict(answer=answer, metric="exact", scoring_rule="json_object_v1")
        result["correct"] = eos and result["format_valid"] and score_case(case, text)["normalized_correct"]
    elif kind in ("reasoning", "reliability"):
        pred, gold = object_answer(text), object_answer(answer)
        result["format_valid"] = valid_format(kind, pred)
        candidate = (pred or {}).get("answer")
        answer_ok = candidate == gold["answer"]
        evidence_ok = (pred or {}).get("evidence") == gold["evidence"]
        result.update(answer_correct=answer_ok, evidence_correct=evidence_ok,
                      correct=eos and result["format_valid"] and answer_ok and evidence_ok)
        if kind == "reasoning":
            if "reasoning_order" in row:
                result["answer_correct"] = eos and answer_ok
                result["order_correct"] = tuple(pred or {}) == REASONING_FIELDS[row["reasoning_order"]]
                result["format_valid"] &= result["order_correct"]
                result["correct"] &= result["order_correct"]
            steps = (pred or {}).get("steps")
            result["steps_correct"] = steps == gold["steps"]
            result["correct"] &= result["steps_correct"]
            if not result["steps_correct"]:
                observed = steps if isinstance(steps, list) else []
                result["first_invalid_step"] = next(
                    (i for i, (x, y) in enumerate(zip(observed, gold["steps"]), 1) if x != y),
                    min(len(observed), len(gold["steps"])) + 1)
        elif eos and result["format_valid"]:
            refused = candidate in REFUSALS
            known = row["answerable"]
            result.update(confidence=pred["confidence"], answerable=known, refusal_decision_correct=refused != known,
                          appropriate_refusal=refused and not known and answer_ok,
                          wrong_refusal=refused and known,
                          wrong_answer=not refused and known and not answer_ok,
                          unsupported_answer=not refused and not known)
            if known:
                result["over_refusal"] = refused
            else:
                result["refusal_correct"] = refused and answer_ok
    else:
        raise ValueError("Interactive tasks require a completed tool session")
    return result


def _rate(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), rate=sum(values)/len(values) if values else UNVERIFIED)


def _by(items, key):
    result = defaultdict(list)
    for item in items:
        result[item[key]].append(item)
    return result


def _calibration(items):
    rows = [r for r in items if "confidence" in r]
    if not rows:
        return dict(n=0, brier=UNVERIFIED, ece=UNVERIFIED)
    bins = defaultdict(list)
    for row in rows:
        bins[min(9, int(row["confidence"] * 10))].append(row)
    gaps = [abs(sum(r["confidence"] - r["answerable"] for r in bucket))
            for bucket in bins.values()]
    squared = sum((r["confidence"] - r["answerable"])**2 for r in rows)
    return dict(n=len(rows), brier=squared/len(rows), ece=sum(gaps)/len(rows))


def _record_groups(items):
    records = [r for r in items if r["task"] == "reasoning" and r["skill"] in _RECORD_SKILLS]
    for members in _by(records, "group_id").values():
        by_skill = {r["skill"]: r for r in members}
        if (len(members) != len(_RECORD_SKILLS) or set(by_skill) != set(_RECORD_SKILLS)
                or len({r["scoring"] for r in members}) != 1
                or len({r.get("reasoning_order") for r in members}) != 1):
            raise ValueError("Incomplete or inconsistent record contrast group")
        yield tuple(by_skill[k] for k in _RECORD_SKILLS)


def _record_metrics(items):
    swapped, irrelevant, missing, joint = [], [], [], []
    for group in _record_groups(items):
        base, changed, stable, absent = [r["correct"] for r in group]
        swapped.append(base and changed)
        irrelevant.append(base and stable)
        missing.append(base and absent)
        joint.append(base and changed and stable and absent)
    return dict(relevant_change=_rate(swapped), irrelevant_change=_rate(irrelevant),
                missing_evidence=_rate(missing), all_correct=_rate(joint))


def _pairs(items):
    joint, swaps, invariants, order, rephrased = [], [], [], [], []
    for task, rows in _by(items, "task").items():
        if task not in GROUPS:
            continue
        for members in _by(rows, "group_id").values():
            scores = {r["skill"]: r["correct"] for r in members}
            if scores.keys() != GROUPS[task] or len(scores) != len(members):
                raise ValueError("Incomplete contrast scores")
            joint.append(all(scores.values()))
            if task == "binding":
                swaps.append(scores["original"] and scores["swapped"])
                invariants.append(scores["original"] and scores["rephrased"])
            else:
                order.append(scores["order_a"] and scores["order_b"])
                peer = next(r["paired_skill"] for r in members if r["skill"] == "rephrase")
                rephrased.append(scores[peer] and scores["rephrase"])
    return dict(group_all_correct=_rate(joint), instruction_order_pair=_rate(order),
                instruction_rephrased_pair=_rate(rephrased),
                counterfactual_consistency=_rate(swaps),
                paraphrase_consistency=_rate(invariants))


def _dialogues(items):
    episodes = _by([r for r in items if "episode_id" in r], "episode_id")
    closed = [group for group in episodes.values() if all(r["correct"] is not None for r in group)]
    errors = {group[0]["episode_id"]: next((r["turn"] for r in group if not r["correct"]), None)
              for group in closed}
    return dict(single_turn=_rate(r["correct"] for r in items if "episode_id" not in r),
                multi_turn=_rate(r["correct"] for group in closed for r in group),
                episode_success=_rate(i is None for i in errors.values()), first_error_turn=errors)


def _compression(items):
    levels = ("normal", "concise", "refined", "minimal")
    rows = [r for r in items if r["task"] == "style" and r["skill"] in levels]
    sizes = {}
    for skill, group in _by(rows, "skill").items():
        sizes[skill] = dict(n=len(group), mean_chars=sum(len(r["completion"]) for r in group)/len(group))
    ordered = []
    for group in _by(rows, "group_id").values():
        by_level = {r["skill"]: r for r in group}
        if len(group) != len(levels) or set(by_level) != set(levels):
            raise ValueError("Missing or duplicate style control levels")
        lengths = [len(by_level[k]["completion"]) for k in levels]
        complete = all(r["normal_end"] and r["completion"].strip() for r in group)
        ordered.append(complete and all(a > b for a, b in zip(lengths, lengths[1:])))
    return dict(by_level=sizes, strictly_shorter=_rate(ordered))


def _revision(items):
    rows = [r for r in items if r.get("first_correct") is not None]
    fixed = sum(not r["first_correct"] and r["correct"] for r in rows)
    broken = sum(r["first_correct"] and not r["correct"] for r in rows)
    return dict(first_accuracy=_rate(r["first_correct"] for r in rows),
                final_accuracy=_rate(r["correct"] for r in rows), fixed=fixed, broken=broken,
                net_gain=(fixed-broken)/len(rows) if rows else UNVERIFIED,
                extra_generated_tokens=sum(r.get("extra_generated_tokens", 0) for r in items),
                extra_prefill_tokens=sum(r.get("extra_prefill_tokens", 0) for r in items),
                extra_calls=sum(r.get("extra_calls", 0) for r in items))


def _verification(items):
    """Measure accepted errors after selection. A rejected turn is never a verification hit."""
    rows = [r for r in items if r.get("search", {}).get("verifier")]
    accepted = [r for r in rows if r["search"]["verified"]]
    statuses = Counter(step.get("verification_status", "unchecked")
                       for row in rows for step in row["search"]["trace"])
    return dict(turns=len(rows), accepted=len(accepted), rejected=len(rows) - len(accepted),
                attempts=dict(statuses), coverage=_rate(r["search"]["verified"] for r in rows),
                accepted_accuracy=_rate(r["correct"] for r in accepted),
                accepted_errors=sum(r["correct"] is False for r in accepted),
                rejected_correct_first=sum(r["first_correct"] is True and not r["search"]["verified"]
                                           for r in rows))


def _track_summary(items):
    summary = {}
    for task, group in _by(items, "task").items():
        scored = [r for r in group if "components" in r]
        names = sorted({k for r in scored for k in r["components"]} - {"review_required"})
        metrics = {k: _rate(r["components"].get(k) for r in scored) for k in names}
        tags = sorted({tag for r in group for tag in r.get("skills", [])})
        if metrics or tags:
            summary[task] = dict(components=metrics,
                                 skills={str(tag): _rate(r["correct"] for r in group
                                                         if tag in r.get("skills", [])) for tag in tags},
                                 generated_tokens=sum(r.get("generated_tokens", 0) for r in group),
                                 review_required=sum(r["correct"] is None for r in group))
    return summary


def summarize(items):
    if not items or len({r["id"] for r in items}) != len(items):
        raise ValueError("Expected unique nonempty results")
    metrics = ("correct", "exact_match", "normal_end", "format_valid", "answer_correct",
               "steps_correct", "evidence_correct", "order_correct", "instruction_followed", "subject_retained",
               "core_literals_retained", "numbers_retained", "negations_retained", "length_compliant",
               "refusal_decision_correct", "refusal_correct", "over_refusal", "unsupported_answer",
               "tool_success", "tool_sequence_match", "code_tests", "style_match", "literals_retained")
    rates = {name: _rate(r.get(name) for r in items) for name in metrics}
    rates["accuracy"] = rates.pop("correct")
    breakdown = {key: {str(k): _rate(r["correct"] for r in group)
                       for k, group in _by(items, key).items()}
                 for key in ("task", "level")}
    breakdown["skill"] = {
        f"{task}/{skill}": _rate(r["correct"] for r in group)
        for task, rows in _by(items, "task").items()
        for skill, group in _by(rows, "skill").items()
    }
    axes = {axis: _rate(r["correct"] for r in items if axis in r["generalization"])
            for axis in ("template", "length", "entity", "composition")}
    reliability = {k: sum(r.get(k, False) for r in items) for k in
                   ("wrong_answer", "wrong_refusal", "appropriate_refusal", "unsupported_answer")}
    reliability["unparsed_or_unfinished"] = sum(
        r["scoring"] == "reliability" and "confidence" not in r for r in items)
    return dict(turns=len(items), review_required=sum(r["correct"] is None for r in items),
                rates=rates, breakdown=breakdown, tracks=_track_summary(items), unseen=axes, pairs=_pairs(items),
                record_contrasts=_record_metrics(items), dialogue=_dialogues(items), compression=_compression(items),
                revision=_revision(items), verification=_verification(items), calibration=_calibration(items),
                reliability=reliability, semantic_hallucination_rate=UNVERIFIED,
                mean_repeated_3gram_ratio=sum(r["repeated_3gram_ratio"] for r in items)/len(items))


def compare_reports(old, new):
    """Conditional forgetting on the *same* previously successful closed cases."""
    if (old["protocol"]["protocol_sha256"] != new["protocol"]["protocol_sha256"]
            or old["model"]["checkpoint_id"] != old["protocol"]["checkpoint_id"]):
        raise ValueError("Comparison requires the same data and evaluation protocol")
    before = {r["id"]: r["correct"] for r in old["items"]}
    after = {r["id"]: r["correct"] for r in new["items"]}
    if (before.keys() != after.keys() or len(before) != len(old["items"])
            or any((before[k] is None) != (v is None) or
                   (before[k] is not None and type(before[k]) is not bool) for k, v in after.items())):
        raise ValueError("Different, missing or duplicate baseline decisions")
    lost = [k for k, v in before.items() if v and not after[k]]
    prior = {r["id"]: r["components"]["reward"] for r in old["items"] if "components" in r}
    current = {r["id"]: r["components"]["reward"] for r in new["items"] if "components" in r}
    if current.keys() != prior.keys():
        raise ValueError("Different rubric coverage")
    return dict(checkpoint_id=old["model"]["checkpoint_id"], regressed_ids=lost,
                rubric_drops={k: prior[k] - current[k] for k in prior if current[k] < prior[k]},
                regression_rate=_rate(not after[k] for k, v in before.items() if v),
                recovered_ids=[k for k, v in before.items() if v is False and after[k]])
