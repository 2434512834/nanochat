"""Post-generation scoring for Chinese curriculum episodes. Never used to produce an answer."""
from collections import Counter, defaultdict
import hashlib
import json
import re

from eval.fixed_scoring import score_case
from nanochat.training_routes.admission import parse_training_row, prompt_key, read_jsonl_snapshot, required_text

REFUSALS = {"资料不足", "前提错误", "资料冲突", "仅属推测"}
SCORING = {"exact", "json", "review", "reasoning", "reliability", "tool"}
GROUPS = {
    "binding": {"original", "rephrased", "swapped"},
    "instruction": {"copy", "reverse", "digits", "letters", "rephrase", "order_a", "order_b"},
}
UNVERIFIED = "NOT VERIFIED"


def _strings(values):
    return isinstance(values, list) and all(isinstance(x, str) and x.strip() for x in values)


def object_answer(text):
    """Reject duplicate keys, nonfinite numbers and escaped lone surrogates."""
    try:
        value = parse_training_row(text)
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf8")
        return value
    except (ValueError, RecursionError):
        return None


def valid_format(kind, value):
    if not isinstance(value, dict):
        return False
    if kind == "json":
        return True
    answer = value.get("answer")
    if not isinstance(answer, str) or not answer.strip() or not _strings(value.get("evidence")):
        return False
    if kind == "reasoning":
        return set(value) == {"answer", "steps", "evidence"} and _strings(value["steps"])
    confidence = value.get("confidence")
    return (kind == "reliability" and set(value) == {"answer", "confidence", "evidence"}
            and type(confidence) in (int, float) and 0 <= confidence <= 1)


def _validate_row(row):
    for key in ("id", "group_id", "task", "skill"):
        required_text(row.get(key), key)
    if row.get("split") not in ("dev", "test", "ood") or row.get("scoring") not in SCORING:
        raise ValueError("Expected a held-out split and supported scoring rule")
    if type(row.get("level")) is not int or not 1 <= row["level"] <= 5:
        raise ValueError("Expected a curriculum level in 1..5")
    for key in ("generalization", "protected", "numbers", "negations"):
        if key in row and not _strings(row[key]):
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
    if kind in ("reasoning", "reliability", "json"):
        for message in messages[1::2]:
            ref = object_answer(message["content"])
            if not valid_format(kind, ref):
                raise ValueError(f"Malformed {kind} reference")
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
    for row in rows:
        json.dumps(row, ensure_ascii=False).encode("utf8")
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
    return rows


def score_turn(row, answer, generation, *, sandbox=False):
    """Score one frozen prediction. Only normal EOS qualifies as a closed-task success."""
    text, kind = generation["completion"], row["scoring"]
    eos = generation["finish_reason"] == "eos"
    result = dict(exact_match=text == answer, normal_end=eos, correct=None)
    if kind == "review":
        # Observable surface constraints are diagnostics, never a semantic pass.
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
        if row["task"] in ("text", "instruction"):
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


def summarize(items):
    if not items or len({r["id"] for r in items}) != len(items):
        raise ValueError("Expected unique nonempty results")
    metrics = ("correct", "exact_match", "normal_end", "format_valid", "answer_correct",
               "steps_correct", "evidence_correct", "instruction_followed", "subject_retained",
               "core_literals_retained", "numbers_retained", "negations_retained", "length_compliant",
               "refusal_decision_correct", "refusal_correct", "over_refusal", "unsupported_answer",
               "tool_success", "tool_sequence_match", "code_tests")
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
                rates=rates, breakdown=breakdown, unseen=axes, pairs=_pairs(items),
                dialogue=_dialogues(items), compression=_compression(items),
                revision=_revision(items), calibration=_calibration(items),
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
    return dict(checkpoint_id=old["model"]["checkpoint_id"], regressed_ids=lost,
                regression_rate=_rate(not after[k] for k, v in before.items() if v),
                recovered_ids=[k for k, v in before.items() if v is False and after[k]])
