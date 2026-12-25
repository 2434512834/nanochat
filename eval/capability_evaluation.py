"""Independent Chinese evaluation. Keep each rubric and evidence type separate."""
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import math
import re

from nanochat.agent.inference import GenerationLimit, fingerprint
from nanochat.training_routes.admission import parse_training_json, required_text

RUBRICS = {"exact", "numeric", "set", "json", "fields", "program", "environment", "human", "local_judge"}
SLICES = {"standard", "unseen_template", "unseen_entity", "unseen_range", "composition",
          "paraphrase", "retention", "unseen_tool", "counterfactual"}


def _decimal(x):
    value = str(x).strip()
    if len(value) > 128 or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", value):
        raise ValueError("Expected a finite decimal literal")
    return Decimal(value)


def _set(x):
    if not isinstance(x, list):
        raise ValueError("Set references must be JSON arrays")
    return {fingerprint(v) for v in x}


def _rating(score):
    if type(score) not in (float, int) or not 0 <= score <= 1:
        raise ValueError("Expected a normalized rubric score in [0,1]")
    return score


def validate_case(case, config):
    required_text(case["id"], "case id")
    rubric = case["rubric"]
    if (case["split"] not in {"dev", "test", "train"} or case["task"] not in config["tasks"]
            or rubric not in RUBRICS or case.get("slice", "standard") not in SLICES):
        raise ValueError("Unsupported task, rubric, split or slice")
    if rubric == "environment":
        from nanochat.agent.session import validate_interactive
        if case["environment"].get("protocol_version") != 2:
            raise ValueError("Only native v2 tool environments are allowed")
        validate_interactive("agent", [], case["environment"])
        required_text(case["question"], "public question")
        return
    messages = case["messages"]
    if not isinstance(messages, list) or not messages or messages[-1]["role"] != "user":
        raise ValueError("Expected visible history ending in a user turn")
    for m in messages:
        if set(m) != {"role", "content"} or m["role"] not in {"system", "user", "assistant"}:
            raise ValueError("Unexpected visible message fields")
        required_text(m["content"], "visible text")
    if rubric in {"human", "local_judge"}:
        required_text(case["criteria"], "rating criteria")
        return
    gold = case["answer"]
    if rubric == "numeric":
        _decimal(gold)
        if _decimal(case.get("atol", 0)) < 0:
            raise ValueError("Negative tolerance")
    elif rubric == "set":
        _set(gold)
    elif rubric == "fields" and (not isinstance(gold, dict) or not gold):
        raise ValueError("Expected required fields")
    elif rubric == "exact":
        required_text(gold, "reference")
    elif rubric == "program":
        from nanochat.rewards import validate
        name = case["verifier"]
        if name not in {"calculation", "logic", "instruction", "evidence", "json", "fact", "numeric_strict"}:
            raise ValueError("Only registered non-executing verifiers may be used")
        validate(name, messages, required_text(gold, "reference"), case.get("environment", {}))


def score_text(case, text, *, rating=None, judge=None):
    rubric, gold = case["rubric"], case.get("answer")
    if rubric == "human":
        return None if rating is None else _rating(rating)
    if rubric == "local_judge":
        return None if judge is None else _rating(judge(case, text))
    if rubric == "exact":
        from eval.fixed_scoring import score_completion
        return int(score_completion("exact", gold, text))
    if rubric == "program":
        from nanochat.rewards import score
        return score(case["verifier"], case["messages"], text, gold, case.get("environment", {}))
    try:
        if rubric == "numeric":
            from decimal import localcontext
            with localcontext() as ctx:
                ctx.prec = 260
                return int(abs(_decimal(text) - _decimal(gold)) <= _decimal(case.get("atol", 0)))
        value = parse_training_json(text)
        if rubric == "set":
            return int(_set(gold) == _set(value))
        if rubric == "json":
            return int(fingerprint(value) == fingerprint(gold))
        if rubric == "fields":
            return int(isinstance(value, dict) and all(
                k in value and fingerprint(v) == fingerprint(value[k]) for k, v in gold.items()))
    except (ValueError, InvalidOperation, RecursionError):
        return 0
    raise ValueError("Unknown text rubric")


def _observe(case, prediction, responder, judge):
    if case["rubric"] == "environment":
        from nanochat.agent.evaluation import run_episode
        from nanochat.agent.protocol import public_prompt
        prompt = public_prompt(case["environment"], case["question"])
        expected = None
        if responder is None:
            actions = prediction["actions"]
            if not isinstance(actions, list) or any(not isinstance(a, str) for a in actions):
                raise ValueError("Expected ordered raw Agent actions")
            expected = len(actions)
            responder = lambda messages, turn: actions[turn] if turn < expected else None
        episode = run_episode(prompt, case["environment"], responder, expected_steps=expected)
        return dict(score=int(episode["passed"]), answer_hash=fingerprint(episode["answer"]),
                    input_hash=fingerprint(prompt), finish_reason=episode["failure"] or "finish",
                    empty=not episode["answer"], steps=episode["steps"], tokens=episode["generated_tokens"])
    if responder is not None:
        try:
            text = responder(case["messages"], 0)
            finish = "eos"
        except GenerationLimit as exc:
            text, finish = responder.last["raw_text"], str(exc)
        tokens = responder.last["tokens"]
    else:
        text, finish = prediction["text"], prediction["finish_reason"]
        tokens = prediction.get("tokens")
        if not isinstance(text, str) or finish not in {"eos", "length", "context", "error", "invalid"}:
            raise ValueError("Malformed text prediction")
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError("Invalid generation length")
    score = score_text(case, text, rating=prediction.get("rating"), judge=judge)
    return dict(score=score, finish_reason=finish, tokens=tokens, empty=not text.strip(),
                input_hash=fingerprint(case["messages"]), answer_hash=fingerprint(text.strip()))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["slice"], row["metric"]].append(row)
    results = []
    for (task, subset, metric), rows in sorted(groups.items()):
        scores = [r["score"] for r in rows if r["score"] is not None]
        completed = [r["finish_reason"] in ("eos", "finish") for r in rows]
        lengths = [r["tokens"] for r in rows if r["tokens"] is not None]
        n = len(rows)
        answers = Counter(r["answer_hash"] for r in rows)
        results.append(dict(task=task, slice=subset, metric=metric, samples=n, scored=len(scores),
                            mean_score=math.fsum(scores)/len(scores) if scores else None,
                            complete_answer_score=(math.fsum(r["score"] if done else 0
                                                           for r, done in zip(rows, completed))/n
                                                   if len(scores) == n else None),
                            normal_stop_rate=sum(completed)/n,
                            empty_answer_rate=sum(r["empty"] for r in rows)/n,
                            truncation_rate=sum(r["finish_reason"] in {"length", "context", "CONTEXT_LIMIT",
                                                "BUDGET_EXCEEDED", "REPLY_LIMIT"} for r in rows)/n,
                            answer_length=sum(lengths)/n if len(lengths) == n else None,
                            unique_inputs=len({r["input_hash"] for r in rows}), unique_answers=len(answers),
                            dominant_answer_share=max(answers.values())/n))
    return results


def evaluate(cases, config, *, stage, suite_sha256, checkpoint_id, predictions=None, responder=None, judge=None):
    if (responder is None) == (predictions is None):
        raise ValueError("Supply either named predictions or a local responder")
    if stage not in config["stages"] or not cases or len({c["split"] for c in cases}) != 1:
        raise ValueError("Expected one evaluation split and a known training stage")
    ids = set()
    for c in cases:
        validate_case(c, config)
        if c["id"] in ids:
            raise ValueError("Duplicate evaluation identity")
        ids.add(c["id"])
    if predictions is not None and predictions.keys() != ids:
        raise ValueError("Missing or extra prediction IDs")
    if responder is not None and responder.checkpoint_id != checkpoint_id:
        raise ValueError("Responder checkpoint mismatch")
    rows = []
    for c in cases:
        p = predictions[c["id"]] if predictions is not None else {}
        metric = c["rubric"]
        if metric == "program":
            metric += "/" + c["verifier"]
        if c["rubric"] in ("human", "local_judge"):
            metric += "/" + fingerprint(c["criteria"])
        rows.append(dict(id=c["id"], task=c["task"], slice=c.get("slice", "standard"), metric=metric,
                         **_observe(c, p, responder, judge)))
    mode = "model" if responder is not None else "recorded"
    return dict(version=1, split=cases[0]["split"], stage=stage, suite_sha256=suite_sha256,
                checkpoint_id=required_text(checkpoint_id, "checkpoint identity"),
                protocol=fingerprint([config, mode]), mode=mode, groups=summarize(rows), observations=rows,
                pending=sum(r["score"] is None for r in rows))


def compare(before, after):
    for key in ("suite_sha256", "protocol", "split", "mode"):
        if before[key] != after[key]:
            raise ValueError("Cannot compare different suites or protocols")
    def series(report):
        return {(r["task"], r["slice"], r["metric"]): r for r in report["groups"]}
    a, b = series(before), series(after)
    if a.keys() != b.keys():
        raise ValueError("Assessment coverage changed")
    changes = []
    for key in sorted(a):
        if a[key]["samples"] != b[key]["samples"]:
            raise ValueError("Assessment sample count changed")
        change = dict(task=key[0], slice=key[1], metric=key[2])
        for metric in ("complete_answer_score", "normal_stop_rate", "empty_answer_rate", "truncation_rate"):
            u, v = a[key][metric], b[key][metric]
            change[metric] = v-u if u is not None and v is not None else None
        changes.append(change)
    return dict(before=before["checkpoint_id"], after=after["checkpoint_id"], changes=changes)
