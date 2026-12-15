"""Verify generated derivations with typed operations on trusted task facts."""

import json
import re
import unicodedata

from nanochat.reasoning.arithmetic import (
    METHODS, derivation, exact_divide, integer_answer, plan_for, verification_target, verification_value,
)


VERIFIER_VERSION = "typed-reasoning-verifier-v1"
PROC_NA = "not_applicable"
STEP_ID = re.compile(r"s[1-9][0-9]?")
MAX_ABS_INT = 10 ** 9


def _finish(**updates):
    return {"format_valid": False, "final_answer_correct": False, "process_status": "unverifiable",
            "dependency_status": "unverifiable", "verification_status": PROC_NA,
            "first_error_step": None, "reason_code": "invalid_format", **updates}


def _require_int(value):
    if type(value) is not int or abs(value) > MAX_ABS_INT:
        raise ValueError("integer required")
    return value


def _digits(text):
    if type(text) is not str or len(text) > 256:
        raise ValueError("invalid extraction operand")
    digits = re.findall(r"[0-9]", text)
    if not digits or len(digits) > 9:
        raise ValueError("invalid extraction result")
    return int("".join(digits))


def _reverse_int(value):
    value = _require_int(value)
    if value < 0:
        raise ValueError("reversal must be nonnegative")
    result = 0
    while value:
        value, digit = divmod(value, 10)
        result = 10 * result + digit
    return result


def _compute(op, args, *, arithmetic=False):
    if arithmetic and op in {"abs", "neg"} and len(args) == 1:
        value = _require_int(args[0])
        return abs(value) if op == "abs" else -value
    if arithmetic and op == "div_exact" and len(args) == 2:
        return _require_int(exact_divide(*map(_require_int, args)))
    if op in {"extract_integer", "reverse_digits"} and len(args) == 1:
        return (_digits if op == "extract_integer" else _reverse_int)(args[0])
    if op not in {"add", "mul", "sub"} or len(args) != 2:
        raise ValueError("unknown operation or arity")
    a, b = map(_require_int, args)
    if op == "add":
        return _require_int(a + b)
    if op == "mul":
        return _require_int(a * b)
    return _require_int(a - b)


def _call(op, *args):
    if op in {"add", "mul"}:
        args = sorted(args, key=repr)
    return (op, *args)


def _polynomial(expr):
    if isinstance(expr, str):
        if expr.startswith("fact:"):
            return {(expr,): 1}
        raise ValueError("unknown expression reference")
    op, a, b = expr
    left, right = map(_polynomial, (a, b))
    terms = {}
    if op == "mul":
        for l_key, l_value in left.items():
            for r_key, r_value in right.items():
                key = tuple(sorted((*l_key, *r_key)))
                terms[key] = terms.get(key, 0) + l_value * r_value
    elif op in {"add", "sub"}:
        terms.update(left)
        for key, coefficient in right.items():
            terms[key] = terms.get(key, 0) + coefficient * (-1 if op == "sub" else 1)
    else:
        raise ValueError("non-arithmetic expression")
    return {key: value for key, value in terms.items() if value}


def _oracle(case):
    """Independently solve the given goal and return its required data flow."""
    facts = case["facts"]
    kind = case["goal"]["kind"]
    if kind == "arithmetic":
        value = integer_answer(case["goal"]["operation"], _require_int(facts["a"]), _require_int(facts["b"]))
        return _require_int(value), None
    if kind == "net_payment":
        value = sum(facts[name] * facts["unit_price"] for name in ("first_quantity", "second_quantity"))
        value -= facts["discount"]
        expr = _call("sub", _call("mul", _call("add", "fact:first_quantity", "fact:second_quantity"),
                                  "fact:unit_price"), "fact:discount")
    elif kind == "addition":
        value = facts["first"] + facts["second"]
        expr = _call("add", "fact:first", "fact:second")
    elif kind == "digit_workflow":
        digits = _digits(facts["source"])
        expr = _call("extract_integer", "fact:source")
        route = case["goal"]["route"]
        if route == "extract_reverse":
            value, expr = _reverse_int(digits), _call("reverse_digits", expr)
        elif route in {"extract_reverse_add", "extract_reverse_add_sub"}:
            value = _reverse_int(digits) + facts["increment"]
            expr = _call("add", _call("reverse_digits", expr), "fact:increment")
            if route == "extract_reverse_add_sub":
                value, expr = value - facts["decrement"], _call("sub", expr, "fact:decrement")
        elif route == "extract_add_reverse":
            value = _reverse_int(digits + facts["increment"])
            expr = _call("reverse_digits", _call("add", expr, "fact:increment"))
        else:
            raise ValueError("unknown digit workflow")
    else:
        raise ValueError("unknown goal kind")
    return _require_int(value), expr


def format_answer(case):
    """Render the independently computed expected answer for corpus admission."""
    value, _ = _oracle(case)
    return f"{value}{case['goal'].get('unit', '')}"


def _normalize(text):
    return unicodedata.normalize("NFKC", text).strip()


def _matches_answer(text, answer):
    # Allow equivalent width and whitespace around the known unit. No last-number heuristic.
    expected = re.fullmatch(r"(-?[0-9]+)(.*)", answer)
    number, unit = expected.groups()
    return bool(re.fullmatch(re.escape(number) + r"\s*" + re.escape(unit), _normalize(text)))


def _json_record(line):
    if len(line) > 1024:
        raise ValueError("record too long")

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    record = json.loads(line, object_pairs_hook=unique)
    if not isinstance(record, dict):
        raise ValueError("JSON record must be an object")
    return record


def _start(facts):
    values = {f"fact:{name}": value for name, value in facts.items()}
    return values, {ref: ref for ref in values}


def _evaluate_step(step, values, expressions, *, arithmetic=False):
    if (set(step) != {"id", "op", "inputs", "result"}
            or type(step["id"]) is not str or not STEP_ID.fullmatch(step["id"])
            or type(step["op"]) is not str or type(step["inputs"]) is not list
            or len(step["inputs"]) not in (1, 2) or any(type(ref) is not str for ref in step["inputs"])
            or type(step["result"]) is not int):
        raise ValueError("invalid step record")
    ref = f"step:{step['id']}"
    if ref in values or any(input_ref not in values for input_ref in step["inputs"]):
        raise KeyError("invalid, repeated, or forward reference")
    inputs = step["inputs"]
    expected = _compute(step["op"], [values[item] for item in inputs], arithmetic=arithmetic)
    if step["result"] != expected:
        raise ArithmeticError("incorrect result")
    values[ref] = expected
    expressions[ref] = _call(step["op"], *(expressions[item] for item in inputs))
    return ref


def _first_draft_error(case):
    values, expressions = _start(case["facts"])
    for step in case["draft"]:
        try:
            _evaluate_step(step, values, expressions)
        except (ValueError, KeyError, ArithmeticError):
            return step["id"]
    raise ValueError("correction task draft has no error")


def _same_goal(case, actual, expected):
    if case["goal"]["kind"] == "digit_workflow":
        return actual == expected
    try:
        return _polynomial(actual) == _polynomial(expected)
    except (ValueError, TypeError):
        return False


def _score_verified_steps(case, parsed, status, expected_value, goal):
    lines = [line.strip() for line in (parsed.reasoning_content or "").splitlines() if line.strip()]
    if case["task"] == "correction":
        try:
            inspection = _json_record(lines.pop(0))
        except (ValueError, IndexError, RecursionError):
            return {**status, "reason_code": "unparseable_correction"}
        if inspection != {"first_error": _first_draft_error(case)}:
            return {**status, "process_status": "incorrect", "reason_code": "wrong_draft_error",
                    "first_error_step": "draft_inspection"}
    if not lines or len(lines) > 8:
        return {**status, "reason_code": "missing_or_too_many_steps"}
    values, expressions = _start(case["facts"])
    dependencies = {}
    for index, line in enumerate(lines, 1):
        try:
            step = _json_record(line)
            ref = _evaluate_step(step, values, expressions)
            dependencies[ref] = [item for item in step["inputs"] if item.startswith("step:")]
        except KeyError:
            return {**status, "process_status": "incorrect", "dependency_status": "incorrect",
                    "first_error_step": f"s{index}", "reason_code": "invalid_step_dependency"}
        except ArithmeticError:
            return {**status, "process_status": "incorrect", "first_error_step": f"s{index}",
                    "reason_code": "wrong_step_result"}
        except (ValueError, RecursionError):
            return {**status, "first_error_step": f"s{index}", "reason_code": "unparseable_step"}

    frontier, seen = [ref], set()
    while frontier:
        item = frontier.pop()
        if item not in seen:
            seen.add(item)
            frontier.extend(dependencies[item])
    if (len(seen) != len(dependencies) or not _same_goal(case, expressions[ref], goal)
            or values[ref] != expected_value):
        return {**status, "process_status": "incorrect", "dependency_status": "incorrect",
                "first_error_step": ref.removeprefix("step:"), "reason_code": "goal_dependency_mismatch"}
    status.update(dependency_status="correct", process_status="correct")
    if parsed.verification_content:
        try:
            claim = _json_record(parsed.verification_content)
        except (ValueError, RecursionError):
            return {**status, "verification_status": "unverifiable", "reason_code": "unparseable_verification"}
        if (claim != {"ref": ref, "value": expected_value} or type(claim.get("value")) is not int):
            return {**status, "verification_status": "incorrect", "reason_code": "false_verification"}
        status["verification_status"] = "correct"
    status["reason_code"] = "ok" if status["final_answer_correct"] else "wrong_final_answer"
    return status


def arithmetic_steps(operation, a, b):
    return derivation(operation, a, b, lambda op, args: _compute(op, args, arithmetic=True))


def _matches_record(text, expected):
    try:
        record = _json_record(text or "")
        return record == expected and all(type(record[key]) is type(value) for key, value in expected.items())
    except (ValueError, RecursionError):
        return False


def _score_arithmetic(case, completion, parsed):
    from nanochat.reasoning.protocol import HEADINGS

    arm = case["arithmetic_arm"]
    a, b = (case["facts"][name] for name in ("a", "b"))
    operation = case["goal"]["operation"]
    answer = format_answer(case)
    expected = arithmetic_steps(operation, a, b) if arm != "A" else []
    raw_answer = parsed.content
    if not parsed.format_valid and arm != "A":
        prefix, separator, suffix = _normalize(completion).rpartition(HEADINGS["final"])
        raw_answer = suffix.strip() if separator and HEADINGS["final"] not in prefix else _normalize(completion)
    content_correct = _matches_answer(raw_answer, answer)
    status = _finish(
        format_valid=parsed.format_valid, final_answer_correct=parsed.format_valid and content_correct,
        arithmetic_answer_content_correct=content_correct, arithmetic_plan_correct=None,
        arithmetic_step_correct=[False] * len(expected), arithmetic_required_steps=len(expected),
        arithmetic_dependency_correct=None if arm == "A" else False, arithmetic_verification_correct=None,
        reason_code=parsed.reason_code or ("ok" if content_correct else "wrong_final_answer"),
    )
    if arm == "A":
        return {**status, "process_status": PROC_NA, "dependency_status": PROC_NA}
    if arm == "C":
        status["arithmetic_plan_correct"] = _matches_record(parsed.plan_content, plan_for(operation, a, b))
        status.update(arithmetic_verification_correct=False, verification_status="incorrect")
    if not parsed.format_valid:
        return status

    lines = [line for line in parsed.reasoning_content.splitlines() if line.strip()]
    values, expressions = _start(case["facts"])
    reference_map = {ref: ref for ref in values}
    dependencies_ok = len(lines) == len(expected)
    reasons = {}
    for index, gold in enumerate(expected):
        try:
            step = _json_record(lines[index])
            ref = _evaluate_step(step, values, expressions, arithmetic=True)
            if step["op"] != gold["op"] or [reference_map.get(key) for key in step["inputs"]] != gold["inputs"]:
                raise KeyError("derivation does not use the required operation and references")
        except IndexError:
            dependencies_ok = False
            reasons[index] = "missing_step"
        except KeyError:
            dependencies_ok = False
            reasons[index] = "invalid_step_dependency"
        except ArithmeticError:
            reasons[index] = "wrong_step_result"
            # Keep valid reference lineage so a later step can be diagnosed independently.
            ref = f"step:{step['id']}"
            if step["op"] == gold["op"] and [reference_map.get(key) for key in step["inputs"]] == gold["inputs"]:
                reference_map[ref] = f"step:{gold['id']}"
            else:
                dependencies_ok = False
        except (ValueError, RecursionError):
            dependencies_ok = False
            reasons[index] = "unparseable_step"
        else:
            reference_map[ref] = f"step:{gold['id']}"
            status["arithmetic_step_correct"][index] = True

    process_ok = dependencies_ok and not reasons
    status.update(
        process_status="correct" if process_ok else "incorrect",
        dependency_status="correct" if dependencies_ok else "incorrect",
        arithmetic_dependency_correct=dependencies_ok,
    )
    if reasons:
        index = min(reasons)
        status.update(first_error_step=f"s{index + 1}", reason_code=reasons[index])
    elif not dependencies_ok:
        status["reason_code"] = "unexpected_extra_steps"
    if arm == "C":
        result_ref = next((ref for ref, name in reference_map.items() if name == f"step:{expected[-1]['id']}"), None)
        target = verification_target(operation, a, b)
        check_ok = (result_ref in values and verification_value(operation, a, b, values[result_ref]) == target
                    and _matches_record(parsed.verification_content,
                                        {"ref": result_ref, "method": METHODS[operation], "value": target}))
        status.update(arithmetic_verification_correct=check_ok,
                      verification_status="correct" if check_ok else "incorrect")
        if process_ok and not status["arithmetic_plan_correct"]:
            status["reason_code"] = "missing_or_wrong_plan"
        elif process_ok and not check_ok:
            status["reason_code"] = "missing_or_wrong_verification"
    elif parsed.plan_content is not None or parsed.verification_content is not None:
        status.update(format_valid=False, reason_code="unexpected_arithmetic_sections")
    return status


def score_completion(case, completion):
    """Score visible model output. Never use its asserted success or gold derivation."""
    from nanochat.reasoning.protocol import parse_completion

    mode = case["output_mode"]
    parsed = parse_completion(completion, mode)
    if case.get("goal", {}).get("kind") == "arithmetic":
        return _score_arithmetic(case, completion, parsed)
    if not parsed.format_valid:
        return _finish(reason_code=parsed.reason_code)
    if mode == "chat":
        correct = _normalize(parsed.content) == _normalize(case["answer"])
        return _finish(format_valid=True, final_answer_correct=correct, process_status=PROC_NA,
                       dependency_status=PROC_NA, reason_code="ok" if correct else "wrong_final_answer")
    expected_value, goal = _oracle(case)
    correct = _matches_answer(parsed.content, f"{expected_value}{case['goal'].get('unit', '')}")
    status = _finish(format_valid=True, final_answer_correct=correct,
                     reason_code="ok" if correct else "wrong_final_answer")
    if mode == "direct":
        return {**status, "process_status": PROC_NA, "dependency_status": PROC_NA}
    return _score_verified_steps(case, parsed, status, expected_value, goal)
