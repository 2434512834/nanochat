"""Verify generated derivations with typed operations on trusted task facts."""

import json
import re
import unicodedata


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


def _compute(op, args):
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


def _evaluate_step(step, values, expressions):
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
    expected = _compute(step["op"], [values[item] for item in inputs])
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


def score_completion(case, completion):
    """Score visible model output. Never use its asserted success or gold derivation."""
    from nanochat.reasoning.protocol import parse_completion

    mode = case["output_mode"]
    parsed = parse_completion(completion, mode)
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
