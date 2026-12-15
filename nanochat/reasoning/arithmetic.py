"""Exact signed-integer goals and their required derivation shapes."""

from operator import add, mul, neg, sub


OPERATIONS = {"addition": "+", "subtraction": "-", "multiplication": "×", "division": "÷"}
METHODS = {"addition": "subtract_right", "subtraction": "add_right",
           "multiplication": "inverse_product", "division": "reconstruct_dividend"}


def exact_divide(a, b):
    if b == 0 or a % b:
        raise ValueError("division requires a nonzero divisor and an exact integer quotient")
    return a // b


def integer_answer(operation, a, b):
    return {"addition": add, "subtraction": sub, "multiplication": mul, "division": exact_divide}[operation](a, b)


def sign_pair(a, b):
    if not a or not b:
        return "zero_operand"
    if (a < 0) != (b < 0):
        return "opposite_signs"
    return "two_negative" if a < 0 else "two_positive"


def plan_for(operation, a, b):
    return {"task": "arithmetic", "operation": operation, "strategy": sign_pair(a, b)}


def derivation(operation, a, b, compute):
    """Build the prescribed signed strategy from facts, without answer literals."""
    steps = []
    values = {"fact:a": a, "fact:b": b}

    def emit(op, *refs):
        step_id = f"s{len(steps) + 1}"
        result = compute(op, [values[ref] for ref in refs])
        steps.append({"id": step_id, "op": op, "inputs": list(refs), "result": result})
        ref = f"step:{step_id}"
        values[ref] = result
        return ref

    right = emit("neg", "fact:b") if operation == "subtraction" else "fact:b"
    left_magnitude, right_magnitude = emit("abs", "fact:a"), emit("abs", right)
    x, y = values["fact:a"], values[right]
    if operation in {"addition", "subtraction"}:
        if (x < 0) == (y < 0):
            result = emit("add", left_magnitude, right_magnitude)
            negative = x < 0
        else:
            first, second = ((left_magnitude, right_magnitude) if abs(x) >= abs(y)
                             else (right_magnitude, left_magnitude))
            result = emit("sub", first, second)
            negative = (x if first == left_magnitude else y) < 0 and values[result] != 0
    else:
        result = emit("mul" if operation == "multiplication" else "div_exact", left_magnitude, right_magnitude)
        negative = (x < 0) != (y < 0) and values[result] != 0
    if negative:
        result = emit("neg", result)
    if values[result] != integer_answer(operation, a, b):
        raise ValueError("the signed derivation does not reach the integer goal")
    return steps


def verification_value(operation, a, b, result):
    """Return the reference value reconstructed by the inverse operation."""
    if operation == "addition":
        return result - b
    if operation == "subtraction":
        return result + b
    if operation == "division":
        return result * b
    if b:
        return exact_divide(result, b)
    if a:
        return exact_divide(result, a)
    if result:
        raise ValueError("a zero product is required")
    return 0


def verification_target(operation, a, b):
    return b if operation == "multiplication" and b == 0 and a != 0 else a
