"""Bounded lexical keys for arithmetic exposure checks."""

import re
import unicodedata

from nanochat.reasoning.arithmetic import OPERATIONS


SYMBOLS = {"+": "addition", "-": "subtraction", "*": "multiplication", "/": "division",
           "×": "multiplication", "÷": "division", "加": "addition", "加上": "addition",
           "减": "subtraction", "减去": "subtraction", "乘": "multiplication", "乘以": "multiplication",
           "除以": "division"}
OPERAND = r"(?:\(\s*[+\-]?\s*[0-9]+\s*\)|(?:[+\-]\s*)?[0-9]+)"
OPERATOR = "|".join(re.escape(op) for op in sorted(SYMBOLS, key=len, reverse=True))
EXPRESSION = re.compile(rf"(?<![0-9.])({OPERAND})\s*({OPERATOR})\s*({OPERAND})(?![0-9]|\.[0-9])")
RELATION = re.compile(rf"(?<![0-9.])({OPERAND})\s*(?:与|和)\s*({OPERAND})\s*的\s*([和差积商])")
RELATIONS = {"和": "addition", "差": "subtraction", "积": "multiplication", "商": "division"}


def problem_key(operation, a, b):
    if operation not in OPERATIONS or type(a) is not int or type(b) is not int:
        raise ValueError("Expected a supported integer arithmetic problem")
    if operation in ("addition", "multiplication") and a > b:
        a, b = b, a
    return operation, a, b


def expression_keys(text):
    """Extract explicit integer operations embedded in text."""
    text = unicodedata.normalize("NFKC", text).replace("−", "-").replace("负", "-")

    def number(value):
        return int(re.sub(r"[()\s]", "", value))

    for match in EXPRESSION.finditer(text):
        left, operator, right = match.groups()
        try:
            yield problem_key(SYMBOLS[operator], number(left), number(right))
        except ValueError:
            continue
    for left, right, relation in RELATION.findall(text):
        try:
            yield problem_key(RELATIONS[relation], number(left), number(right))
        except ValueError:
            continue


def row_keys(row):
    facts = row.get("facts") or {}
    goal = row.get("goal") or {}
    operation = goal.get("operation")
    if goal.get("kind") == "arithmetic" and operation in OPERATIONS:
        return {problem_key(operation, facts.get("a"), facts.get("b"))}
    return set(expression_keys(row["prompt"]))
