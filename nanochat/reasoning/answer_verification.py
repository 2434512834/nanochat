"""Open-book verification for explicitly stated integer arithmetic."""

import re
import unicodedata

from nanochat.reasoning.arithmetic import integer_answer


_INTEGER = r"[+-]?[0-9]{1,18}"
_SYMBOLS = {"+": "addition", "-": "subtraction", "*": "multiplication",
            "×": "multiplication", "/": "division", "÷": "division"}
_WORDS = {"加上": "addition", "减去": "subtraction", "乘以": "multiplication", "除以": "division"}
_SPOKEN = {**_WORDS, "加": "addition", "减": "subtraction", "乘": "multiplication"}
_EXPRESSION = rf"({_INTEGER})\s*([+*×/÷-])\s*({_INTEGER})"
_SIMPLE = re.compile(rf"(?:请?计算\s*)?{_EXPRESSION}\s*(?:[。?]|=\s*\??)?")
_CHINESE = re.compile(rf"(?:请?计算\s*)?({_INTEGER})\s*({'|'.join(_SPOKEN)})\s*({_INTEGER})\s*[。?]?")
_FORMAT = re.compile(r"\s*,\s*只输出(?:数字|整数)\s*。?$")
_OPERAND = rf"(?:{_INTEGER}|\(负[0-9]{{1,18}}\))"
_CORPUS = re.compile(rf"请计算\s*({_OPERAND})\s*({'|'.join(_WORDS)})\s*({_OPERAND})\s*\({_EXPRESSION}\)\s*。?")
_ANSWER = re.compile(r"[+-]?[0-9]{1,37}")


def _normalize(text):
    return unicodedata.normalize("NFKC", text).replace("−", "-").strip()


def arithmetic_goal(prompt):
    """Extract operands from the whole user prompt, without evaluating arbitrary input."""
    text = _FORMAT.sub("", _normalize(prompt))
    simple = _SIMPLE.fullmatch(text)
    if simple:
        left, symbol, right = simple.groups()
        operation = _SYMBOLS[symbol]
    elif chinese := _CHINESE.fullmatch(text):
        left, wording, right = chinese.groups()
        operation = _SPOKEN[wording]
    else:
        corpus = _CORPUS.fullmatch(text)
        if not corpus:
            return None
        stated_left, wording, stated_right, left, symbol, right = corpus.groups()

        def spoken(value):
            return -int(value[2:-1]) if value.startswith("(负") else int(value)

        if (_WORDS[wording], spoken(stated_left), spoken(stated_right)) != (
            _SYMBOLS[symbol], int(left), int(right)
        ):
            return None
        operation = _SYMBOLS[symbol]
    goal = (operation, int(left), int(right))
    if goal[0] == "division" and (goal[2] == 0 or goal[1] % goal[2]):
        return None
    return goal


def verify_arithmetic_answer(goal, content):
    """Return a verdict without exposing the independently computed value."""
    candidate = _normalize(content)
    if not _ANSWER.fullmatch(candidate):
        return "uncertain"
    return "passed" if int(candidate) == integer_answer(*goal) else "failed"
