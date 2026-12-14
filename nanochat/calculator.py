"""Portable, bounded arithmetic and string counting for the chat tool."""

import ast
import math
import operator
import re


MAX_EXPRESSION_CHARS = 4096
_MAX_AST_NODES = 128
_MAX_INT_BITS = 1024
_ARITHMETIC = re.compile(r"[0-9.,+*/()\s-]+", re.ASCII)
_GROUPED_INTEGER = re.compile(r"(?<![0-9.,])([1-9][0-9]{0,2}(?:,[0-9]{3})+)(?![0-9,])")
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _check_number(value):
    if type(value) is int and value.bit_length() <= _MAX_INT_BITS:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("Calculator value is not a supported finite number")


def _arithmetic(node):
    if isinstance(node, ast.Constant):
        return _check_number(node.value)
    if isinstance(node, ast.UnaryOp):
        return _check_number(_UNARY_OPS[type(node.op)](_arithmetic(node.operand)))
    if isinstance(node, ast.BinOp):
        op = _BINARY_OPS[type(node.op)]
        return _check_number(op(_arithmetic(node.left), _arithmetic(node.right)))
    raise ValueError("Unsupported calculator expression")


def use_calculator(expression):
    """Return a finite number or a literal string count, or None for invalid input."""
    if not isinstance(expression, str) or len(expression) > MAX_EXPRESSION_CHARS:
        return None
    expression = expression.strip()
    arithmetic = _ARITHMETIC.fullmatch(expression) is not None
    if arithmetic:
        expression = _GROUPED_INTEGER.sub(lambda match: match[1].replace(",", ""), expression)
        if "," in expression:
            return None
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
            return None
        node = tree.body
        if arithmetic:
            return _arithmetic(node)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "count" and len(node.args) == 1 and not node.keywords
                and isinstance(node.func.value, ast.Constant) and type(node.func.value.value) is str
                and isinstance(node.args[0], ast.Constant) and type(node.args[0].value) is str):
            return node.func.value.value.count(node.args[0].value)
    except (ArithmeticError, KeyError, RecursionError, SyntaxError, ValueError):
        return None
    return None
