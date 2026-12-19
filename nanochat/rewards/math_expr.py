"""Exact single-variable polynomial arithmetic with bounded degrees."""
import ast
from fractions import Fraction
import re

UNITS = {"m": ("L", 1), "cm": ("L", .01), "mm": ("L", .001), "km": ("L", 1000),
         "kg": ("M", 1), "g": ("M", .001), "s": ("T", 1), "min": ("T", 60),
         "h": ("T", 3600), "%": ("", .01), "": ("", 1)}


def multiply(a, b):
    if len(a)+len(b) > 34:
        raise ValueError("Polynomial degree limit")
    out = [Fraction(0)] * (len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    if any(max(x.numerator.bit_length(), x.denominator.bit_length()) > 4096 for x in out):
        raise ValueError("Coefficient limit")
    return out


def parse(text):
    expr = text.strip().replace("^", "**")
    unit = re.search(r"(?<=[0-9\s)])(km|cm|mm|m|kg|g|min|s|h|%)$", expr)
    dimension, scale = UNITS[unit[0] if unit else ""]
    if unit:
        expr = expr[:unit.start()].strip()
    if len(expr) > 256 or not re.fullmatch(r"[x0-9.+*/() \-]+", expr):
        raise ValueError("Invalid expression")
    tree = ast.parse(expr, mode="eval")

    def poly(node):
        if isinstance(node, ast.Name) and node.id == "x":
            return [Fraction(0), Fraction(1)]
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return [Fraction(ast.get_source_segment(expr, node))]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return [(-v if isinstance(node.op, ast.USub) else v) for v in poly(node.operand)]
        if not isinstance(node, ast.BinOp):
            raise ValueError("Unsupported expression")
        a, b = poly(node.left), poly(node.right)
        if isinstance(node.op, ast.Mult):
            return multiply(a, b)
        if isinstance(node.op, ast.Div) and len(b) == 1:
            return multiply(a, [1 / b[0]])
        if isinstance(node.op, ast.Pow) and len(b) == 1 and b[0].denominator == 1 and 0 <= b[0] <= 12:
            result = [Fraction(1)]
            for _ in range(int(b[0])):
                result = multiply(result, a)
            return result
        if isinstance(node.op, (ast.Add, ast.Sub)):
            from itertools import zip_longest
            return [x+y if isinstance(node.op, ast.Add) else x-y for x, y in zip_longest(a,b,fillvalue=Fraction(0))]
        raise ValueError("Unsupported operator")

    return dimension, multiply(poly(tree.body), [Fraction(str(scale))])


def equivalent(reference, response, env):
    from itertools import zip_longest
    d, a = parse(reference)
    e, b = parse(response)
    atol, rtol = (Fraction(str(env.get(k, 0))) for k in ("atol", "rtol"))
    return d == e and min(atol, rtol) >= 0 and all(
        abs(x-y) <= atol + rtol*abs(x) for x,y in zip_longest(a,b,fillvalue=0))
