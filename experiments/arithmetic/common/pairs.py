"""Canonical identities for the unsigned addition experiments."""

import re

from experiments.arithmetic.common.dataset import read_jsonl


def operand(value):
    if type(value) is int and value >= 0:
        return str(value)
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        return value.lstrip("0") or "0"
    raise ValueError(f"Invalid unsigned decimal operand: {value!r}")


def pair(a, b):
    return tuple(sorted((int(operand(a)), int(operand(b)))))


def expression_key(terms):
    if not isinstance(terms, (tuple, list)) or len(terms) < 2:
        raise ValueError("Each expression needs at least one addition")
    return tuple(sorted(int(operand(value)) for value in terms))


def reference_steps(terms):
    expression_key(terms)
    subtotal = int(operand(terms[0]))
    for other in terms[1:]:
        other = int(operand(other))
        yield str(subtotal), str(other)
        subtotal += other


def history_pairs(paths):
    keys = set()
    count = 0
    for path in dict.fromkeys(paths):
        for row in read_jsonl(path):
            if "terms" in row:
                terms = row["terms"]
            elif "a" in row and "b" in row:
                terms = [row["a"], row["b"]]
            elif (row.get("goal") or {}).get("kind") == "arithmetic":
                if row["goal"]["operation"] != "addition":
                    continue
                terms = [row["facts"]["a"], row["facts"]["b"]]
                if any(type(value) is int and value < 0 for value in terms):
                    continue
            else:
                match = re.fullmatch(r"\s*([0-9]+(?:\s*\+\s*[0-9]+)+)\s*=?\s*", row.get("prompt", ""))
                if match is None:
                    raise ValueError(f"Cannot verify historical addition records in {path}")
                terms = [value.strip() for value in match[1].split("+")]
            for a, b in reference_steps(terms):
                keys.add(pair(a, b))
                count += 1
    return keys, count
