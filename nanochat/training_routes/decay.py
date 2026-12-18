import math


def decay_fraction(kind, remaining):
    if kind == "linear":
        return remaining
    if kind == "cosine":
        return (1 - math.cos(math.pi * remaining)) / 2
    if kind == "sqrt":
        return 1 - math.sqrt(1 - remaining)
    raise ValueError(f"Unknown decay {kind}")
