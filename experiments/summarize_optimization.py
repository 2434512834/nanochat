"""Summarize independent JSON lines, rejecting missing trials or configuration drift."""
import json
import statistics
import sys
from collections import defaultdict


def summarize(rows, repeats=10):
    arms = defaultdict(list)
    for row in rows:
        arms[row["arm"]].append(row)
    if not arms or any(len(group) != repeats for group in arms.values()):
        raise ValueError("missing or duplicate trials")
    for arm, group in arms.items():
        if any(r.keys() != group[0].keys() for r in group):
            raise ValueError("report schema changed")
        for field, value in group[0].items():
            x = [r[field] for r in group]
            if isinstance(value, str):
                if len(set(x)) > 1:
                    raise ValueError(f"{field} changed")
                continue
            avg = statistics.mean(x)
            std = statistics.stdev(x)
            yield arm, field, avg, statistics.median(x), std, std/avg if avg else None


if __name__ == "__main__":
    for name in sys.argv[1:]:
        with open(name, encoding="utf-8") as f:
            for row in summarize(json.loads(line) for line in f if line.startswith("{")):
                print(*[f"{x:.7g}" if isinstance(x, float) else x for x in row])
