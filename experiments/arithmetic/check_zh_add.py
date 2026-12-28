"""Independent check of the Chinese arithmetic transcripts and split keys."""

import hashlib
import re
import argparse
from pathlib import Path
from experiments.arithmetic.common.dataset import read_json, read_jsonl, write_json


def verify(row):
    a, b = row["a"], row["b"]
    lines = row["output"].splitlines()
    if len(lines) != 4 or not row["ended"]:
        return False
    for i, name in enumerate("个十百"):
        place = 10**i
        carry = (a % place + b % place) // place
        left = [a // place % 10, b // place % 10]
        if i:
            left.append(carry)
        right = [sum(left)]
        if i < 2:
            right.extend([(a + b) // place % 10, sum(left) // 10])
        if (
            not lines[i].startswith(name + "位：")
            or list(map(int, re.findall(r"\d+", lines[i]))) != left + right
        ):
            return False
    return lines[-1] == "答案：" + " ".join(f"{a + b:03d}")


def audit(path):
    train = read_jsonl(path.with_suffix(".jsonl"))
    used = {tuple(sorted((r["a"], r["b"]))) for r in train}
    found = set()
    report = {
        "train_rows": len(train),
        "train_pairs": len(used),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    for split in ("seen", "dev", "test"):
        rows = read_json(path.with_suffix(f".{split}.json"))
        ordered = {(r["a"], r["b"]) for r in rows}
        keys = {tuple(sorted(k)) for k in ordered}
        if not (len(ordered) == len(rows) and not found & keys):
            raise ValueError("Duplicate or overlapping operand pairs")
        if not (ordered == {(b, a) for a, b in ordered}):
            raise ValueError("Missing reversed operand pair")
        if split == "seen":
            if not (keys == used):
                raise ValueError("Seen split differs from training pairs")
        found.update(keys)
        report[split] = {
            "total": len(rows),
            "valid": sum(verify(r) for r in rows),
            "exact": sum(r["exact"] for r in rows),
            "both_two_digit": sum(10 <= a <= 99 and 10 <= b <= 99 for a, b in ordered),
        }
    if not (found == {(a, b) for a in range(101) for b in range(a, 101)}):
        raise ValueError("Incomplete operand coverage")
    print(report)
    write_json(path.with_suffix(".audit.json"), report, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path)
    audit(parser.parse_args().transcript)
