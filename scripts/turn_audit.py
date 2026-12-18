"""Stream LCCC turn windows against held-out splits; never rewrite source conversations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

import ijson


def windows(turns, width):
    if not isinstance(turns, list) or not all(isinstance(t, str) and t.strip() for t in turns):
        raise ValueError("Expected nonempty dialogue turns")
    normalized = [" ".join(unicodedata.normalize("NFC", t).split()) for t in turns]
    for i in range(len(turns)-width+1):
        key = json.dumps(normalized[i:i+width], ensure_ascii=False, separators=(",", ":"))
        yield hashlib.sha256(key.encode()).digest()


def scan(source, width=2, review=None):
    if width < 1:
        raise ValueError("Window width must be positive")
    held = {}
    report = {"window": width, "splits": {}}
    for split in ("test", "valid", "train"):
        path = source / f"LCCC-base_{split}.json"
        counts = Counter(rows=0, windows=0, matched_rows=0, matched_windows=0)
        current = set()
        with path.open("rb") as f:
            for turns in ijson.items(f, "item"):
                counts["rows"] += 1
                matches = set()
                for key in windows(turns, width):
                    counts["windows"] += 1
                    if split != "train":
                        current.add(key)
                    if key in held:
                        matches.update(held[key])
                        counts["matched_windows"] += 1
                counts["matched_rows"] += bool(matches)
                for other in matches:
                    counts["rows_matching_" + other] += 1
                if matches and review is not None:
                    print(json.dumps(dict(split=split, row_1based=counts["rows"], matched=sorted(matches),
                                          content_sha256=hashlib.sha256(json.dumps(turns, ensure_ascii=False,
                                          separators=(",", ":")).encode()).hexdigest())), file=review)
        if not counts["rows"]:
            raise ValueError(f"No conversations in {path}")
        for key in current:
            held.setdefault(key, set()).add(split)
        report["splits"][split] = dict(counts)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.review:
        with args.review.open("x", encoding="utf8") as review:
            result = scan(args.source, args.width, review)
    else:
        result = scan(args.source, args.width)
    print(json.dumps(result, sort_keys=True))
