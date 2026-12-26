"""Audit follow-up runs and save small, reproducible examples for each task."""

import json
import sys
from pathlib import Path

from audit import check, read


def main(root):
    result = {}
    for exp, count in (("contrast", 12), ("longer", 6)):
        result[exp] = {}
        for folder in sorted((root / exp).glob("*-s*")):
            m = check(folder)
            if folder.name.startswith("add"):
                for g in ("same", "rewrite", "three"):
                    answers = [
                        r for r in read(folder / "predictions.jsonl") if r["group"] == g
                    ]
                    score = sum(
                        r["stopped"]
                        and r["prediction"].rsplit("答", 1)[-1]
                        == r["answer"].rsplit("答", 1)[-1]
                        for r in answers
                    )
                    m["scores"][g + "-final"] = [score, len(answers)]
            result[exp][folder.name] = m
        assert len(result[exp]) == count
    (root / "followup.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf8"
    )
    with (root / "responses.jsonl").open("w", encoding="utf8") as file:
        for name in ("base", "varied"):
            source = root / "paired" / f"{name}-s127" / "predictions.jsonl"
            for r in read(source):
                if r["group"].endswith(("-same", "-rewrite", "-far")):
                    print(json.dumps({"arm": name, **r}, ensure_ascii=False), file=file)
    print("verified", sum(len(r) for r in result.values()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
