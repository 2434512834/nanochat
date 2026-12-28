"""Free generation on the selection set and fresh, non-overlapping chains."""

import random
import argparse
from pathlib import Path

from experiments.arithmetic.common.dataset import write_json, write_jsonl
from experiments.arithmetic.common.model import build_model, load_state
from experiments.arithmetic.common.tokenizer import load_tokenizer
from experiments.arithmetic.check_window_sum import audit, read
from experiments.arithmetic.sum_sweep import ROOT, expand
from experiments.arithmetic.window_sum import pair, predict


def _fresh_rows(lengths, seed, held):
    """Reserve every accepted step in held, including holdout steps before the final split."""
    rng = random.Random(seed)
    rows = []
    for n in lengths:
        while True:
            terms = [str(rng.randrange(100, 10**10))] + [
                str(rng.randrange(10 ** rng.randint(1, 10))) for _ in range(n - 1)
            ]
            row = {"terms": terms, "answer": str(sum(map(int, terms)))}
            keys = {pair(a, b) for a, b in expand([row])}
            if keys.isdisjoint(held):
                held.update(keys)
                rows.append(row)
                break
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--tokenizer", default=str(ROOT / "regular/tokenizer"))
    parser.add_argument("--previous-train", action="append", type=Path, default=[])
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    path = args.path
    ROOT.mkdir(parents=True, exist_ok=True)
    state = load_state(path)
    tok = load_tokenizer(args.tokenizer, state["sha256"])
    model = build_model(state["config"], weights=state["model"])
    val = read(args.data_dir / "val.jsonl")
    held = {pair(a, b) for a, b in expand(val)}
    training_pairs = {pair(*row["terms"]) for row in read(path.with_suffix(".jsonl"))}
    if not held.isdisjoint(training_pairs):
        raise ValueError("Training and validation operands overlap")
    held.update(training_pairs)
    held.update(pair(*r["terms"]) for r in read(args.data_dir / "train.jsonl"))
    lengths = (2, 4, 8, 16)
    test = _fresh_rows((n for n in lengths for _ in range(64)), 20261216, held)
    if args.final:
        sets = [("final", _fresh_rows(lengths * 128, 839921, held))]
    else:
        sets = [("validation", val), ("holdout", test)]
    for name, rows in sets:
        out = ROOT / (path.parent.name + "-" + path.stem + "-" + name)
        out.mkdir()
        (out / "train.jsonl").write_bytes(path.with_suffix(".jsonl").read_bytes())
        write_jsonl(out / "val.jsonl", rows)
        pred = predict(model, tok, [r["terms"] for r in rows])
        write_json(out / "results.json", [r | y for r, y in zip(rows, pred, strict=True)], indent=2)
        print(name, flush=True)
        audit(out, args.previous_train)


if __name__ == "__main__":
    main()
