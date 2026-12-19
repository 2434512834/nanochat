"""Free generation on the selection set and fresh, non-overlapping chains."""

import json
import random
import argparse
from pathlib import Path

import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer
from experiments.arithmetic.check_window_sum import audit, read
from experiments.arithmetic.sum_sweep import ROOT, expand
from experiments.arithmetic.window_sum import pair, predict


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
    state = torch.load(path, map_location="cpu", weights_only=True)
    tok = RustBPETokenizer.from_directory(
        args.tokenizer, expected_sha256=state["sha256"]
    )
    model = GPT(GPTConfig(**state["config"])).cuda()
    model.init_weights()
    model.load_state_dict(state["model"])
    val = read(args.data_dir / "val.jsonl")
    held = {pair(a, b) for a, b in expand(val)}
    train = read(path.with_suffix(".jsonl"))
    if not (not held & {pair(*row["terms"]) for row in train}):
        raise ValueError("Training and validation operands overlap")
    held.update(pair(*row["terms"]) for row in train)
    held.update(pair(*r["terms"]) for r in read(args.data_dir / "train.jsonl"))
    rng = random.Random(20261216)
    test = []
    for n in (2, 4, 8, 16):
        for i in range(64):
            while True:
                terms = [str(rng.randrange(100, 10**10))] + [
                    str(rng.randrange(10 ** rng.randint(1, 10))) for _ in range(n - 1)
                ]
                row = {"terms": terms, "answer": str(sum(map(int, terms)))}
                keys = {pair(a, b) for a, b in expand([row])}
                if not keys & held:
                    held.update(keys)
                    test.append(row)
                    break
    sets = [("validation", val), ("holdout", test)]
    if args.final:
        final = []
        rng = random.Random(839921)
        while len(final) < 512:
            terms = [str(rng.randrange(100, 10**10))] + [
                str(rng.randrange(10 ** rng.randint(1, 10)))
                for _ in range((2, 4, 8, 16)[len(final) % 4] - 1)
            ]
            row = {"terms": terms, "answer": str(sum(map(int, terms)))}
            keys = {pair(a, b) for a, b in expand([row])}
            if not keys & held:
                held.update(keys)
                final.append(row)
        sets = [("final", final)]
    for name, rows in sets:
        out = ROOT / (path.parent.name + "-" + path.stem + "-" + name)
        out.mkdir()
        (out / "train.jsonl").write_bytes(path.with_suffix(".jsonl").read_bytes())
        (out / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        pred = predict(model, tok, [r["terms"] for r in rows])
        (out / "results.json").write_text(
            json.dumps([r | y for r, y in zip(rows, pred, strict=True)], indent=2)
        )
        print(name, flush=True)
        audit(out, args.previous_train)


if __name__ == "__main__":
    main()
