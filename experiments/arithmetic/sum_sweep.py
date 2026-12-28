"""Nested corpus size sweep for the existing 12-column model."""

import argparse
import json
import random
import tempfile
from itertools import islice
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer
from experiments.arithmetic.check_window_sum import read
from experiments.arithmetic.window_sum import WIDTH, pair, question, reference

ROOT = Path("dev-ignore/4060")


def expand(rows):
    for r in rows:
        a = r["terms"][0]
        for b in r["terms"][1:]:
            yield a, b
            a = str(int(a) + int(b))
        if a != r["answer"]:
            raise ValueError("Incorrect reference sum")


def _training_pairs(validation, size, original=None):
    blocked = {pair(a, b) for a, b in validation}
    if original is not None:
        with original.open(encoding="utf-8") as stream:
            train = [json.loads(line)["terms"] for line in islice(stream, size)]
        if len(train) != size:
            raise ValueError(f"Requested {size} training pairs, found {len(train)} in {original}")
        if not blocked.isdisjoint(pair(a, b) for a, b in train):
            raise ValueError("Training and validation operands overlap")
        return train

    rng = random.Random(770)
    train = []
    while len(train) < size:
        a, b = [str(rng.randrange(10**WIDTH)) for _ in range(2)]
        key = pair(a, b)
        if key not in blocked:
            train.append((a, b))
            blocked.add(key)
    return train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sizes", nargs="+", type=int)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--original", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--init", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--tokenizer", default=str(ROOT / "regular/tokenizer"))
    args = p.parse_args()
    if min(args.sizes) <= 0 or args.steps <= 0:
        p.error("Training sizes and steps must be positive")
    data = Path(args.data_dir)
    if not Path(args.init).is_file() or not Path(args.tokenizer).is_dir():
        p.error("Supply an existing --init checkpoint and --tokenizer directory")
    if not (data / "val.jsonl").is_file() or (args.original and not (data / "train.jsonl").is_file()):
        p.error("Missing dataset files in --data-dir")
    val = read(data / "val.jsonl")
    if not val or any(len(row["terms"]) < 2 for row in val):
        p.error("Each validation example must contain at least one addition")
    validation_pairs = list(expand(val))
    train = _training_pairs(validation_pairs, max(args.sizes), data / "train.jsonl" if args.original else None)
    ROOT.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="sweep-", dir=ROOT))
    print(out, vars(args), flush=True)
    (out / "args.json").write_text(json.dumps(vars(args)))
    state = torch.load(
        args.init, weights_only=True, map_location="cpu"
    )
    state["config"]["sequence_len"] = WIDTH * 8 + 3
    tok = RustBPETokenizer.from_directory(
        args.tokenizer, expected_sha256=state["sha256"]
    )

    def encode(rows):
        return torch.tensor(
            [
                [tok.get_bos_token_id()]
                + tok.encode(question(a, b))
                + tok.encode(reference(a, b))
                + [tok.encode_special("<|assistant_end|>")]
                for a, b in rows
            ],
            device="cuda",
        )

    data = encode(train)
    validation = encode(validation_pairs)
    start = WIDTH * 4 + 2
    for n in args.sizes:
        torch.manual_seed(args.seed)
        model = GPT(GPTConfig(**state["config"])).cuda()
        model.init_weights()
        if args.warm:
            model.load_state_dict(state["model"])
        opt = mixed_optimizer(model, lr=0.001)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, args.steps, eta_min=0.00008
        )
        for _ in range(args.steps):
            batch = data[torch.randint(n, (32,), device="cuda")]
            opt.zero_grad(set_to_none=True)
            logits = model(batch[:, :-1])[:, start - 1 :]
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), batch[:, start:].flatten()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            flags = torch.cat(
                [
                    (model(b[:, :-1])[:, start - 1 :].argmax(-1) == b[:, start:]).all(1)
                    for b in validation.split(48)
                ]
            ).tolist()
        it = iter(flags)
        exact = 0
        for row in val:
            chain = [next(it) for _ in row["terms"][1:]]
            exact += all(chain)
        report = {
            "size": n,
            "loss": loss.item(),
            "exact_traces": exact,
            "exact_steps": sum(flags),
        }
        print(report, flush=True)
        with (out / "scores.jsonl").open("a") as f:
            print(json.dumps(report), file=f)
        if exact == len(val):
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": state["config"],
                    "sha256": state["sha256"],
                },
                out / f"{n}.pt",
            )
            (out / f"{n}.jsonl").write_text(
                "".join(
                    json.dumps({"terms": [a, b], "target": reference(a, b)}) + "\n"
                    for a, b in train[:n]
                )
            )


if __name__ == "__main__":
    main()
