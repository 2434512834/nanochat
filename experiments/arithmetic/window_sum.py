"""Autoregressive decimal columns. The inference driver never adds operands."""

import argparse
import json
import random
import re
import tempfile
from pathlib import Path

import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer

PLACES = "ABCDEFGHIJKL"
WIDTH = len(PLACES)


def columns(a, b):
    if max(len(a), len(b)) > WIDTH:
        raise ValueError("Subtotal exceeds column capacity")
    return list(zip(PLACES, a.zfill(WIDTH)[::-1], b.zfill(WIDTH)[::-1]))


def question(a, b):
    return "".join(f"{k}{x}+{y}" for k, x, y in columns(a, b)) + "="


def decode(raw):
    # Read generated digits in display order. Never recompute a carry.
    if not re.fullmatch("".join(k + r"[0-9]:[01]" for k in PLACES), raw):
        raise ValueError("Malformed generation")
    return (raw[-1] + raw[1::4][::-1]).lstrip("0") or "0"


def reference(a, b):
    carry = 0
    text = ""
    for k, x, y in columns(a, b):
        carry, d = divmod(int(x) + int(y) + carry, 10)
        text += f"{k}{d}:{carry}"
    if not (decode(text) == str(int(a) + int(b))):
        raise ValueError("Reference trace did not decode to the expected sum")
    return text


def pair(a, b):
    return tuple(sorted((a, b)))


def corpus():
    rng = random.Random(830)

    def number(n):
        return str(rng.randrange(10 ** (n - 1) if n > 1 else 0, 10**n))

    held = set()
    val = []
    keys = set()
    for n in (2, 3, 4, 6, 10, 16, 24, 32):
        while sum(len(r["terms"]) == n for r in val) < 32:
            terms = [number(rng.randint(3, 10))] + [
                number(rng.randint(1, 10)) for _ in range(n - 1)
            ]
            total = terms[0]
            for b in terms[1:]:
                held.add(pair(total, b))
                total = str(int(total) + int(b))
            key = tuple(sorted(terms))
            if not (key not in keys):
                raise ValueError("Duplicate validation expression")
            keys.add(key)
            val.append({"terms": terms, "answer": total})
    train = []
    seen = set()
    while len(train) < 49152:
        n = rng.randint(2, 12)
        a, b = number(n), number(rng.randint(1, n) if rng.random() < 0.6 else n)
        if rng.random() < 0.15:
            b = str(10**n - int(a) - rng.randrange(2))
        if rng.random() < 0.5:
            a, b = b, a
        key = pair(a, b)
        if key in held or key in seen:
            continue
        seen.add(key)
        train.append({"terms": [a, b], "target": reference(a, b)})
    if not (not held & seen):
        raise ValueError("Training and validation operands overlap")
    return train, val


@torch.no_grad()
def predict(model, tok, expressions):
    model.eval()
    traces = [[] for _ in expressions]
    current = [terms[0] for terms in expressions]
    eos = tok.encode_special("<|assistant_end|>")
    for j in range(1, max(map(len, expressions))):
        active = [
            i
            for i, t in enumerate(expressions)
            if j < len(t) and current[i] is not None
        ]
        if not active:
            break
        prompts = [question(current[i], expressions[i][j]) for i in active]
        x = torch.tensor(
            [[tok.get_bos_token_id()] + tok.encode(s) for s in prompts], device="cuda"
        )
        start = x.size(1)
        for _ in range(model.config.sequence_len - start):
            x = torch.cat([x, model(x, logits_mode="last").argmax(-1)], dim=1)
        for i, ids in zip(active, x[:, start:].tolist()):
            raw = tok.decode(ids[: ids.index(eos)] if eos in ids else ids)
            try:
                current[i] = decode(raw) if eos in ids else None
            except ValueError:
                current[i] = None
            traces[i].append({"raw": raw, "subtotal": current[i]})
    return [{"output": x, "trace": t} for x, t in zip(current, traces)]


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--init", type=Path, help="Starting checkpoint for training")
    source.add_argument("--load", type=Path, help="Evaluate a trained checkpoint")
    p.add_argument("--tokenizer", type=Path, default=Path("dev-ignore/4060/regular/tokenizer"))
    p.add_argument("--expr")
    p.add_argument("--steps", type=int, default=3500)
    args = p.parse_args()
    if not (args.load or args.init).is_file() or not args.tokenizer.is_dir():
        p.error("Supply an existing checkpoint and --tokenizer directory")
    if args.expr and not args.load:
        p.error("--expr requires --load")
    torch.manual_seed(42)
    root = Path("dev-ignore/4060")
    state = torch.load(
        args.load or args.init,
        map_location="cpu",
        weights_only=True,
    )
    tok = RustBPETokenizer.from_directory(
        str(args.tokenizer), expected_sha256=state["sha256"]
    )
    state["config"]["sequence_len"] = WIDTH * 8 + 3
    model = GPT(GPTConfig(**state["config"])).cuda()
    model.init_weights()
    model.load_state_dict(state["model"])
    if args.expr:
        if not args.load or not re.fullmatch(r"[0-9]+(?:\+[0-9]+)+", args.expr):
            p.error("Supply --load checkpoint --expr 12+345+6+78")
        print(predict(model, tok, [args.expr.split("+")]))
        return
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="sum-", dir=root))
    print(out, flush=True)
    train, val = corpus()
    for name, rows in (("train", train), ("val", val)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if not args.load:
        bos, eos = tok.get_bos_token_id(), tok.encode_special("<|assistant_end|>")
        data = torch.tensor(
            [
                [bos]
                + tok.encode(question(*r["terms"]))
                + tok.encode(r["target"])
                + [eos]
                for r in train
            ],
            device="cuda",
        )
        print(data.shape, flush=True)
        if not (data.size(1) == model.config.sequence_len):
            raise ValueError("Encoded example length differs from model context")
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, args.steps, eta_min=0.00008
        )
        for step in range(1, args.steps + 1):
            model.train()
            batch = data[torch.randint(len(train), (48,), device="cuda")]
            opt.zero_grad(set_to_none=True)
            logits = model(batch[:, :-1])[:, WIDTH * 4 + 1 :]
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), batch[:, WIDTH * 4 + 2 :].flatten()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sched.step()
            if step % 500 == 0 or step == args.steps:
                sample = predict(model, tok, [r["terms"][:2] for r in val])
                score = sum(
                    y["output"] == str(sum(map(int, r["terms"][:2])))
                    for r, y in zip(val, sample)
                )
                print(step, loss.item(), score, sample[0], flush=True)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "step": step,
                        "config": state["config"],
                        "sha256": state["sha256"],
                    },
                    out / "model.pt",
                )
    pred = predict(model, tok, [r["terms"] for r in val])
    results = [r | y for r, y in zip(val, pred)]
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print("Exact", sum(r["output"] == r["answer"] for r in results), len(results))


if __name__ == "__main__":
    main()
