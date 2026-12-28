"""Chinese column addition, random GPT initialization, frozen unordered splits."""

import argparse
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer

ROOT = Path("dev-ignore/4060")
SHA = "bb73d65f6746afdcce0f149c7d765e88e0c4b86bd9d0adab89bf781a32cf3955"


def digits(n):
    return " ".join(f"{n:03d}")


def prompt(a, b):
    return f"百 十 个\n{digits(a)}\n加\n{digits(b)}\n"


def answer(a, b):
    lines = []
    carry = 0
    for k, name in enumerate("个十百"):
        x, y = a // 10**k % 10, b // 10**k % 10
        add = f"+{carry}" if k else ""
        s = x + y + carry
        carry, d = divmod(s, 10)
        write = f"，写{d}进{carry}" if k < 2 else ""
        lines.append(f"{name}位：{x}+{y}{add}={s}{write}")
    return "\n".join(lines) + "\n答案：" + digits(a + b)


def splits():
    rng = random.Random(1926)
    base = [(a, b) for a in range(100) for b in range(a, 100)]
    edge = [(a, 100) for a in range(100)]
    rng.shuffle(base)
    rng.shuffle(edge)

    def both(rows):
        return [
            (a, b)
            for x, y in rows
            for a, b in ([(x, y), (y, x)] if x != y else [(x, y)])
        ]

    val = both(base[:128] + edge[:8])
    test = both(base[128:640] + edge[8:24])
    pool = both(base[640:])
    extra = both(edge[24:])
    rng.shuffle(pool)
    rng.shuffle(extra)
    train = [(100, 100)]
    for i, row in enumerate(pool):
        if i % 12 == 0 and extra:
            train.append(extra.pop())
        train.append(row)
    sets = [{tuple(sorted(x)) for x in rows} for rows in (train, val, test)]
    assert sum(map(len, sets)) == len(set.union(*sets)) == 5151
    return train, val, test


def balanced(rows):
    """Round-robin tens/carry cases, prioritizing rare units and totals."""
    buckets = defaultdict(list)
    for a, b in rows:
        buckets[a // 10, b // 10, (a % 10 + b % 10) // 10].append((a, b))
    rng = random.Random(911)
    counts = Counter()

    def features(a, b):
        return (("ones", a % 10, b % 10), ("sum", a + b), ("lhs", a), ("rhs", b))

    result = []
    while buckets:
        keys = list(buckets)
        rng.shuffle(keys)
        for key in keys:
            options = buckets[key]
            row = max(
                options, key=lambda r: sum(1 / (1 + counts[f]) for f in features(*r))
            )
            counts.update(features(*row))
            result.append(row)
            options.remove(row)
            if not options:
                del buckets[key]
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sizes", nargs="*", type=int)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--load", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--dev", action="store_true")
    p.add_argument("--seen", action="store_true")
    p.add_argument("--screen", action="store_true")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--ask", nargs=2, type=int)
    args = p.parse_args()
    if sum(map(bool, (args.dev, args.seen, args.ask, args.test, args.screen))) > 1:
        p.error("Select one evaluation mode")
    if not args.load and not args.sizes:
        p.error("Provide corpus sizes or --load")
    if args.ask and not all(0 <= i <= 100 for i in args.ask):
        p.error("Operands must be from 0 through 100")
    tok = RustBPETokenizer.from_directory(
        str(ROOT / "regular/tokenizer"), expected_sha256=SHA
    )
    bos, eos = tok.get_bos_token_id(), tok.encode_special("<|assistant_end|>")
    cfg = GPTConfig(
        sequence_len=80,
        vocab_size=tok.get_vocab_size(),
        n_layer=2,
        n_embd=256,
        n_head=4,
        n_kv_head=2,
    )
    train, val, test = splits()

    def inputs(rows):
        return torch.tensor(
            [[bos] + tok.encode(prompt(a, b)) for a, b in rows], device="cuda"
        )

    def targets(rows):
        return torch.tensor(
            [tok.encode(answer(a, b)) + [eos] for a, b in rows], device="cuda"
        )

    def dataset(rows):
        return "".join(
            json.dumps(
                {"a": a, "b": b, "prompt": prompt(a, b), "answer": answer(a, b)},
                ensure_ascii=False,
            )
            + "\n"
            for a, b in rows
        )

    if args.load:
        state = torch.load(args.load, map_location="cpu", weights_only=True)
        model = GPT(cfg).cuda()
        model.init_weights()
        model.load_state_dict(state["model"])
        model.eval()
        rows = [args.ask] if args.ask else (test if args.test else val)
        if args.dev or args.screen or args.seen:
            assert not args.test and not args.ask
            used = {
                tuple(sorted((r["a"], r["b"])))
                for r in map(
                    json.loads, args.load.with_suffix(".jsonl").read_text().splitlines()
                )
            }
            if args.seen:
                rows = [r for r in train if tuple(sorted(r)) in used]
            else:
                rows = val + [r for r in train if tuple(sorted(r)) not in used]
        if args.screen:
            hits = []
            with torch.no_grad():
                for i in range(0, len(rows), 64):
                    chunk = rows[i : i + 64]
                    x, y = inputs(chunk), targets(chunk)
                    logits = model(torch.cat((x, y[:, :-1]), 1))[:, x.size(1) - 1 :]
                    hits.extend((logits.argmax(-1) == y).all(1).tolist())
            print(
                args.load,
                sum(hits),
                len(rows),
                [r for r, h in zip(rows, hits) if not h][:8],
            )
            return
        results = []
        with torch.no_grad():
            for i in range(0, len(rows), 128):
                chunk = rows[i : i + 128]
                x = inputs(chunk)
                start = x.size(1)
                for _ in range(cfg.sequence_len - start):
                    x = torch.cat((x, model(x, logits_mode="last").argmax(-1)), 1)
                for (a, b), ids in zip(chunk, x[:, start:].tolist(), strict=True):
                    text = tok.decode(ids[: ids.index(eos)] if eos in ids else ids)
                    results.append(
                        {
                            "a": a,
                            "b": b,
                            "output": text,
                            "ended": eos in ids,
                            "exact": eos in ids and text == answer(a, b),
                        }
                    )
        print(results[0], sum(r["exact"] for r in results), len(rows))
        if not args.ask:
            path = args.load.with_suffix(
                ".test.json"
                if args.test
                else ".seen.json"
                if args.seen
                else ".dev.json"
                if args.dev
                else ".val.json"
            )
            path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
            if args.test:
                args.load.with_suffix(".test.jsonl").write_text(dataset(rows))
        return
    if args.balanced:
        train = balanced(train)
    out = Path(tempfile.mkdtemp(prefix="zh-add-", dir=ROOT))
    print(out, vars(args), flush=True)
    (out / "val.jsonl").write_text(dataset(val))
    data = train[: max(args.sizes)]
    x, y = inputs(data), targets(data)
    vx, vy = inputs(val), targets(val)
    print(x.shape, y.shape, flush=True)
    for n in args.sizes:
        assert 0 < n <= len(train)
        torch.manual_seed(args.seed)
        model = GPT(cfg).cuda()
        model.init_weights()
        opt = mixed_optimizer(model, lr=0.001)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, args.steps, eta_min=0.00008
        )
        for step in range(1, args.steps + 1):
            model.train()
            ix = torch.randint(n, (48,), device="cuda")
            batch = torch.cat((x[ix], y[ix, :-1]), 1)
            opt.zero_grad(set_to_none=True)
            logits = model(batch)[:, x.size(1) - 1 :]
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), y[ix].flatten()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sched.step()
            if step % 300 == 0 or step == args.steps:
                model.eval()
                with torch.no_grad():
                    hits = (
                        torch.cat(
                            [
                                model(b)[:, x.size(1) - 1 :].argmax(-1)
                                for b in torch.cat((vx, vy[:, :-1]), 1).split(64)
                            ]
                        )
                        == vy
                    )
                score = hits.all(1).sum().item()
                print(
                    n,
                    step,
                    loss.item(),
                    score,
                    len(val),
                    (~hits).sum().item(),
                    flush=True,
                )
                with (out / "log.jsonl").open("a") as f:
                    print(
                        json.dumps(
                            {
                                "n": n,
                                "step": step,
                                "score": score,
                                "total": len(val),
                                "loss": loss.item(),
                            }
                        ),
                        file=f,
                    )
        torch.save(
            {
                "model": model.state_dict(),
                "n": n,
                "steps": args.steps,
                "seed": args.seed,
            },
            out / f"{n}.pt",
        )
        (out / f"{n}.jsonl").write_text(dataset(train[:n]))


if __name__ == "__main__":
    main()
