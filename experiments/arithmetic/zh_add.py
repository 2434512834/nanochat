"""Chinese column addition, random GPT initialization, frozen unordered splits."""

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from data.parquet.quality import sha256_file
from nanochat.gpt import GPTConfig
from nanochat.tokenizer import tokenizer_sha256
from experiments.arithmetic.check_zh_add import assess, score
from experiments.arithmetic.common.dataset import new_run, read_jsonl, write_json, write_jsonl
from experiments.arithmetic.common.generation import decode_until_eos, generate_rows
from experiments.arithmetic.common.model import build_model, load_state, require_device
from experiments.arithmetic.common.provenance import load_experiment, publish
from experiments.arithmetic.common.tokenizer import load_tokenizer, special_ids
from experiments.arithmetic.common.training import (
    encode_supervised, optimizer, supervised_batch, supervised_loss, teacher_forced, update,
)

ROOT = Path("dev-ignore/4060")
SHA = "bb73d65f6746afdcce0f149c7d765e88e0c4b86bd9d0adab89bf781a32cf3955"
TEMPLATES = ("计算 {a} 加 {b}。\n", "{a} 与 {b} 的和是多少？\n", "请用列式计算 {a}+{b}。\n")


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


def splits(seed=1926):
    rng = random.Random(seed)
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


def examples(rows, *, alternate=False):
    records = []
    for a, b in rows:
        if alternate:
            records.extend({"a": a, "b": b, "template": f"alternate-{i}",
                            "prompt": template.format(a=a, b=b), "answer": answer(a, b)}
                           for i, template in enumerate(TEMPLATES, 1))
        else:
            records.append({"a": a, "b": b, "template": "columns", "prompt": prompt(a, b), "answer": answer(a, b)})
    return records


def encode_rows(tokenizer, rows, context):
    bos, eos = special_ids(tokenizer)
    return [encode_supervised(tokenizer, row["prompt"], row["answer"], bos, eos, context) for row in rows]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("sizes", nargs="*", type=int)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-seed", type=int, default=1926)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--tokenizer", type=Path, default=ROOT / "regular/tokenizer")
    p.add_argument("--sha256")
    p.add_argument("--output-root", type=Path, default=ROOT)
    p.add_argument("--context", type=int, default=80)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--load", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--dev", action="store_true")
    p.add_argument("--seen", action="store_true")
    p.add_argument("--screen", action="store_true")
    p.add_argument("--ood-format", action="store_true", help="Use three alternate phrasings of the frozen test pairs")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--ask", nargs=2, type=int)
    args = p.parse_args(argv)
    modes = (args.dev, args.seen, args.ask, args.test, args.screen, args.ood_format)
    if sum(map(bool, modes)) > 1:
        p.error("Select one evaluation mode")
    if not args.load and (not args.sizes or any(modes)):
        p.error("Provide positive training sizes, or --load for evaluation")
    if args.steps < 1 or args.batch_size < 1 or args.context < 2 or args.width < 64 or args.width % 4:
        p.error("Use positive steps and batch size, a context of at least two and a width divisible by four")
    if args.ask and not all(0 <= i <= 100 for i in args.ask):
        p.error("Operands must be from 0 through 100")
    if not args.tokenizer.is_dir():
        p.error("Supply an existing --tokenizer directory with a frozen tokenizer snapshot")
    device = require_device(args.device)
    expected = args.sha256 or (SHA if args.tokenizer == ROOT / "regular/tokenizer" else None)
    tok = load_tokenizer(args.tokenizer, expected)
    digest = tokenizer_sha256(tok)
    bos, eos = special_ids(tok)
    cfg = GPTConfig(
        sequence_len=args.context,
        vocab_size=tok.get_vocab_size(),
        n_layer=2,
        n_embd=args.width,
        n_head=4,
        n_kv_head=2,
    )
    if args.load:
        state = load_state(args.load)
        lineage = load_experiment(args.load, state, digest)
        manifest = lineage["manifest"]
        if manifest is not None and manifest["experiment_name"] != "zh":
            p.error("--load expects a Chinese addition checkpoint")
        data_seed = manifest["data_seed"] if manifest is not None else args.data_seed
        train, val, test = splits(data_seed)
        model = build_model(state.get("config", cfg), device=device, weights=state["model"])
        evaluate(args, model, tok, bos, eos, lineage, train, val, test)
        return
    train, val, test = splits(args.data_seed)
    if min(args.sizes) < 1 or max(args.sizes) > len(train) or len(set(args.sizes)) != len(args.sizes):
        p.error("Training sizes must be distinct and fit the training pool")
    if args.balanced:
        train = balanced(train)
    raw = examples(train[:max(args.sizes)])
    validation = examples(val)
    data = encode_rows(tok, raw, cfg.sequence_len)
    held = encode_rows(tok, validation, cfg.sequence_len)
    out = new_run(args.output_root, "zh-add")
    val_path, test_path = out / "val.jsonl", out / "test.jsonl"
    write_jsonl(val_path, validation, ensure_ascii=False)
    write_jsonl(test_path, examples(test), ensure_ascii=False)
    for n in args.sizes:
        torch.manual_seed(args.seed)
        sampler = torch.Generator().manual_seed(args.seed)
        model = build_model(cfg, device=device)
        opt, sched = optimizer(model, lr=0.001, steps=args.steps, eta_min=0.00008)
        supervised = 0
        for step in range(1, args.steps + 1):
            model.train()
            selected = [data[i] for i in torch.randint(n, (args.batch_size,), generator=sampler).tolist()]
            x, y = supervised_batch(selected, bos, device)
            opt.zero_grad(set_to_none=True)
            loss = supervised_loss(model, x, y)
            update(model, opt, loss, scheduler=sched)
            supervised += y.ne(-1).sum().item()
            if step % 300 == 0 or step == args.steps:
                _, metrics = teacher_forced(model, held, bos, device)
                record = {"n": n, "step": step, "loss": loss.item(), **metrics}
                print(record, flush=True)
                with (out / "log.jsonl").open("a", encoding="utf-8") as stream:
                    print(json.dumps(record), file=stream)
        path = out / f"{n}.jsonl"
        write_jsonl(path, raw[:n], ensure_ascii=False)
        publish(out / f"{n}.pt", {"model": model.state_dict(), "config": asdict(cfg), "sha256": digest,
                                   "step": args.steps, "n": n, "seed": args.seed}, experiment="zh",
                train=path, validation=val_path, test=test_path, model_seed=args.seed, data_seed=args.data_seed,
                training_config={"batch_size": args.batch_size, "balanced": args.balanced, "device": str(device)},
                supervised_tokens=supervised, optimizer={"kind": "Muon/AdamW", "lr": .001, "eta_min": .00008})


def evaluate(args, model, tok, bos, eos, lineage, train, val, test):
    if args.ask:
        rows = examples([args.ask])
    elif args.seen:
        path = lineage["train"][0] if lineage["train"] else args.load.with_suffix(".jsonl")
        rows = read_jsonl(path)
    elif args.test or args.ood_format:
        frozen = read_jsonl(lineage["test"][0]) if lineage["test"] else examples(test)
        rows = examples([(r["a"], r["b"]) for r in frozen], alternate=True) if args.ood_format else frozen
    else:
        rows = read_jsonl(lineage["validation"][0]) if lineage["validation"] else examples(val)
        if args.dev or args.screen:
            path = lineage["train"][0] if lineage["train"] else args.load.with_suffix(".jsonl")
            used = {tuple(sorted((r["a"], r["b"]))) for r in read_jsonl(path)}
            rows += examples([pair for pair in train if tuple(sorted(pair)) not in used])
    if args.screen:
        _, metrics = teacher_forced(model, encode_rows(tok, rows, model.config.sequence_len), bos, args.device)
        print(metrics)
        return
    prompts = [[bos, *tok.encode(row["prompt"])] for row in rows]
    results = []
    for row, ids in zip(rows, generate_rows(model, prompts, eos), strict=True):
        text, ended, generated = decode_until_eos(tok, ids, eos)
        record = {**row, "output": text, "ended": ended, "generated_ids": generated}
        results.append(record | {"exact": assess(record)["strict_exact_match"]})
    metrics = score(results, rows)
    print(metrics, results[0], flush=True)
    if not args.ask:
        out = new_run(args.output_root, "zh-eval")
        split = ("ood_format" if args.ood_format else "test" if args.test else
                 "seen" if args.seen else "expanded_dev" if args.dev else "dev")
        reference = out / "reference.jsonl"
        write_jsonl(reference, rows, ensure_ascii=False)
        write_json(out / "predictions.json", results, ensure_ascii=False, indent=2)
        write_json(out / "evaluation.json", {**metrics, "schema_version": 2, "run_id": out.name, "split": split,
                   "checkpoint": str(args.load.resolve()), "checkpoint_sha256": lineage["sha256"],
                   "reference_sha256": sha256_file(reference), "tokenizer": str(args.tokenizer.resolve()),
                   "tokenizer_sha256": tokenizer_sha256(tok), "data_provenance": lineage["status"]}, indent=2)


if __name__ == "__main__":
    main()
