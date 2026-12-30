"""Continue an arithmetic GPT with frozen, unordered two-digit splits."""

import argparse
from dataclasses import asdict
import random
import re
from pathlib import Path

import torch

from experiments.arithmetic.addition_4060 import TOKENIZER, generate
from experiments.arithmetic.common.dataset import OUTPUT_ROOT, new_run, read_jsonl, write_json, write_jsonl
from experiments.arithmetic.common.model import build_model, load_state, require_device
from experiments.arithmetic.common.pairs import history_pairs, pair
from experiments.arithmetic.common.provenance import load_experiment, publish
from experiments.arithmetic.common.tokenizer import load_tokenizer, special_ids
from experiments.arithmetic.common.training import encode_supervised, optimizer, supervised_batch, supervised_loss, update
from nanochat.tokenizer import tokenizer_sha256


def split(worked=False, seed=42):
    groups = [(a, b) for a in range(10, 100) for b in range(a, 100)]
    random.Random(seed).shuffle(groups)
    folds = {name: [] for name in ("train", "dev", "test")}
    for i, (a, b) in enumerate(groups):
        name = "dev" if i < 410 else "test" if i < 820 else "train"
        for x, y in ([(a, b), (b, a)] if a != b else [(a, b)]):
            row = {"a": x, "b": y, "prompt": f"{x}+{y}=", "answer": str(x + y)}
            if worked:
                ones = x % 10 + y % 10
                carry = ones // 10
                row["target"] = (f"{x%10}+{y%10}={ones};"
                                 f"{x//10}+{y//10}+{carry}={x//10+y//10+carry};{x+y}")
            folds[name].append(row)
    return folds


def assess(row, prediction, worked):
    output = prediction["output"]
    a, b = row["a"], row["b"]
    pieces = output.split(";")
    answer_ok = pieces[-1] == str(a + b)
    if worked:
        shape = bool(re.fullmatch(r"[0-9]+\+[0-9]+=[0-9]+;[0-9]+\+[0-9]+\+[01]=[0-9]+;[0-9]+", output))
        carry = (a % 10 + b % 10) // 10
        trace_ok = (shape and pieces[0] == f"{a%10}+{b%10}={a%10+b%10}" and
                    pieces[1] == f"{a//10}+{b//10}+{carry}={a//10+b//10+carry}")
    else:
        shape = bool(re.fullmatch(r"[0-9]+", output))
        trace_ok = None
    strict = bool(shape and answer_ok and (trace_ok if worked else True) and prediction["ended"])
    return {**row, **prediction, "answer_correct": answer_ok, "trace_correct": trace_ok,
            "format_correct": shape, "strict_exact": strict}


def evaluate(model, tokenizer, rows, worked):
    bos, eos = special_ids(tokenizer)
    prompts = [[bos, *tokenizer.encode(row["prompt"])] for row in rows]
    prediction = generate(model, prompts, tokenizer, eos, model.config.sequence_len)
    results = [assess(row, pred, worked) for row, pred in zip(rows, prediction, strict=True)]
    carry = [r for r in results if r["a"] % 10 + r["b"] % 10 >= 10 and r["a"] + r["b"] >= 100]
    paired = {(r["a"], r["b"]): r["strict_exact"] for r in results}
    swap = [good and paired[b, a] for (a, b), good in paired.items() if a < b and (b, a) in paired]
    count = len(results)
    metrics = {"sample_count": count, "answer_accuracy": sum(r["answer_correct"] for r in results) / count,
               "trace_accuracy": sum(r["trace_correct"] for r in results) / count if worked else None,
               "strict_exact_match": sum(r["strict_exact"] for r in results) / count,
               "format_accuracy": sum(r["format_correct"] for r in results) / count,
               "termination_rate": sum(r["ended"] for r in results) / count,
               "continuous_carry": {"samples": len(carry), "strict_hits": sum(r["strict_exact"] for r in carry)},
               "swapped_pairs": {"samples": len(swap), "both_strict": sum(swap)}}
    return results, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--init", type=Path, help="One-digit arithmetic checkpoint to continue")
    source.add_argument("--load", type=Path, help="Trained two-digit checkpoint to evaluate")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--worked", action="store_true")
    parser.add_argument("--test", action="store_true", help="Score the frozen test once without selecting a checkpoint")
    parser.add_argument("--prompt")
    args = parser.parse_args(argv)
    if not (args.init or args.load).is_file() or not args.tokenizer.is_dir():
        parser.error("Supply an existing --init or --load checkpoint and --tokenizer snapshot directory")
    if min(args.steps, args.eval_every, args.batch_size) < 1 or args.test and not args.load:
        parser.error("Budgets must be positive and --test requires --load")
    device = require_device(args.device)
    state = load_state(args.load or args.init)
    tok = load_tokenizer(args.tokenizer, state.get("sha256"))
    digest = tokenizer_sha256(tok)
    history = load_experiment(args.load or args.init, state, digest, require=args.test)
    worked = state.get("worked", False) if args.load else args.worked
    config = state["config"] | ({"sequence_len": max(32, state["config"]["sequence_len"])} if worked and args.init else {})
    torch.manual_seed(args.seed)
    model = build_model(config, device=device, weights=state["model"])
    bos, eos = special_ids(tok)
    if args.prompt:
        print(generate(model, [[bos, *tok.encode(args.prompt)]], tok, eos, model.config.sequence_len))
        return
    folds = split(worked, args.data_seed)
    if args.load and history["manifest"] is not None:
        folds = {name: read_jsonl(history[key][0]) for name, key in
                 (("train", "train"), ("dev", "validation"), ("test", "test"))}
    elif args.init:
        exposed = history_pairs([*history["train"], *history["validation"], *history["test"]])[0]
        if any(pair(r["a"], r["b"]) in exposed for fold in ("dev", "test") for r in folds[fold]):
            raise ValueError("Parent history overlaps the frozen two-digit development or test pairs")

    out = new_run(args.output_root, "two-digit")
    report = {"schema_version": 1, "run_id": out.name, "worked": worked, "data_provenance": history["status"]}
    if args.load:
        name = "test" if args.test else "dev"
        predictions, report[name] = evaluate(model, tok, folds[name], worked)
        write_json(out / f"{name}_predictions.json", predictions, indent=2)
        write_json(out / "metrics.json", report, indent=2)
        return

    for name, rows in folds.items():
        write_jsonl(out / f"{name}.jsonl", rows)
    encoded = [encode_supervised(tok, row["prompt"], row.get("target", row["answer"]), bos, eos,
                                model.config.sequence_len) for row in folds["train"]]
    opt, sched = optimizer(model, lr=.001, steps=args.steps, eta_min=.0001)
    sampler = torch.Generator().manual_seed(args.seed)
    supervised, best, best_state = 0, -1, None
    for step in range(1, args.steps + 1):
        model.train()
        choice = torch.randint(len(encoded), (args.batch_size,), generator=sampler).tolist()
        x, y = supervised_batch([encoded[i] for i in choice], bos, device)
        opt.zero_grad(set_to_none=True)
        update(model, opt, supervised_loss(model, x, y), scheduler=sched)
        supervised += y.ne(-1).sum().item()
        if step % args.eval_every == 0 or step == args.steps:
            predictions, metrics = evaluate(model, tok, folds["dev"], worked)
            print(step, metrics, flush=True)
            if metrics["strict_exact_match"] > best:
                best = metrics["strict_exact_match"]
                best_state = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                              "config": asdict(model.config), "sha256": digest, "step": step, "worked": worked}
                best_tokens = supervised
                report["dev"] = metrics
                write_json(out / "dev_predictions.json", predictions, indent=2)
            if best == 1:
                break
    publish(out / "model.pt", best_state, experiment="addition2", parent=args.init,
            train=out / "train.jsonl", validation=out / "dev.jsonl", test=out / "test.jsonl",
            training_config={"budget": args.steps, "batch_size": args.batch_size, "device": args.device,
                             "selection": "dev_strict_exact_match"}, model_seed=args.seed, data_seed=args.data_seed,
            supervised_tokens=best_tokens, optimizer={"kind": "Muon/AdamW", "lr": .001, "eta_min": .0001})
    report["selected_step"] = best_state["step"]
    if history["status"] == "verified":
        model.load_state_dict(best_state["model"])
        predictions, report["test"] = evaluate(model, tok, folds["test"], worked)
        write_json(out / "test_predictions.json", predictions, indent=2)
    write_json(out / "metrics.json", report, indent=2)


if __name__ == "__main__":
    main()
