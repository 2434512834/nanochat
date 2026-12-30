"""Nested corpus size sweep for the existing 12-column model."""

import argparse
import json
import random
from itertools import islice
from dataclasses import asdict
from pathlib import Path

import torch
from nanochat.tokenizer import tokenizer_sha256
from experiments.arithmetic.common.dataset import OUTPUT_ROOT, new_run, read_json, write_json, write_jsonl
from experiments.arithmetic.common.model import build_model, load_state, require_device
from experiments.arithmetic.common.pairs import expression_key, history_pairs, operand, pair, reference_steps
from experiments.arithmetic.common.provenance import load_experiment, publish
from experiments.arithmetic.common.tokenizer import load_tokenizer, special_ids
from experiments.arithmetic.common.training import (
    encode_supervised, optimizer, supervised_batch, supervised_loss, teacher_forced, update,
)
from experiments.arithmetic.check_window_sum import read
from experiments.arithmetic.window_sum import WIDTH, predict, question, reference

ROOT = OUTPUT_ROOT


def expand(rows):
    seen = set()
    for r in rows:
        key = expression_key(r["terms"])
        if key in seen:
            raise ValueError("Duplicate validation expression")
        seen.add(key)
        if sum(key) != int(operand(r["answer"])):
            raise ValueError("Incorrect reference sum")
        yield from reference_steps(r["terms"])


def _training_pairs(validation, size, original=None, *, historical=(), seed=770):
    blocked = {pair(a, b) for a, b in validation} | set(historical)
    if original is not None:
        with original.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in islice(stream, size)]
        if len(rows) != size:
            raise ValueError(f"Requested {size} training pairs, found {len(rows)} in {original}")
        train = []
        for row in rows:
            a, b = map(operand, row["terms"])
            key = pair(a, b)
            if key in blocked:
                raise ValueError("Original training pair is duplicate or overlaps validation or historical data")
            if (("answer" in row and int(operand(row["answer"])) != int(a) + int(b)) or
                    ("target" in row and row["target"] != reference(a, b))):
                raise ValueError("Original training row has an incorrect reference")
            if max(len(a), len(b)) > WIDTH:
                raise ValueError("Original training row exceeds the model's column width")
            blocked.add(key)
            train.append([a, b])
        return train

    rng = random.Random(seed)
    train = []
    while len(train) < size:
        a, b = [str(rng.randrange(10**WIDTH)) for _ in range(2)]
        key = pair(a, b)
        if key not in blocked:
            train.append((a, b))
            blocked.add(key)
    return train


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("sizes", nargs="+", type=int)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--original", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--data-seed", type=int, default=770)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--output-root", type=Path, default=ROOT)
    p.add_argument("--previous-train", action="append", type=Path, default=[])
    p.add_argument("--init", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--tokenizer", default=str(ROOT / "regular/tokenizer"))
    args = p.parse_args(argv)
    if min(args.sizes) <= 0 or args.steps <= 0 or args.batch_size <= 0 or len(set(args.sizes)) != len(args.sizes):
        p.error("Training sizes and steps must be positive")
    data = Path(args.data_dir)
    if not Path(args.init).is_file() or not Path(args.tokenizer).is_dir():
        p.error("Supply an existing --init checkpoint and --tokenizer directory")
    if not (data / "val.jsonl").is_file() or (args.original and not (data / "train.jsonl").is_file()):
        p.error("Missing dataset files in --data-dir")
    if ((data / "final-manifest.json").exists() or (data / "evaluation.json").exists() and
            read_json(data / "evaluation.json").get("split") in ("final", "test", "holdout")):
        p.error("Sweep requires a development dataset, not a test or holdout run")
    val = read(data / "val.jsonl")
    if not val or any(len(row["terms"]) < 2 for row in val):
        p.error("Each validation example must contain at least one addition")
    validation_pairs = list(expand(val))
    require_device(args.device)
    state = load_state(args.init)
    tok = load_tokenizer(args.tokenizer, state.get("sha256"))
    digest = tokenizer_sha256(tok)
    lineage = load_experiment(args.init, state, digest)
    historical, _ = history_pairs([*lineage["train"], *args.previous_train])
    if not {pair(a, b) for a, b in validation_pairs}.isdisjoint(historical):
        p.error("Development data overlaps checkpoint or historical training")
    reserved_paths = [*lineage["validation"], *lineage["test"]]
    reserved, _ = history_pairs(reserved_paths)
    train = _training_pairs(validation_pairs, max(args.sizes), data / "train.jsonl" if args.original else None,
                            historical=historical | reserved, seed=args.data_seed)
    out = new_run(args.output_root, "sweep")
    write_json(out / "args.json", {key: str(value) if isinstance(value, Path) else value
               for key, value in vars(args).items() if key != "previous_train"} |
               {"previous_train": list(map(str, args.previous_train))})
    val_path = out / "val.jsonl"
    write_jsonl(val_path, val)
    config = state["config"] | {"sequence_len": WIDTH * 8 + 3}
    bos, eos = special_ids(tok)

    def encode(rows):
        return [encode_supervised(tok, question(a, b), reference(a, b), bos, eos, config["sequence_len"])
                for a, b in rows]

    data = encode(train)
    validation = encode(validation_pairs)
    reports = []
    for n in args.sizes:
        torch.manual_seed(args.seed)
        sample = torch.Generator().manual_seed(args.seed)
        model = build_model(config, device=args.device, weights=state["model"] if args.warm else None)
        opt, sched = optimizer(model, lr=0.001, steps=args.steps, eta_min=0.00008)
        supervised = 0
        for _ in range(args.steps):
            chosen = [data[i] for i in torch.randint(n, (args.batch_size,), generator=sample).tolist()]
            x, y = supervised_batch(chosen, bos, args.device)
            opt.zero_grad(set_to_none=True)
            loss = supervised_loss(model, x, y)
            update(model, opt, loss, scheduler=sched)
            supervised += y.ne(-1).sum().item()
        flags, metrics = teacher_forced(model, validation, bos, args.device)
        predicted = predict(model, tok, [row["terms"] for row in val])
        correct_steps = 0
        for row, result in zip(val, predicted, strict=True):
            for (a, b), event in zip(reference_steps(row["terms"]), result["trace"]):
                correct_steps += event["ended"] and event["subtotal"] == str(int(a) + int(b))
        accuracy = sum(y["output"] == row["answer"] for row, y in zip(val, predicted, strict=True)) / len(val)
        report = {
            "schema_version": 1, "size": n, "loss": loss.item(), "updates": args.steps,
            "supervised_train_tokens": supervised, **metrics, "teacher_forced_exact_steps": sum(flags),
            "autoregressive_step_accuracy": correct_steps / len(validation_pairs),
            "autoregressive_expression_accuracy": accuracy, "met_selection_target": accuracy == 1,
            "checkpoint": f"{n}.pt", "data_provenance": lineage["status"] if args.warm else "fresh_initialization",
        }
        reports.append(report)
        print(report, flush=True)
        with (out / "scores.jsonl").open("a") as f:
            print(json.dumps(report), file=f)
        train_path = out / f"{n}.jsonl"
        write_jsonl(train_path, ({"terms": [a, b], "target": reference(a, b)} for a, b in train[:n]))
        publish(out / report["checkpoint"], {"model": model.state_dict(), "config": asdict(model.config),
                "sha256": digest, "step": args.steps}, experiment="sweep", train=train_path,
                validation=val_path, parent=args.init if args.warm else None,
                training_config={"size": n, "batch_size": args.batch_size, "warm": args.warm, "device": args.device},
                model_seed=args.seed, data_seed=args.data_seed, supervised_tokens=supervised,
                optimizer={"kind": "Muon/AdamW", "lr": .001, "eta_min": .00008})
        write_json(out / f"{n}.dev_predictions.json", [r | y for r, y in zip(val, predicted, strict=True)], indent=2)
    best = max(reports, key=lambda row: (row["autoregressive_expression_accuracy"],
               row["teacher_forced_trace_exact_match"], -row["size"]))
    write_json(out / "selection.json", {"split": "dev", "selected": best["checkpoint"],
               "criteria": ["autoregressive_expression_accuracy", "teacher_forced_trace_exact_match", "smaller_size"],
               "runs": reports}, indent=2)


if __name__ == "__main__":
    main()
