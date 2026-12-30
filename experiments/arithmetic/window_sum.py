"""Autoregressive decimal columns. The inference driver never adds operands."""

import argparse
import random
import re
from dataclasses import asdict
from pathlib import Path

import torch
from data.parquet.quality import sha256_file
from nanochat.gpt import GPTConfig
from nanochat.tokenizer import tokenizer_sha256
from experiments.arithmetic.common.dataset import OUTPUT_ROOT, new_run, read_jsonl, write_json, write_jsonl
from experiments.arithmetic.common.generation import decode_until_eos, generate_rows
from experiments.arithmetic.common.model import build_model, load_state, require_device
from experiments.arithmetic.common.pairs import expression_key, history_pairs, operand, pair, reference_steps
from experiments.arithmetic.common.provenance import artifact, load_experiment, publish, resolve
from experiments.arithmetic.common.tokenizer import load_tokenizer, special_ids
from experiments.arithmetic.common.training import encode_supervised, optimizer, supervised_batch, supervised_loss, update

PLACES = "ABCDEFGHIJKL"
WIDTH = len(PLACES)


def columns(a, b):
    a, b = operand(a), operand(b)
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


def corpus(train_size=49152, validation_per_count=32, *, seed=830, excluded=()):
    rng = random.Random(seed)

    def number(n):
        return str(rng.randrange(10 ** (n - 1) if n > 1 else 0, 10**n))

    held = set(excluded)
    val = []
    keys = set()
    for n in (2, 3, 4, 6, 10, 16, 24, 32):
        while sum(len(row["terms"]) == n for row in val) < validation_per_count:
            terms = [number(rng.randint(3, 10))] + [
                number(rng.randint(1, 10)) for _ in range(n - 1)
            ]
            pairs = {pair(a, b) for a, b in reference_steps(terms)}
            key = expression_key(terms)
            if key in keys or not held.isdisjoint(pairs):
                continue
            keys.add(key)
            held.update(pairs)
            val.append({"terms": terms, "answer": str(sum(map(int, terms)))})
    train = []
    seen = set()
    while len(train) < train_size:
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
    if not held.isdisjoint(seen):
        raise ValueError("Training and validation operands overlap")
    return train, val


@torch.no_grad()
def predict(model, tok, expressions):
    traces = [[] for _ in expressions]
    statuses, current, normalized = [], [], []
    bos, eos = special_ids(tok)
    for terms in expressions:
        try:
            if not isinstance(terms, (list, tuple)) or len(terms) < 2:
                raise ValueError("Each expression needs at least one addition")
            terms = [operand(term) for term in terms]
        except ValueError:
            normalized.append([])
            statuses.append("invalid_input")
            current.append(None)
            continue
        normalized.append(terms)
        admissible = all(len(term) <= WIDTH for term in terms)
        statuses.append("ok" if admissible else "input_overflow")
        current.append(terms[0] if admissible else None)
    for j in range(1, max(map(len, normalized), default=0)):
        active, prompts = [], []
        for i, terms in enumerate(normalized):
            if j >= len(terms) or current[i] is None:
                continue
            ids = [bos, *tok.encode(question(current[i], terms[j]))]
            if len(ids) >= model.config.sequence_len:
                statuses[i], current[i] = "context_capacity", None
                traces[i].append({"raw": "", "subtotal": None, "ended": False, "generated_ids": []})
                continue
            active.append(i)
            prompts.append(ids)
        if not active:
            break
        generated = generate_rows(model, prompts, eos)
        for i, ids in zip(active, generated, strict=True):
            raw, ended, kept = decode_until_eos(tok, ids, eos)
            try:
                current[i] = decode(raw) if ended else None
                if not ended:
                    statuses[i] = "missing_eos"
            except ValueError:
                current[i] = None
                statuses[i] = "invalid_format"
            traces[i].append({"raw": raw, "subtotal": current[i], "ended": ended, "generated_ids": kept})
            if current[i] is not None and len(current[i]) > WIDTH and j + 1 < len(normalized[i]):
                statuses[i], current[i] = "subtotal_overflow", None
    return [{"output": value, "trace": trace, "status": status}
            for value, trace, status in zip(current, traces, statuses, strict=True)]


def main(argv=None):
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--init", type=Path, help="Starting checkpoint for training")
    source.add_argument("--load", type=Path, help="Evaluate a trained checkpoint")
    source.add_argument("--fresh", action="store_true", help="Train a random initialization")
    p.add_argument("--tokenizer", type=Path, default=Path("dev-ignore/4060/regular/tokenizer"))
    p.add_argument("--expr")
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--resume", action="store_true", help="Resume a committed --load checkpoint at its original horizon")
    p.add_argument("--stop-after", type=int, help="Publish an intermediate checkpoint at this completed update")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--data-dir", type=Path, help="Explicit validation directory for a legacy --load")
    p.add_argument("--previous-train", type=Path, action="append", default=[])
    p.add_argument("--train-size", type=int, default=49152)
    p.add_argument("--validation-per-count", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--model-seed", type=int, default=42)
    p.add_argument("--data-seed", type=int, default=830)
    p.add_argument("--width", type=int, default=256)
    args = p.parse_args(argv)
    checkpoint = args.load or args.init
    if (checkpoint and not checkpoint.is_file()) or not args.tokenizer.is_dir():
        p.error("Supply an existing checkpoint (or --fresh) and --tokenizer directory")
    if args.expr and (not args.load or args.resume):
        p.error("--expr requires --load")
    if args.resume and not args.load:
        p.error("--resume requires --load")
    if min(args.steps, args.train_size, args.validation_per_count, args.batch_size) < 1 or args.width < 24 or args.width % 8:
        p.error("Training budgets must be positive and the width must be at least twenty-four and divisible by eight")
    device = require_device(args.device)
    state = load_state(checkpoint) if checkpoint else {}
    tok = load_tokenizer(args.tokenizer, state.get("sha256"))
    digest = tokenizer_sha256(tok)
    lineage = load_experiment(checkpoint, state, digest, require=args.resume) if checkpoint else None
    cfg = dict(state.get("config") or asdict(GPTConfig(sequence_len=WIDTH * 8 + 3,
               vocab_size=tok.get_vocab_size(), n_layer=2, n_embd=args.width, n_head=4, n_kv_head=2)))
    if not args.load:
        cfg["sequence_len"] = WIDTH * 8 + 3
    torch.manual_seed(args.model_seed)
    model = build_model(cfg, device=device, weights=state.get("model"))
    if args.expr:
        if not re.fullmatch(r"[0-9]+(?:\s*\+\s*[0-9]+)+", args.expr.strip()):
            p.error("Supply --load checkpoint --expr 12+345+6+78")
        print(predict(model, tok, [[value.strip() for value in args.expr.split("+")]]))
        return
    inherited = list(lineage["train"]) if lineage else []
    historical = list(dict.fromkeys([*inherited, *args.previous_train]))
    if args.load:
        manifest = lineage["manifest"]
        if args.resume and (manifest["experiment_name"] != "sum" or not lineage["validation"]):
            p.error("--resume requires a window-sum training checkpoint with frozen train and validation data")
        val_path = (args.data_dir / "val.jsonl" if args.data_dir else
                    lineage["validation"][0] if lineage["validation"] else None)
        if val_path is None or not val_path.is_file():
            p.error("No frozen validation data; supply --data-dir for a diagnostic legacy evaluation")
        val = read_jsonl(val_path)
        train = read_jsonl(inherited[0]) if inherited else []
    else:
        reserved = historical + (list(lineage["validation"]) + list(lineage["test"]) if lineage else [])
        train, val = corpus(args.train_size, args.validation_per_count, seed=args.data_seed,
                            excluded=history_pairs(reserved)[0])
    validation_pairs = {pair(a, b) for row in val for a, b in reference_steps(row["terms"])}
    current_pairs = {pair(*row["terms"]) for row in train}
    if not val or not validation_pairs.isdisjoint(current_pairs | history_pairs(historical)[0]):
        p.error("Validation is empty or overlaps current or historical training")
    if args.resume and args.data_dir:
        p.error("Resume uses the manifest's frozen validation data")
    out = new_run(args.output_root, "sum")
    if train:
        write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    if not args.load or args.resume:
        train_checkpoint(args, model, tok, state, checkpoint, lineage, train, out, digest, device)
        if args.stop_after is not None and args.stop_after < args.steps:
            return
    evaluated_checkpoint = args.load if args.load and not args.resume else out / "model.pt"
    evaluated = resolve(evaluated_checkpoint, digest)
    provenance = evaluated["status"]
    if args.previous_train:
        provenance = "unverified_external_history"
    write_json(out / "evaluation.json", {"schema_version": 2, "run_id": out.name,
               "data_provenance": provenance, "training_artifact_available": bool(train),
               "checkpoint": str(evaluated_checkpoint.resolve()), "checkpoint_sha256": evaluated["sha256"],
               "tokenizer": str(args.tokenizer.resolve()), "tokenizer_sha256": digest,
               "reference_sha256": sha256_file(out / "val.jsonl"),
               "previous_train": [artifact(path, out.resolve()) for path in args.previous_train]}, indent=2)
    pred = predict(model, tok, [r["terms"] for r in val])
    results = [r | y for r, y in zip(val, pred, strict=True)]
    write_json(out / "results.json", results, indent=2)
    print("Exact", sum(r["output"] == r["answer"] for r in results), len(results))


def train_checkpoint(args, model, tok, state, parent, lineage, train, out, digest, device):
    stop = args.steps if args.stop_after is None else args.stop_after
    start = state["step"] if args.resume else 0
    if not start < stop <= args.steps:
        raise ValueError("Stop update must follow the checkpoint step and fit the original horizon")
    bos, eos = special_ids(tok)
    data = [encode_supervised(tok, question(*row["terms"]), reference(*row["terms"]), bos, eos,
                              model.config.sequence_len) for row in train]
    opt, sched = optimizer(model, lr=.001, steps=args.steps, eta_min=.00008)
    sample = torch.Generator().manual_seed(args.model_seed)
    plan = {"steps": args.steps, "batch_size": args.batch_size, "device": args.device}
    supervised = 0
    if args.resume:
        if lineage["manifest"]["training_config"] != plan:
            raise ValueError("Resume schedule, batch size or device differs from the checkpoint")
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        sample.set_state(state["sampler"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device=device)
        supervised = lineage["manifest"]["supervised_tokens"]
    for step in range(start + 1, stop + 1):
        model.train()
        selected = torch.randint(len(data), (args.batch_size,), generator=sample).tolist()
        x, y = supervised_batch([data[i] for i in selected], bos, device)
        opt.zero_grad(set_to_none=True)
        loss = supervised_loss(model, x, y)
        update(model, opt, loss, scheduler=sched)
        supervised += y.ne(-1).sum().item()
        if step % 500 == 0 or step == stop:
            print(step, loss.item(), supervised, flush=True)
    publish(out / "model.pt", {"model": model.state_dict(), "config": asdict(model.config), "sha256": digest,
                               "step": stop, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                               "sampler": sample.get_state(), "cpu_rng": torch.get_rng_state(),
                               "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None},
            experiment="sum", train=out / "train.jsonl", validation=out / "val.jsonl", parent=parent,
            training_config=plan, model_seed=lineage["manifest"]["model_seed"] if args.resume else args.model_seed,
            data_seed=lineage["manifest"]["data_seed"] if args.resume else args.data_seed,
            supervised_tokens=supervised, optimizer={"kind": "Muon/AdamW", "lr": .001, "eta_min": .00008})


if __name__ == "__main__":
    main()
