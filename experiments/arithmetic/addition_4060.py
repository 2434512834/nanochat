"""Fit all 100 ordered additions. Seen validation only, no test split."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from nanochat.gpt import GPTConfig
from nanochat.tokenizer import tokenizer_sha256
from experiments.arithmetic.common.dataset import OUTPUT_ROOT, new_run, write_json, write_jsonl
from experiments.arithmetic.common.generation import decode_until_eos, generate_rows
from experiments.arithmetic.common.model import build_model, load_state, require_device
from experiments.arithmetic.common.provenance import load_experiment, publish
from experiments.arithmetic.common.tokenizer import load_tokenizer, special_ids
from experiments.arithmetic.common.training import encode_supervised, optimizer, supervised_batch, supervised_loss, update


TOKENIZER = OUTPUT_ROOT / "regular/tokenizer"
TOKENIZER_SHA256 = "bb73d65f6746afdcce0f149c7d765e88e0c4b86bd9d0adab89bf781a32cf3955"


@torch.no_grad()
def generate(model, prompts, tok, eos, max_tokens=4):
    results = []
    if torch.is_tensor(prompts):
        prompts = prompts.tolist()
    for ids in generate_rows(model, prompts, eos, max_tokens=max_tokens):
        output, ended, kept = decode_until_eos(tok, ids, eos)
        results.append(dict(output=output, ended=ended, ids=kept))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--sha256")
    parser.add_argument("--load", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(argv)
    if args.prompt and not args.load:
        parser.error("--prompt requires --load")
    if not args.tokenizer.is_dir() or args.steps < 1 or args.width < 64 or args.width % 4:
        parser.error("Supply a tokenizer snapshot and positive steps with width divisible by four")
    device = require_device(args.device)
    torch.manual_seed(args.seed)
    state = load_state(args.load) if args.load else None
    expected = args.sha256 or (state.get("sha256") if state else None)
    tok = load_tokenizer(args.tokenizer, expected or (TOKENIZER_SHA256 if args.tokenizer == TOKENIZER else None))
    digest = tokenizer_sha256(tok)
    bos, eos = special_ids(tok)
    cfg = GPTConfig(sequence_len=16, vocab_size=tok.get_vocab_size(), n_layer=2,
                    n_head=4, n_kv_head=2, n_embd=args.width)
    model = build_model(state["config"] if state else cfg, device=device,
                        weights=state["model"] if state else None)
    lineage = load_experiment(args.load, state, digest) if state else None
    if args.prompt:
        print(generate(model, [[bos, *tok.encode(args.prompt)]], tok, eos)[0])
        return
    out = new_run(args.output_root, "addition")
    rows = [{"prompt": f"{a}+{b}=", "answer": str(a+b)}
            for a in range(10) for b in range(10)]
    if not state:
        write_jsonl(out / "train.jsonl", rows)
    write_jsonl(out / "seen_val.jsonl", rows)
    prompts = [[bos, *tok.encode(row["prompt"])] for row in rows]
    inputs, labels = supervised_batch([encode_supervised(tok, row["prompt"], row["answer"], bos, eos,
                                                       model.config.sequence_len) for row in rows], bos, device)
    opt, _ = optimizer(model, lr=0.002)
    for step in range(args.steps + 1):
        if step % 25 == 0 or step == args.steps:
            preds = generate(model, prompts, tok, eos)
            score = sum(p["ended"] and p["output"] == r["answer"] for p, r in zip(preds, rows, strict=True))
            print(step, "seen_exact_match", score / len(rows), flush=True)
            if state or score == len(rows) or step == args.steps:
                break
        model.train()
        opt.zero_grad(set_to_none=True)
        update(model, opt, supervised_loss(model, inputs, labels))
    if not state:
        publish(out / "model.pt", dict(model=model.state_dict(), config=asdict(cfg), step=step, sha256=digest),
                experiment="addition", train=out / "train.jsonl", validation=out / "seen_val.jsonl",
                training_config={"budget": args.steps, "device": args.device}, model_seed=args.seed, data_seed=None,
                supervised_tokens=step * labels.ne(-1).sum().item(), optimizer={"kind": "Muon/AdamW", "lr": .002})
    write_json(out / "seen_predictions.json", [r | p for r, p in zip(rows, preds, strict=True)], indent=2)
    write_json(out / "metrics.json", {"schema_version": 1, "run_id": out.name, "sample_count": len(rows),
               "seen_exact_match": score / len(rows), "data_provenance": lineage["status"] if lineage else "verified",
               "training_updates": state["step"] if state else step}, indent=2)
    if score != len(rows):
        raise SystemExit("Seen-set criterion unmet")


if __name__ == "__main__":
    main()
