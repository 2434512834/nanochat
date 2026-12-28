"""Fit all 100 ordered additions. Seen validation only, no test split."""
import argparse
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from nanochat.gpt import GPTConfig
from experiments.arithmetic.common.dataset import write_json, write_jsonl
from experiments.arithmetic.common.generation import decode_until_eos, greedy_tokens
from experiments.arithmetic.common.model import build_model, load_state, save_state
from experiments.arithmetic.common.tokenizer import encode_prompt, load_tokenizer, special_ids
from experiments.arithmetic.common.training import optimizer, update


@torch.no_grad()
def generate(model, prompts, tok, eos, max_tokens=4):
    results = []
    for ids in greedy_tokens(model, prompts, max_tokens).tolist():
        output, ended, kept = decode_until_eos(tok, ids, eos)
        results.append(dict(output=output, ended=ended, ids=kept))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="dev-ignore/4060/regular/tokenizer")
    parser.add_argument("--sha256", default="bb73d65f6746afdcce0f149c7d765e88e0c4b86bd9d0adab89bf781a32cf3955")
    parser.add_argument("--load", type=Path)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    if args.prompt and not args.load:
        parser.error("--prompt requires --load")
    torch.manual_seed(42)
    tok = load_tokenizer(args.tokenizer, args.sha256)
    bos, eos = special_ids(tok)
    cfg = GPTConfig(sequence_len=16, vocab_size=tok.get_vocab_size(), n_layer=2,
                    n_head=4, n_kv_head=2, n_embd=256)
    model = build_model(cfg)

    def encode(text):
        return encode_prompt(tok, text, bos)

    if args.load:
        state = load_state(args.load, map_location="cuda")
        if state["sha256"] != args.sha256 or state["config"] != asdict(cfg):
            raise ValueError("Checkpoint configuration mismatch")
        model.load_state_dict(state["model"])
        if args.prompt:
            x = torch.tensor([encode(args.prompt)], device="cuda")
            print(generate(model, x, tok, eos)[0])
            return
    root = Path("dev-ignore/4060")
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="addition-", dir=root))
    print(out, torch.cuda.get_device_name(), asdict(cfg), flush=True)
    rows = [{"prompt": f"{a}+{b}=", "answer": str(a+b)}
            for a in range(10) for b in range(10)]
    for split in ("train", "seen_val"):
        write_jsonl(out / f"{split}.jsonl", rows)
    prompts = torch.tensor([encode(r["prompt"]) for r in rows], device="cuda")
    answers = [tok.encode(r["answer"]) + [eos] for r in rows]
    print("10-18 BPE", [tok.encode(str(i)) for i in range(10,19)], flush=True)
    width = max(map(len, answers))
    labels = torch.tensor([a + [-1]*(width-len(a)) for a in answers], device="cuda")
    inputs = torch.cat((prompts, labels[:, :-1].clamp_min(0)), dim=1)
    opt, _ = optimizer(model, lr=0.002)
    for step in range(2001):
        if step % 25 == 0:
            preds = generate(model, prompts, tok, eos)
            score = sum(p["ended"] and p["output"] == r["answer"] for p,r in zip(preds,rows))
            print(step, "seen exact", score, "/100", flush=True)
            if args.load or score == 100 or step == 2000:
                break
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(inputs)[:, -width:]
        loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), labels.flatten(), ignore_index=-1)
        update(model, opt, loss)
    if not args.load:
        save_state(out/"model.pt", dict(model=model.state_dict(), config=asdict(cfg), step=step,
                        sha256=args.sha256))
    write_json(out/"seen_predictions.json", [r | p for r,p in zip(rows,preds)], indent=2)
    if score != 100:
        raise SystemExit("Seen-set criterion unmet")


if __name__ == "__main__":
    main()
