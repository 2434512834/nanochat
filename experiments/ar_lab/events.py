"""Compare candidate selection policies on held-out pairs of Chinese documents with shared prefixes."""
import argparse
import itertools
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer
from nanochat.checkpoint_manager import tokenizer_sha256
from nanochat.reasoning.phrases import score_pairs


def cases(split):
    if split not in ("train", "test", "rewrite"):
        raise ValueError("Unknown split")
    names = ["材料"+c for c in "甲乙丙丁戊己庚辛壬癸"]
    for i, j in itertools.combinations(range(10), 2):
        if (j-i in (1, 9)) == (split == "train"):
            continue
        for a, b in ((names[i], names[j]), (names[j], names[i])):
            for left, right in (("已寄出", "拟寄出"), ("未寄出", "已寄出"), ("拟寄出", "未寄出"),
                                ("已寄出", "未寄出"), ("拟寄出", "已寄出"), ("未寄出", "拟寄出")):
                if split == "rewrite":
                    prompt = f"发件日志：{a}（{left}），{b}（{right}）。实际送出了哪一份？只答材料名，都没寄出答都没有。"
                else:
                    prompt = f"记录：{a}{left}；{b}{right}。哪份材料已经寄出？只答材料名，都没寄出答都没有。"
                gold = a if left == "已寄出" else b if right == "已寄出" else "都没有"
                yield prompt, (a, b, "都没有"), gold


def encode(tok, split):
    end = tok.encode_special("<|assistant_end|>")
    rows = []
    for question, choices, reference in cases(split):
        prefix = tok.render_next_turn(question)
        options = [tok.encode(text) + [end] for text in choices]
        rows.append((prefix, options, tok.encode(reference)+[end]))
    return rows


def tensors(rows, device):
    length = max(len(p)+len(y)-1 for p, _, y in rows)
    x, labels = [], []
    for p, _, y in rows:
        pad = length - len(p)-len(y)+1
        x.append(p+y[:-1]+[0]*pad)
        labels.append([-1]*(len(p)-1)+y+[-1]*pad)
    return torch.tensor(x, device=device), torch.tensor(labels, device=device)


@torch.inference_mode()
def constrained(model, rows):
    """Greedy token masking, including every shared prefix and the end marker."""
    active = [(i, p, choices) for i, (p, choices, _) in enumerate(rows)]
    output = [None] * len(rows)
    while active:
        buckets = {}
        for i, p, choices in active:
            if len(choices) == 1:
                output[i] = choices[0]
                continue
            start = len(p) - len(rows[i][0])
            common = start
            while len({a[common] for a in choices}) == 1:
                common += 1
            prefix = p + choices[0][start:common]
            buckets.setdefault(len(prefix), []).append((i, prefix, choices, common))
        active = []
        for group in buckets.values():
            x = torch.tensor([entry[1] for entry in group], device=model.get_device())
            last = model(x, logits_mode="last")[:, 0].tolist()
            for (i, p, choices, j), scores in zip(group, last, strict=True):
                token = max((a[j] for a in choices), key=scores.__getitem__)
                active.append((i, p+[token], [a for a in choices if a[j]==token]))
    return output


@torch.inference_mode()
def evaluate(model, rows, budget):
    model.eval()
    buckets, predictions = {}, {}
    for i, (prefix, _, _) in enumerate(rows):
        buckets.setdefault(len(prefix), []).append(i)
    device = model.get_device()
    for size, indexes in buckets.items():
        ids = torch.tensor([rows[i][0] for i in indexes], device=device)
        for _ in range(budget):
            h = model(ids, logits_mode="hidden")[:, -1]
            logits = model._project_logits(h)
            ids = torch.cat([ids, logits.argmax(-1, keepdim=True)], dim=1)
        predictions.update(zip(indexes, ids[:, size:].tolist(), strict=True))
    free = [predictions[i][:len(g)] == g for i, (_, _, g) in enumerate(rows)]
    result = dict(total=len(rows), free=sum(free))
    # Only the visible options enter the scoring function, including the explicit null option.
    pairs = [(p, a) for p, options, _ in rows for a in options]
    scores = score_pairs(model, pairs, batch_size=64)
    masked = constrained(model, rows)
    hits, missing, none, wins, repairs, valid, partial = [], [], [], [], [], [], []
    for i, (_, choices, gold) in enumerate(rows):
        values = scores[3*i:3*i+3]
        top = max(values)
        pick = choices[values.index(top)] if values.count(top)==1 else None
        hits.append(pick == gold)
        draft = next((a for a in choices if predictions[i][:len(a)] == a), None)
        valid.append(draft is not None)
        repairs.append((draft if draft is not None else pick) == gold)
        # A deliberately incomplete set drops the first listed option regardless of the key.
        missing.append(gold not in choices[1:])
        partial.append(values[1] != values[2] and choices[1 if values[1]>values[2] else 2] == gold)
        if gold == choices[2]:
            none.append(pick == gold)
        else:
            wins.append(pick == gold)
    result.update(ranked=sum(hits), fixed=sum(b and not a for a,b in zip(free,hits)),
                  broken=sum(a and not b for a,b in zip(free,hits)),
                  null_hits=sum(none), null_total=len(none), named_hits=sum(wins), named_total=len(wins),
                  incomplete_unreachable=sum(missing), incomplete_correct=sum(partial),
                  masked=sum(a==g for a,(_,_,g) in zip(masked, rows, strict=True)),
                  repaired=sum(repairs), valid=sum(valid),
                  repair_broken=sum(a and not b for a,b in zip(free,repairs)),
                  groups_repaired=sum(all(repairs[i:i+12]) for i in range(0,len(rows),12)),
                  groups_free=sum(all(free[i:i+12]) for i in range(0,len(rows),12)),
                  groups_ranked=sum(all(hits[i:i+12]) for i in range(0,len(rows),12)))
    model.train()
    return result


def run(seed, train, held, tok, budget, steps, device):
    torch.manual_seed(seed)
    model = GPT(GPTConfig(sequence_len=192, n_layer=2, n_head=4, n_kv_head=2, n_embd=64,
                          ffn_activation="swiglu", ffn_hidden_dim=176, vocab_size=tok.get_vocab_size(),
                          compute_dtype="float32")).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    params = list(model.parameters())
    from nanochat.training_routes.mixed_optimizer import mixed_optimizer
    optimizer = mixed_optimizer(model, lr=.003, weight_decay=.01)
    x, y = train
    indices = torch.randint(x.size(0), (steps,24), generator=torch.Generator().manual_seed(seed+7812)).to(device)
    initial = model.lm_head.weight.detach().clone()
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    elapsed = 0.
    for step, batch in enumerate(indices,1):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        inputs, labels = x[batch], y[batch]
        valid = labels >= 0
        h = model(inputs, logits_mode="hidden")[valid]
        loss = F.cross_entropy(model._project_logits(h), labels[valid])
        if not loss.isfinite():
            raise ValueError("nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        if device.type=="cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter()-start
        if step in (60,120,steps):
            row = dict(mode="baseline", seed=seed, step=step, seconds=elapsed, loss=loss.item(),
                       grad_norm=norm.item(), lm_change=(model.lm_head.weight-initial).norm().item(),
                       supervised=int((y[indices[:step]]>=0).sum()), params=sum(p.numel() for p in params))
            for name, examples in held.items():
                row[name] = evaluate(model, examples, budget)
            yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    tok = get_tokenizer()
    device = torch.device(args.device)
    examples = encode(tok, "train")
    train = tensors(examples, device)
    held = {split: encode(tok,split) for split in ("test","rewrite")}
    # Budget is fixed from the training vocabulary, including the end marker.
    budget = max(len(a) for _, choices, _ in examples for a in choices)
    print("tokenizer", tokenizer_sha256(tok), "budget", budget, "examples", len(examples))
    with args.out.open("x",encoding="utf8") as out:
        for seed in (11,22,33):
            for row in run(seed, train, held, tok, budget, args.steps, device):
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(seed,row["step"],row["test"]["free"],row["rewrite"]["free"],flush=True)


if __name__=="__main__":
    main()
