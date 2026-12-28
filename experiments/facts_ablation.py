"""Small, isolated causal-generation probes. No production checkpoints or sealed data."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import tiktoken
import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN


LENGTHS = (3, 4, 5, 6, 7, 9, 10, 11, 12)
ARMS = ("fixed", "length", "pool", "spacing", "mixed", "facts", "longer", "cycle")
PAIR_ARMS = ("shuffled_facts", "paired_facts")


def facts(rng):
    a, b, c = rng.sample("林韩李周叶陈何孙王吴张沈", 3)
    x, y, z, w = rng.sample([str(i) for i in range(10)], 4)
    def ask(first, second):
        lines = [a+"="+first, b+"="+second]
        return ",".join(lines[::direction])+";"+a+"=?"
    direction = rng.choice([-1, 1])
    return [
        ("single", a+"="+x+";"+a+"=?", x),
        ("multi", ask(x, y), x),
        ("binding", a+"甲="+x+","+a+"乙="+y+";"+a+"乙=?", y),
        ("update", a+"="+x+","+a+"改为"+z+";"+a+"=?", z),
        ("distractor", ask(x, y).replace(";", ","+c+"="+w+";"), x),
        ("missing", ask(x, y).replace(";"+a, ";"+c)+"无则答无", "无"),
        ("swapped", ask(y, x), y),
        ("irrelevant", ask(x, z), x),
    ]


def encoded(tok, question, answer):
    ids, mask = tok.render_conversation({"messages": [
        {"role": "user", "content": question}, {"role": "assistant", "content": answer}]})
    start = mask.index(1)
    return ids[:start], ids[start:]


def corpus(tok, seed, *, contrasts=False):
    # The same held-out prompts, including length 8, for every seed and arm.
    dev, blocked = [], set()
    rng = random.Random(703)
    for i in range(32):
        for task, q, a in facts(rng):
            dev.append((task, i, q, a))
            blocked.add(q)
            if contrasts and task in ("multi", "swapped", "irrelevant", "missing"):
                # Keep the original test. Also test all four conditions with
                # identical instructions so the suffix cannot predict abstention.
                q = q.removesuffix("无则答无") + "无则答无"
                dev.append(("matched_"+task, i, q, a))
                blocked.add(q)
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    chinese = "春夏秋冬风雨雪山水河日月星天云花草木石金土白青红黄"
    for length in (4, 8, 13):
        for i in range(64):
            answer = "".join(rng.choices(chars, k=length))
            dev.append(("copy"+str(length), i, "复制"+answer, answer))
            blocked.add(answer)
            if length == 8:
                zh = "".join(rng.choices(chinese, k=8))
                dev.append(("zh8", i, "复制"+zh, zh))
                blocked.add(zh)
                if i < 8:
                    dev.append(("sparse8", i, "背景。"*16+"复制"+answer, answer))
    rng = random.Random(seed)
    train = []
    while len(train) < 128:
        items = facts(rng)
        if contrasts:
            matched = [(t, q.removesuffix("无则答无")+"无则答无", a)
                       for t, q, a in items if t in ("multi", "swapped", "irrelevant", "missing")]
            items += matched
        if all(q not in blocked for _, q, _ in items):
            train.append([encoded(tok, q, a) for _, q, a in items])
    pools = {}
    for n in LENGTHS:
        pool = []
        while len(pool) < 128:
            alphabet = chars if len(pool) % 2 else chinese
            s = "".join(rng.choices(alphabet, k=n))
            if s not in blocked:
                pool.append(s)
                blocked.add(s)
        pools[n] = pool
    return train, pools, dev


@torch.no_grad()
def assess(model, tok, dev):
    groups = defaultdict(list)
    for task, idx, question, answer in dev:
        x, y = encoded(tok, question, answer)
        groups[len(x), len(y)].append((task, idx, question, answer, x, y))
    rows = []
    model.eval()
    for (_, length), group in groups.items():
        ids = torch.tensor([row[4] for row in group])
        out = []
        for _ in range(length):
            t = model(ids, logits_mode="last").reshape(len(group), -1).argmax(-1)
            out.append(t)
            ids = torch.cat((ids, t[:, None]), 1)
        for (task, i, q, a, _, gold), generated in zip(group, torch.stack(out, 1).tolist(), strict=True):
            eos = gold[-1]
            answer = generated[:generated.index(eos)] if eos in generated else generated
            rows.append(dict(task=task, i=i, prompt=q, gold=a, prediction=tok.decode(answer),
                             ids=generated, ended=eos in generated, correct=generated == gold))
    totals, correct = Counter(), Counter()
    by = {}
    for row in rows:
        totals[row["task"]] += 1
        correct[row["task"]] += row["correct"]
        by[row["task"], row["i"]] = row
    for other in ("swapped", "irrelevant", "matched_swapped", "matched_irrelevant"):
        if other not in totals:
            continue
        ref = "matched_multi" if other.startswith("matched_") else "multi"
        pairs = [(by[ref, i], by[other, i]) for i in range(totals[ref])]
        for metric in ("both", "changed"):
            k = other + "_" + metric
            totals[k] = len(pairs)
            correct[k] = sum((a["correct"] and b["correct"]) if metric == "both"
                             else a["prediction"] != b["prediction"] for a, b in pairs)
    model.train()
    return {k: [correct[k], v] for k, v in totals.items()}, rows


def batch(items):
    width = max(len(x)+len(y)-1 for x, y in items)
    xs, ys = [], []
    for x, y in items:
        pad = width+1-len(x)-len(y)
        xs.append(x+y[:-1]+[0]*pad)
        ys.append([-1]*(len(x)-1)+y+[-1]*pad)
    return torch.tensor(xs), torch.tensor(ys)


def run(arm, seed, steps, directory):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tok = RustBPETokenizer(tiktoken.Encoding("facts", pat_str=SPLIT_PATTERN,
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={n: 256+i for i, n in enumerate(SPECIAL_TOKENS)}), "<|bos|>")
    train, pools, dev = corpus(tok, seed, contrasts=arm in PAIR_ARMS)
    model = GPT(GPTConfig(n_layer=2, n_embd=64, n_head=2, n_kv_head=2, window_pattern="L",
                          sequence_len=256, vocab_size=tok.get_vocab_size(), ffn_activation="swiglu",
                          compute_dtype="float32", embedding_precision="C",
                          dsa_top_k=128, dsa_score_gap=4., dsa_backward="visible"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for block in model.transformer.h:
        block.attn.full_sequence_backend = "torch"
    opt = mixed_optimizer(model, lr=.001, weight_decay=0.)
    trace = []
    # All copy arms see the same number of draws. Shuffling the same multiset
    # across batches isolates length mixing from changes in the example pool.
    rank = (ARMS+PAIR_ARMS).index(arm)
    count = steps * (2 if arm in ("longer", "cycle") else 1)
    period = count if arm == "cycle" else steps
    start = time.perf_counter()
    for epoch in range(count//steps):
        rows = []
        rng = random.Random(seed+100*epoch)
        for step in range(steps):
            n = 4 if rank == 0 else LENGTHS[step % len(LENGTHS)]
            for _ in range(8):
                size = 126 if not rank else 14 if rank == 1 else 126
                text = pools[n][rng.randrange(size)]
                left, right = rng.randrange(3), rng.randrange(3)
                if rank < 3:
                    left = right = 0
                rows.append(encoded(tok, "复制"+" "*left+text+" "*right, text))
        if rank >= 4:
            random.Random(seed+epoch).shuffle(rows)
        if arm in PAIR_ARMS:
            # Exactly the same training examples and number of updates. Only
            # regroup the facts. No development data or rewards enter training.
            examples = []
            for s in range(steps):
                group = rng.choice(train)
                start_at = (s%3)*4
                examples.extend(group[start_at:start_at+4])
            if arm == "shuffled_facts":
                random.Random(seed+901).shuffle(examples)
        for s in range(steps):
            step = s+steps*epoch
            subset = rows[s*8:(s+1)*8]
            if arm in PAIR_ARMS:
                subset = subset[:4] + examples[4*s:4*s+4]
            elif rank >= 5:
                subset = subset[:4] + [train[rng.randrange(len(train))][rng.randrange(8)] for _ in range(4)]
            x, y = batch(subset)
            lr = .001*min(1., (step+1)/20)*(.55+.45*math.cos(math.pi*min(step/period, 1.)))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss = model(x, y)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            trace.append([step+1, loss.item(), norm.item(), lr, int((y != -1).sum())])
    elapsed = time.perf_counter()-start
    # Real sparse backward on a copy row, outside the optimizer and timing.
    sparse = [encoded(tok, q, a) for task, _, q, a in dev if task == "sparse8"][:2]
    x, y = batch(sparse)
    assert x.size(1) > 128
    opt.zero_grad(set_to_none=True)
    sparse_loss = model(x, y)
    sparse_loss.backward()
    index_grad = float(model.transformer.h[0].attn.index_q.weight.grad.norm())
    assert math.isfinite(index_grad) and index_grad > 0
    scores, failures = assess(model, tok, dev)
    summary = dict(arm=arm, seed=seed, steps=count, period=period, seconds=elapsed,
                   targets=sum(r[-1] for r in trace), sparse_width=x.size(1), index_grad=index_grad,
                   suite_sha256=hashlib.sha256(json.dumps(dev).encode()).hexdigest(), scores=scores)
    if arm in PAIR_ARMS:
        summary["facts_multiset_sha256"] = hashlib.sha256(json.dumps(sorted(examples)).encode()).hexdigest()
    with (directory/f"{arm}-{seed}.json").open("x") as out:
        json.dump(dict(summary, trace=trace, predictions=failures), out)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=360)
    p.add_argument("--arms", nargs="+", choices=ARMS+PAIR_ARMS, default=ARMS)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True)
    for arm in args.arms:
        run(arm, args.seed, args.steps, args.output)
