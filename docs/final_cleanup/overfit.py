"""Bounded CUDA tests. Run from the repository with PYTHONPATH=. and a fresh output path."""
import argparse
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from nanochat.checkpoint_manager import build_model
from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.training_routes.encoding import encode_row

DEVICE = torch.device("cuda")
TASKS = ("copy", "reverse", "case", "digits", "sum", "retell", "shorten")


def examples(task, count, validation=False):
    rows = []
    for j in range(count):
        i = j + (200 if validation else 0)
        x = chr(97 + i % 26) + str((i // 26) % 10) + chr(97 + (7 * i + 3) % 26)
        a, b = 1 + i // 17, 1 + i % 17
        who = "小" + "明林云风雨红雪白丽华春乐星山海青月秋兰宁"[i % 20]
        obj = "苹果 梨子 草莓 桃子 橘子 葡萄 香蕉 西瓜 橙子 芒果 书 本子".split()[i // 20]
        text = f"{who}买了{obj}。"
        prompt, answer = {
            "copy": ("原样复制：" + x, x),
            "reverse": ("按字符倒序：" + x, x[::-1]),
            "case": ("字母转大写：" + x, x.upper()),
            "digits": (f"只提取数字：{x}号{i % 10}箱", x[1] + str(i % 10)),
            "sum": (f"只写结果：{a}+{b}", str(a + b)),
            "retell": (f"用“买了”复述：{who}购买了{obj}。", text),
            "shorten": (f"去掉时间和地点：昨天{who}在商店买了{obj}。", text),
        }[task]
        rows.append((prompt, answer))
    return rows


def encode(tok, pair):
    q, a = pair
    row = {"messages": [dict(role="user", content=q), dict(role="assistant", content=a)]}
    (((x, y),),) = encode_row(row, "distill", tok, 4096)
    prefix = tok.render_for_completion(row)
    e = tok.encode_special("<|assistant_end|>")
    assert x[:len(prefix)] == prefix and x[0] == tok.get_bos_token_id()
    assert y == [-100] * (len(prefix) - 1) + tok.encode(a) + [e]
    assert tok.decode(tok.encode(a)) == a and tok.decode(tok.encode(q)) == q
    return x, y, prefix, a


def padded(rows, pad):
    width = max(map(len, rows))
    return torch.tensor([list(r) + [pad] * (width - len(r)) for r in rows], device=DEVICE)


@torch.inference_mode()
def evaluate(model, tok, records, limit=28):
    model.eval()
    stop = tok.encode_special("<|assistant_end|>")
    answers, probs, ids, lengths = [], [], [], []
    for i in range(0, len(records), 32):
        group = records[i:i+32]
        prefixes = [r[2] for r in group]
        x = padded(prefixes, tok.get_bos_token_id())
        pos = torch.tensor(list(map(len, prefixes)), device=DEVICE)
        ix = torch.arange(len(group), device=DEVICE)
        done = torch.zeros_like(pos, dtype=torch.bool)
        generated = []
        for k in range(limit):
            logits = model(x)[ix, pos - 1].float()
            nxt = logits.argmax(-1)
            if k == 0:
                probs.extend(logits.softmax(-1)[:, stop].tolist())
                ids.extend(nxt.tolist())
            generated.append(nxt)
            done |= nxt == stop
            if done.all():
                break
            x = F.pad(x, (0, 1), value=tok.get_bos_token_id())
            x[ix, pos] = nxt
            pos += 1
        for raw in torch.stack(generated, dim=1).tolist():
            n = raw.index(stop) if stop in raw else len(raw)
            answers.append((tok.decode(raw[:n]), stop in raw))
            lengths.append(n)
    correct = sum(finished and output == row[-1]
                  for (output, finished), row in zip(answers, records, strict=True))
    n = len(records)
    return dict(n=n, correct=correct, empty=sum(not a for a, _ in answers),
                eos_first=ids.count(stop), p_eos=sum(probs)/n, length=sum(lengths)/n,
                truncated=sum(not b for _, b in answers), first_ids=ids, outputs=answers)


def experiment(source, task, n, lr, fixed, updates=None):
    started = time.monotonic()
    torch.manual_seed(42)
    policy = resolve_precision_policy(DEVICE, "float32")
    m, t, meta = build_model(source, 20, DEVICE, "train", attention_backend="sdpa",
                             precision_policy=policy, allow_precision_change=True)
    apply_precision_policy(policy)
    train = [encode(t, r) for r in examples(task, n)]
    dev = [encode(t, r) for r in examples(task, 12, True)]
    assert not {tuple(r[2]) for r in train} & {tuple(r[2]) for r in dev}
    x = padded([r[0] for r in train], t.get_bos_token_id())
    y = padded([r[1] for r in train], -100)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, fused=True)
    weights = [m.transformer.wte.weight, m.lm_head.weight]
    history = []
    steps = updates or {1: 64, 8: 128, 32: 192, 128: 320}[n]
    rng = random.Random(459)
    order = []
    for step in range(1, steps+1):
        if not order:
            order = rng.sample(range(n), n)
        batch, order = order[:16], order[16:]
        m.train()
        opt.zero_grad(set_to_none=True)
        labels = y[batch]
        logits = m(x[batch])
        loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        trace = step == 1 or step % 32 == 0
        if trace:
            before = [p.detach().clone() for p in weights]
            grad = [p.grad.float().norm().item() for p in weights]
        opt.step()
        if trace:
            change = [(p.detach()-v).abs().max().item() for p, v in zip(weights, before)]
            history.append(dict(step=step, loss=loss.item(), norm=g.item(), grad=grad, delta=change))
            if not fixed and step >= 32 and loss.item() < .06 and step < steps:
                fit = evaluate(m, t, train)
                if fit["correct"] == n:
                    break
    # Same symbols in new combinations, in addition to disjoint unseen numbers.
    recombine = None
    if task in ("copy", "reverse", "case", "digits") and n >= 8:
        other = []
        samples = examples(task, n)
        for k in range(min(n, 12)):
            q, expected = samples[k]
            head, text = q.split("：")
            second = samples[(k+1) % n][0].split("：")[1]
            if task == "digits":
                text = text[:4] + second[4:]
                expected = text[1] + text[4]
            else:
                text = text[:2] + second[2:]
                expected = {"copy": text, "reverse": text[::-1], "case": text.upper()}[task]
            other.append(encode(t, (head + "：" + text, expected)))
        assert not {tuple(r[2]) for r in train} & {tuple(r[2]) for r in other}
        recombine = evaluate(m, t, other)
    return dict(recombine=recombine, task=task, n=n, steps=step, lr=opt.param_groups[0]["lr"],
                checkpoint=meta["checkpoint_id"], dtype=str(m.compute_dtype), history=history,
                supervised=(y != -100).sum().item(),
                train=evaluate(m, t, train), dev=evaluate(m, t, dev), seconds=time.monotonic()-started)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--lr", default=0.0004, type=float)
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 8, 32, 128], choices=[1, 8, 32, 128])
    p.add_argument("--updates", type=int, choices=range(1, 1025), metavar="1..1024")
    a = p.parse_args()
    with a.destination.open("x", encoding="utf8") as stream:
        for size in a.sizes:
            for task in a.tasks:
                r = experiment(a.source, task, size, a.lr, a.fixed, a.updates)
                print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
                print(task, size, r["steps"], r["train"]["correct"], r["dev"]["correct"], r["seconds"], flush=True)

