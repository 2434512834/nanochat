"""Short, controlled copy experiments. Run from project root, PYTHONPATH=.:docs/final_cleanup."""

from pathlib import Path
import os
import json
import random
import time
import torch
from torch.nn import functional as F
from overfit import examples, encode, padded, evaluate, DEVICE
from nanochat.checkpoint_manager import build_model
from nanochat.common import resolve_precision_policy
from nanochat.gpt import GPT

O = Path(os.environ["O"])
B = Path(os.environ["B"])
Z = Path(os.environ["Z"])
END = "<|assistant_end|>"


def load(which="base", depth=None):
    source, step = {"800": (Z / "sft1", 800), "3000": (Z / "sft2", 3000)}.get(
        which, (B, 20)
    )
    torch.manual_seed(42)
    m, t, meta = build_model(
        source,
        step,
        DEVICE,
        "train",
        attention_backend="sdpa",
        precision_policy=resolve_precision_policy(DEVICE, "float32"),
        allow_precision_change=True,
    )
    if which == "random":
        cfg = m.config
        cfg.n_layer = depth or 4
        torch.manual_seed(42)
        m = GPT(cfg).to(DEVICE)
        m.init_weights()
        m.configure_attention_backend(DEVICE, "sdpa")
    elif which not in ("base", "800", "3000"):
        m.load_state_dict(
            torch.load(O / (which + ".pt"), map_location=DEVICE, weights_only=True),
            strict=True,
        )
    return m, t


def mode(m, arm):
    for block in m.transformer.h:
        block.attn.exact_short_backward = arm == "exact"
        block.attn.kl_only_indexer = arm == "detach"
        block.attn.dense_warmup = arm == "dense"


def params(m):
    sets = {key: [] for key in ("main", "head", "emb", "scalars")}
    for name, p in m.named_parameters():
        group = (
            "head"
            if name.startswith("lm_head.")
            else "emb"
            if name == "transformer.wte.weight"
            else "scalars"
            if p.ndim < 2
            else "main"
        )
        sets[group].append(p)
    return sets


def params_before(m):
    return {
        k: p.detach().clone() for k, p in m.named_parameters() if p.grad is not None
    }


@torch.no_grad()
def stats(m, before, lr):
    # Called after the update. Gradients are the actual clipped values.
    names = []
    vals = []
    for key, p in m.named_parameters():
        if key not in before:
            continue
        names.append(key)
        a = before[key]
        d = p - a
        g = p.grad
        vals.append(
            torch.stack(
                [
                    a.norm(),
                    g.norm(),
                    g.amin(),
                    g.amax(),
                    (g == 0).float().mean(),
                    d.norm(),
                    d.norm() / a.norm().clamp_min(1.0e-12),
                    (d != 0).float().mean(),
                ]
            )
        )
    measures = [
        "norm",
        "grad_norm",
        "grad_min",
        "grad_max",
        "zero_fraction",
        "delta",
        "relative",
        "changed",
    ]
    values = {
        k: dict(zip(measures, v)) for k, v in zip(names, torch.stack(vals).tolist())
    }
    for k, p in m.named_parameters():
        values.setdefault(k, {"grad_norm": None})["lr"] = lr[id(p)]
    return values


@torch.inference_mode()
def assess(m, t, records, limit=16, detail=False):
    m.eval()
    result = evaluate(m, t, records, limit=limit)
    nll = count = hits = 0
    pe = pc = 0.0
    for i in range(0, len(records), 32):
        r = records[i : i + 32]
        ix = torch.arange(len(r), device=DEVICE)
        x = padded([z[0] for z in r], t.get_bos_token_id())
        y = padded([z[1] for z in r], -100)
        pos = torch.tensor([len(z[2]) - 1 for z in r], device=DEVICE)
        logits = m(x).float()
        nll += F.cross_entropy(
            logits.flatten(0, 1), y.flatten(), reduction="sum"
        ).item()
        count += int((y != -100).sum())
        first = logits[ix, pos]
        gold = y[ix, pos]
        prob = first.softmax(-1)
        pe += prob[:, t.encode_special(END)].sum().item()
        pc += prob[ix, gold].sum().item()
        hits += int((first.argmax(-1) == gold).sum())
    if not detail:
        result["outputs"] = result["outputs"][:3]
        result.pop("first_ids")
    result.update(
        first=hits, p_end=pe / len(records), p_gold=pc / len(records), loss=nll / count
    )
    return result


def splits(t, task, n):
    pairs = examples(task, n)
    unseen = examples(task, 12, True)
    prompts = [(q.replace("原样复制：", "请复制："), a) for q, a in pairs[:16]]
    mix = []
    for j, (q, v) in enumerate(pairs[: min(n, 16)]):
        new = v[:2] + pairs[(j + 1) % n][1][2:]
        mix.append(("原样复制：" + new, new))
    sets = dict(train=pairs, unseen=unseen)
    if task == "copy":
        sets.update(
            template=prompts,
            longer=[("原样复制：" + x + x[0], x + x[0]) for _, x in pairs[:16]],
            both=[("请复制：" + v, v) for _, v in unseen],
        )
        if n > 1:
            sets["recombine"] = mix
    res = {k: [encode(t, p) for p in rows] for k, rows in sets.items()}
    train = {tuple(r[2]) for r in res["train"]}
    assert len(train) == n and all(
        not train.intersection(tuple(r[2]) for r in rows)
        for k, rows in res.items()
        if k != "train"
    )
    return res


def train(
    name,
    n=128,
    arm="detach",
    main=4e-4,
    head=4e-4,
    emb=None,
    scalars=None,
    steps=320,
    batch=16,
    source="base",
    depth=None,
    task="copy",
    save=False,
    wd=0.01,
    clip=1.0,
    warmup=0,
    tail=0,
    records=None,
    seed=459,
    trace=True,
    ordered=False,
):
    start = time.monotonic()
    m, t = load(source, depth)
    mode(m, arm)
    sets = splits(t, task, n) if records is None else records(t)
    rows = sets["train"]
    x = padded([r[0] for r in rows], t.get_bos_token_id())
    y = padded([r[1] for r in rows], -100)
    lengths = [(len(r[0]), sum(z != -100 for z in r[1])) for r in rows]
    rates = dict(main=main, emb=emb or main, head=head, scalars=scalars or main)
    groups = [
        dict(params=ps, lr=rates[key], label=key) for key, ps in params(m).items()
    ]
    opt = torch.optim.AdamW(groups, lr=main, weight_decay=wd, fused=True)
    rng = random.Random(seed)
    order = []
    hist = []
    inputs = supervised = 0
    for i in range(1, steps + 1):
        if not order:
            order = (
                list(range(len(rows)))
                if ordered
                else rng.sample(range(len(rows)), len(rows))
            )
        ids, order = order[:batch], order[batch:]
        inputs += sum(lengths[j][0] for j in ids)
        supervised += sum(lengths[j][1] for j in ids)
        factor = min(
            1.0, i / max(warmup, 1), 0.1 + 0.9 * (steps - i) / tail if tail else 1.0
        )
        for g in opt.param_groups:
            g["lr"] = rates[g["label"]] * factor
        opt.zero_grad(set_to_none=True)
        m.train()
        out = m(x[ids])
        loss = F.cross_entropy(out.flatten(0, 1).float(), y[ids].flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), clip or float("inf"), error_if_nonfinite=True
        )
        check = trace and i in (1, steps)
        if check:
            before = params_before(m)
        opt.step()
        if i in (1, 8, 32, 64, 128, 256, steps) or i % 128 == 0:
            record = dict(
                step=i,
                loss=loss.item(),
                grad=norm.item(),
                factor=factor,
                clip=min(1.0, clip / (norm.item() + 1e-6)) if clip else 1.0,
            )
            if check:
                record["layers"] = stats(
                    m,
                    before,
                    {id(p): g["lr"] for g in opt.param_groups for p in g["params"]},
                )
                del before
            hist.append(record)
    if save:
        with (O / (name + ".pt")).open("xb") as f:
            torch.save(m.state_dict(), f)
    # Evaluate every trained model through the actual sparse inference path.
    mode(m, "original")
    summaries = {key: assess(m, t, rows, detail=save) for key, rows in sets.items()}
    r = dict(
        name=name,
        n=len(rows),
        source=source,
        task=task,
        arm=arm,
        steps=steps,
        batch=batch,
        rates=rates,
        seed=seed,
        ordered=ordered,
        weight_decay=wd,
        clip=clip,
        warmup=warmup,
        tail=tail,
        params=sum(p.numel() for p in m.parameters()),
        layers=m.config.n_layer,
        width=m.config.n_embd,
        heads=m.config.n_head,
        vocab=m.config.vocab_size,
        history=hist,
        sets=summaries,
        input_tokens=inputs,
        supervised=supervised,
        elapsed=time.monotonic() - start,
    )
    with (O / (name + ".json")).open("x") as f:
        json.dump(r, f, ensure_ascii=False, allow_nan=False)
    print(
        name,
        [(k, d["correct"], d["n"], d["empty"]) for k, d in summaries.items()],
        round(hist[-1]["grad"], 3),
        round(r["elapsed"], 1),
        flush=True,
    )
    return r


if __name__ == "__main__":
    train("positive8", 8, "original", main=1e-4, steps=256, save=True, ordered=True)
    train("original8", 8, "original", steps=256, save=True, ordered=True)
    train("detach8", 8, "detach", steps=256, save=True, ordered=True)
    train("detach128", save=True)
    train("dense128", arm="dense", save=True)
    train("original128", arm="original", save=True)
