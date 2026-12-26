"""Offline reference metrics. A correct stop is never an answer label."""

from collections import Counter
import hashlib
import json
import math
import re
import torch.nn.functional as F
from eval.near_overlap import _normalize, _shingles
from eval.paired_compare import paired_stats


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def inventory(raw, split, training=()):
    if split not in ("dev", "test"):
        raise ValueError("Probe selection is dev/test only")
    rows = [json.loads(s) for s in raw.splitlines()]
    seen = {}
    audit = []
    ids = set()
    chosen = []
    for r in rows:
        if (
            r["id"] in ids
            or r["split"] not in ("train", "dev", "test")
            or r["version"] != "zh-probe-1"
        ):
            raise ValueError("Invalid probe identity")
        ids.add(r["id"])
        prompt = "\n".join([*r.get("history", []), r["prompt"]])
        key = _normalize(prompt)
        if not key or (key in seen and seen[key] != r["split"]):
            raise ValueError("Cross-split prompt")
        seen[key] = r["split"]
        if r["split"] == split:
            chosen.append(r)
            audit.append(
                dict(
                    id=r["id"],
                    raw=digest(prompt.encode()),
                    normalized=digest(key.encode()),
                    pair=digest((key + "\0" + _normalize(r["answer"])).encode()),
                    max_overlap=0.0,
                )
            )
    if not chosen:
        raise ValueError("Empty evaluation split")
    probes = [_normalize(r["prompt"]) for r in chosen]
    grams = [_shingles(k, 4) for k in probes]
    for path in training:
        with path.open(encoding="utf8") as f:
            for line in f:
                text = _normalize(
                    json.dumps(json.loads(line), ensure_ascii=False)
                    if path.suffix == ".jsonl"
                    else line
                )
                parts = _shingles(text, 4)
                for k, g, a in zip(probes, grams, audit):
                    if k in text:
                        raise ValueError("Training prompt overlap: " + a["id"])
                    if g:
                        a["max_overlap"] = max(
                            a["max_overlap"], len(g & parts) / len(g)
                        )
    return chosen, audit


def counts(logits, targets, byte_lengths, *, mask=None, padding=None, ignore_index=-1):
    valid = targets != ignore_index
    if mask is not None:
        valid &= mask.bool()
    if padding is not None:
        valid &= ~padding.bool()
    y = targets[valid]
    x = logits[valid].float()
    if not x.isfinite().all() or (y < 0).any() or (y >= x.size(-1)).any():
        raise ValueError("Bad scored position")
    lengths = byte_lengths[y]
    losses = F.cross_entropy(x.double(), y, reduction="none")
    best = x.argsort(dim=-1, descending=True, stable=True)[:, :5]
    return Counter(
        nats=losses.sum().item(),
        tokens=y.numel(),
        bytes=lengths.sum().item(),
        byte_nats=losses[lengths > 0].sum().item(),
        correct=(best[:, 0] == y).sum().item(),
        top5=(best == y[:, None]).any(1).sum().item(),
        positions=targets.numel(),
        padding=0 if padding is None else padding.bool().sum().item(),
    )


def metrics(c):
    if not c["tokens"]:
        raise ValueError("No scored tokens")
    loss = c["nats"] / c["tokens"]
    return dict(
        loss=loss,
        nats_per_token=loss,
        bits_per_token=loss / math.log(2),
        bpb=c["byte_nats"] / (c["bytes"] * math.log(2)) if c["bytes"] else None,
        ppl=math.exp(loss) if loss < 709 else None,
        top1=c["correct"] / c["tokens"],
        top5=c["top5"] / c["tokens"],
        effective_tokens=c["tokens"],
        effective_bytes=c["bytes"],
        padding_ratio=c["padding"] / c["positions"],
    )


def score(row, text, reason, tokens, expected_ids):
    pred = text.strip()
    exact = pred == row["answer"]
    common = sum((Counter(tokens) & Counter(expected_ids)).values())
    f1 = 2 * common / max(1, len(tokens) + len(expected_ids))

    def repeat(xs):
        return 1 - len(set(xs)) / len(xs) if xs else 0.0

    fmt = bool(pred) and "\ufffd" not in pred
    if row["task"] == "format":
        try:
            fmt = type(json.loads(pred)) is list
        except (ValueError, RecursionError):
            fmt = False
    if row["task"] in ("math", "number", "quantity", "transfer"):
        fmt = bool(re.fullmatch("[0-9]+", pred))
    out = dict(
        exact=exact,
        correct=exact and reason == "eos",
        token_f1=f1,
        format_ok=fmt,
        eos=reason == "eos",
        truncated=reason == "length",
        empty=not pred,
        repeat_token=repeat(tokens),
        repeat_ngram=repeat(list(zip(tokens, tokens[1:], tokens[2:]))),
        repeat_sentence=repeat([s for s in re.split("[。！？\\n]", pred) if s.strip()]),
        loop=any(
            tokens[-k:] * 3 == tokens[-3 * k :] for k in range(1, len(tokens) // 3 + 1)
        ),
        length=len(tokens),
    )
    if "facts" in row:
        checks = {
            k: f in pred
            for k, f in zip(
                ("subject", "verb", "entity", "number", "negative"),
                row["facts"],
                strict=True,
            )
        }
        checks["object"] = checks["entity"]
        out.update(
            **checks,
            all_facts=all(checks.values()),
            compression=1 - len(pred) / len(row["source"]),
            style_reference=exact,
            manual_review=bool(pred and not exact),
        )
    out["failure"] = (
        "empty"
        if not pred
        else "truncated"
        if out["truncated"]
        else "abnormal_stop"
        if not out["eos"]
        else "format"
        if not fmt
        else None
        if exact
        else "reference_mismatch"
    )
    return out


def compare(a, b, minimum, drop):
    if not a or [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Unpaired evaluation")
    stats = paired_stats(
        [(x["correct"], y["correct"]) for x, y in zip(a, b)], [x["group_id"] for x in a]
    )
    ci = stats["bootstrap_ci95"]
    status = (
        "insufficient"
        if stats["groups"] < minimum or not ci
        else "regression"
        if ci[1] < -drop
        else "improvement"
        if ci[0] > 0
        else "inconclusive"
    )
    return dict(
        **stats,
        status=status,
        relative=stats["delta"] / stats["baseline"] if stats["baseline"] else None,
        forgotten=[x["id"] for x, y in zip(a, b) if x["correct"] and not y["correct"]],
    )
