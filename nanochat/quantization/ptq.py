"""Bounded replay of independent calibration tokens, one projection at a time."""

import hashlib
import random
import torch
import torch.nn.functional as F
from data.session_identity import SESSION_VERSION, compact_hash
from nanochat.training_routes.admission import read_jsonl_snapshot
from .codec import encode, decode, limits, parameters, normalized, groups, pack4


def _corpus(path, split):
    raw = path.read_bytes()
    rows = list(read_jsonl_snapshot(raw, path))
    if (
        split not in ("calibration", "development", "final")
        or not rows
        or any(
            r.get("split") != split
            or not isinstance(r.get("text"), str)
            or not r["text"].strip()
            or not isinstance(r.get("id"), str)
            or not r["id"]
            for r in rows
        )
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Invalid sample identity or split")
    return raw, rows


def _identities(rows):
    return {"ids": [r["id"] for r in rows],
            "text_hashes": [compact_hash(r["text"]) for r in rows]}


def corpus_identities(path, split):
    raw, rows = _corpus(path, split)
    return dict(sha256=hashlib.sha256(raw).hexdigest(), **_identities(rows))


def evaluation_binding(partitions):
    return {
        "development_sha256": partitions["development"]["sha256"],
        "final_sha256": partitions["final"]["sha256"],
        "normalization_version": SESSION_VERSION,
    }


def require_disjoint(before, after, *, description):
    for evidence in (before, after):
        records = evidence.get("text_hashes") if isinstance(evidence, dict) else None
        if not isinstance(records, list) or not records or not all(isinstance(v, str) and len(v) == 64 for v in records):
            raise ValueError(f"{description}: missing corpus identity evidence")
    if set(before["text_hashes"]).intersection(after["text_hashes"]):
        raise ValueError(f"{description}: overlapping quantization data (text_hashes)")


def samples(path, tok, c, split="calibration", length=256):
    raw, rows = _corpus(path, split)
    if split == "calibration":
        rows = random.Random(c.seed).sample(rows, c.calibration_samples)
    tokens = [tok.encode(r["text"])[:length] for r in rows]
    if min(map(len, tokens)) < 2:
        raise ValueError("Short calibration example")
    from nanochat.checkpoint_manager import tokenizer_sha256

    return tokens, dict(
        split=split,
        source=path.name,
        sha256=hashlib.sha256(raw).hexdigest(),
        seed=c.seed,
        **_identities(rows),
        length=length,
        count=len(rows),
        tokens=sum(map(len, tokens)),
        tokenizer=tokenizer_sha256(tok),
    )


def capture(model, tokens):
    def get(name):
        data = []

        def hook(module, args):
            data.append(args[0].detach().reshape(-1, args[0].size(-1)).float().clone())

        handle = model.get_submodule(name).register_forward_pre_hook(hook)
        try:
            for ids in tokens:
                model(torch.tensor([ids], device=model.get_device()))
        finally:
            handle.remove()
        if not data:
            raise ValueError("Unobserved module " + name)
        return torch.cat(data)

    return get


def statistics(x):
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite calibration")
    v = x.abs()
    p = torch.quantile(v.flatten()[:1000000], 0.999)
    return dict(
        amax=x.max().item(),
        absmax=v.max().item(),
        mean=x.mean().item(),
        std=x.std(unbiased=False).item(),
        p999=p.item(),
        outliers=(v.amax(0) > p).nonzero().flatten().tolist(),
        above_p999=(v > p).float().mean().item(),
    )


def gptq(w, x, c):
    if w.size(1) > c.max_hessian_width:
        raise ValueError("Hessian budget exceeded")
    x = x.double()
    h = x.T @ x / len(x)
    h.diagonal().add_(c.damping * h.diagonal().mean().clamp_min(1e-12))
    u = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True
    )
    work = w.double().clone()
    scales = []
    codes = []
    for j in range(w.size(1)):
        if j % c.group_size == 0:
            s, _ = parameters(work[:, j : j + c.group_size], c)
            scales.append(s)
        a = work[:, j : j + 1]
        q = normalized(a, c, s, None)
        codes.append(q)
        err = (a - q.double() * s) / u[j, j]
        work[:, j:] -= err * u[j, j:]
    if not torch.isfinite(work).all():
        raise ValueError("Nonfinite GPTQ compensation")
    q = torch.cat(codes, 1)
    return (
        pack4(q.byte() & 15) if c.weight_dtype == "int4" else q,
        torch.stack(scales, 1),
        None,
    )


def transform(w, c, x, fixed=None):
    if c.method != "rtn" and x is None:
        raise ValueError("Calibration required")
    stats = {} if x is None else statistics(x)
    d = None
    if c.method == "gptq":
        data = gptq(w, x, c)
    elif c.method in ("awq", "smoothquant"):
        best = float("inf")
        for alpha in (
            [c.alpha] if c.method == "smoothquant" else [0.0, 0.25, 0.5, 0.75, 1.0]
        ):
            if c.method == "smoothquant":
                scale = x.abs().amax(0).clamp_min(1e-5) ** alpha / w.abs().amax(
                    0
                ).clamp_min(1e-5) ** (1 - alpha)
            else:
                scale = x.abs().mean(0).clamp_min(1e-5) ** alpha
                scale = scale / (scale.max() * scale.min()).sqrt()
            scaled = w * scale
            torch.testing.assert_close(
                scaled.double() / scale.double(), w.double(), rtol=2e-7, atol=1e-12
            )
            candidate = encode(scaled, c)
            recon = decode(*candidate, w.size(1), c)
            mse = F.linear(x, recon / scale - w).double().square().mean().item()
            if mse < best:
                d, data, best = scale, candidate, mse
                stats.update(alpha=alpha, search_mse=mse)
        if d is None:
            raise ValueError("Failed scale search")
    else:
        data = encode(w, c, fixed)
    if c.weight_dtype in ("int8", "int4"):
        _, s, z = data
        raw = groups(w if d is None else w * d, c) / s + (0 if z is None else z)
        if c.granularity != "tensor":
            raw = raw.flatten(1)[:, : w.shape[1]]
        lo, hi = limits(c)
        stats.update(
            saturation=((raw.round() <= lo) | (raw.round() >= hi)).sum().item()
            / w.numel(),
            clipping=((raw.round() < lo) | (raw.round() > hi)).sum().item() / w.numel(),
        )
    return data, d, stats
