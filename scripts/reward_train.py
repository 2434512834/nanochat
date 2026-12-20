"""Frozen GPT readout for paired, outcome and cumulative step supervision."""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import build_model
from nanochat.training_routes.admission import SplitGuard, prompt_key, required_text
from scripts.post_train import read_rows


@torch.no_grad()
def feature(model, ids, start):
    x = ids if torch.is_tensor(ids) else torch.tensor([ids], device=next(model.parameters()).device)
    if x.size(1) > model.config.sequence_len:
        raise ValueError("Reward context too long")
    if not 0 < start < x.size(1) - 1:
        raise ValueError("Empty reward response")
    return model(x, logits_mode="hidden")[0, start:-1].float().mean(0)


def examples(row, kind):
    if kind == "pair":
        a, b = (required_text(row[k], k) for k in ("chosen", "rejected"))
        if prompt_key(a) == prompt_key(b):
            raise ValueError("Equal preference replies")
        yield [a, b], 1
    elif kind == "outcome":
        yield [required_text(row["response"], "response")], row["label"]
    else:
        steps, labels = row["completions"], row["labels"]
        if not isinstance(steps, list) or not steps or not isinstance(labels, list):
            raise ValueError("Expected steps and labels")
        prefix = []
        for step, label in zip(steps, labels, strict=True):
            prefix.append(required_text(step, "step"))
            yield ["\n".join(prefix)], label


def _feature_inputs(tok, rows, kind, length):
    from nanochat.stage_prefetch import Matrix
    for row in rows:
        if kind == "quality":
            tokens = tok.encode(required_text(row["text"], "text"))
            if not tokens or len(tokens) > length or type(row["label"]) not in (int, bool) or row["label"] not in (0, 1):
                raise ValueError("Need a nonempty in-context document and binary quality label")
            yield (row["label"], None), [Matrix([tokens])]
            continue
        user = {"role": "user", "content": required_text(row["prompt"], "prompt")}
        for replies, label in examples(row, kind):
            if type(label) not in (bool, int) or label not in (0, 1):
                raise ValueError("Expected binary reward")
            starts, inputs = [], []
            for reply in replies:
                ids, mask = tok.render_conversation({"messages": [user, {"role": "assistant", "content": reply}]})
                starts.append(mask.index(1))
                inputs.append(Matrix([ids]))
            yield (label, starts), inputs


@torch.no_grad()
def features(model, tok, rows, kind):
    from nanochat.stage_prefetch import batches
    xs, ys = [], []
    source = _feature_inputs(tok, rows, kind, model.config.sequence_len)
    for (label, starts), inputs in batches(source, next(model.parameters()).device):
        if starts is None:
            xs.append(model(inputs[0], logits_mode="hidden")[0].float().mean(0).cpu())
        else:
            vectors = [feature(model, x, start).cpu() for x, start in zip(inputs, starts, strict=True)]
            xs.append(vectors[0] - vectors[1] if kind == "pair" else vectors[0])
        ys.append(label)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.float32)


def fit(train, valid, kind, epochs):
    x, y = train
    if epochs < 1 or (kind != "pair" and y.unique().numel() < 2):
        raise ValueError("Need positive epochs and both binary classes")
    if kind == "pair" and not x.any():
        raise ValueError("Indistinguishable preference features")
    head = torch.nn.Linear(x.size(1), 1, bias=kind != "pair")
    torch.nn.init.zeros_(head.weight)
    if head.bias is not None:
        torch.nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=0.01)
    best = None
    started = time.monotonic()
    for epoch in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(head(x).flatten(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            logits = head(valid[0]).flatten()
            val = F.binary_cross_entropy_with_logits(logits, valid[1])
            if not torch.isfinite(val):
                raise ValueError("Nonfinite validation loss")
            if best is None or val.item() < best["loss"]:
                margin = logits * (2 * valid[1] - 1)
                best = dict(epoch=epoch+1, loss=val.item(), accuracy=((margin.sign()+1)/2).mean().item(),
                            weight=head.weight[0].clone(), bias=0. if head.bias is None else head.bias.item())
    best["training_examples"] = len(y)
    best["example_visits"] = len(y) * epochs
    best["fit_examples_per_second"] = len(y) * epochs / max(time.monotonic() - started, 1e-9)
    return best


def load_head(path, source_id, device, kinds=("pair", "outcome")):
    raw = Path(path).read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not source_id or state["source"] != source_id or state["kind"] not in kinds:
        raise ValueError("Expected matching reward head and checkpoint")
    return state, hashlib.sha256(raw).hexdigest(), state["weight"].to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    p.add_argument("--kind", choices=["pair", "outcome", "process", "quality"], required=True)
    for key in ("train", "validation", "output"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    hashes = {}
    validation = read_rows(a.validation, hashes)
    train = read_rows(a.train, hashes)
    guard = SplitGuard("cpt", include_documents=True) if a.kind == "quality" else SplitGuard("dpo")
    for rows, held in ((validation, True), (train, False)):
        for row in rows:
            guard.check(row, held)
    model, tok, meta = build_model(a.source_dir, a.source_step, torch.device(a.device), "eval")
    if not meta.get("checkpoint_id"):
        raise ValueError("Expected versioned source")
    result = fit(features(model, tok, train, a.kind), features(model, tok, validation, a.kind), a.kind, a.epochs)
    print(json.dumps({k: v for k, v in result.items() if k != "weight"}))
    result.update(source=meta["checkpoint_id"], inputs=hashes, kind=a.kind,
                  prompts=[prompt_key(r["text" if a.kind == "quality" else "prompt"]).hex() for r in train+validation])
    with open(a.output, "xb") as f:
        torch.save(result, f)


if __name__ == "__main__":
    main()
