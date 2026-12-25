"""Small native GPT intent experiment. No answer, payload or gold plans fed to inference."""

import argparse
import json
import random
import re
from pathlib import Path

import torch

from nanochat.gpt import GPT, GPTConfig

from .exact import MARK, apply


def clauses(q):
    head, sep, raw = q.partition(MARK)
    if not sep:
        natural = re.fullmatch(r"(?:请)?(?:把|将) (.+) ([^\s。！]+)[。！]?", q)
        if natural:
            return [natural[2]], natural[1]
    if not sep or not raw:
        raise ValueError("Missing text boundary")
    return re.split("，再|，然后|，最后|后再", re.sub("^先", "", head)), raw


def features(clause, alphabet):
    # A fixed terminator rather than padding at the end, so the last logit
    # always sees the complete instruction. OOV is a single character token.
    tokens = [alphabet.get(c, 1) for c in clause]
    if len(tokens) > 31:
        raise ValueError("Instruction too long")
    return [0] * (31 - len(tokens)) + tokens + [2]


def intent_model(vocab, device):
    cfg = GPTConfig(
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=96,
        sequence_len=32,
        vocab_size=max(128, len(vocab) + 3),
        compute_dtype="float32",
    )
    net = GPT(cfg).to(device)
    net.init_weights()
    net.configure_attention_backend(device, "sdpa")
    return net


def fit(train, device, steps=160):
    samples = {}
    for row in train:
        parts, _ = clauses(row["input"])
        for part, op in zip(parts, row["plan"], strict=True):
            if samples.setdefault(part, op) != op:
                raise ValueError("Conflicting instruction")
    vocab = {c: i + 3 for i, c in enumerate(sorted(set("".join(samples))))}
    classes = sorted(set(samples.values()))
    torch.manual_seed(459)
    rng = random.Random(99)
    net = intent_model(vocab, device).train()
    optim = torch.optim.AdamW(net.parameters(), lr=0.002)
    data = list(samples.items())
    protected = torch.tensor(
        [vocab[c] for c in "大小删去只仅不" if c in vocab], device=device
    )
    for step in range(steps):
        batch = rng.choices(data, k=96)
        x = torch.tensor([features(t, vocab) for t, _ in batch], device=device)
        y = torch.tensor([classes.index(v) for _, v in batch], device=device)
        # Simulate one unfamiliar character. Keep directions and negation visible.
        mask = (x >= 3) & ~torch.isin(x, protected)
        positions = (torch.rand(x.shape, device=device) * mask).argmax(1, keepdim=True)
        x.masked_fill_(
            mask
            & (torch.arange(x.size(1), device=device) == positions)
            & (torch.rand(len(x), 1, device=device) < 0.35),
            1,
        )
        optim.zero_grad(set_to_none=True)
        logits = net(x)[:, -1, : len(classes)]
        loss = torch.nn.functional.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite intent loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        if step in (0, steps - 1):
            print(step, loss.item())
    return net.eval(), vocab, classes


@torch.no_grad()
def evaluate(bundle, rows):
    model, alphabet, classes = bundle
    device = next(model.parameters()).device
    requests = [clauses(row["input"]) for row in rows]
    unique = sorted({part for parts, _ in requests for part in parts})
    ops = {}
    for i in range(0, len(unique), 128):
        part = unique[i : i + 128]
        x = torch.tensor([features(s, alphabet) for s in part], device=device)
        ids = model(x)[:, -1, : len(classes)].argmax(dim=-1).tolist()
        ops.update({s: classes[j] for s, j in zip(part, ids, strict=True)})
    scores = {}
    errors = []
    predictions = []
    for row, (parts, text) in zip(rows, requests, strict=True):
        plan = [ops[part] for part in parts]
        try:
            pred = apply(plan, text)
        except ValueError:
            pred = None
        right = plan == row["plan"]
        match = pred == row["expected_output"]
        predictions.append({"mode": "tool", "task_id": row["task_id"], "output": pred, "plan": plan})
        if not right or not match:
            errors.append(
                {
                    "task_id": row["task_id"],
                    "clauses": parts,
                    "predicted": plan,
                    "expected": row["plan"],
                }
            )
        for k in ("all", row["case"]):
            info = scores.setdefault(k, {"n": 0, "intent": 0, "exact": 0})
            info["n"] += 1
            info["intent"] += int(right)
            info["exact"] += int(match)
    return scores, errors, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    def read(split):
        with (args.root / "router" / (split + ".jsonl")).open(encoding="utf8") as f:
            return [v for v in map(json.loads, f) if v["plan"]]

    bundle = fit(read("train"), "cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, classes = bundle
    torch.save(
        {"weights": model.state_dict(), "vocab": vocab, "classes": classes},
        args.out / "intent.pt",
    )
    for split in ("validation", "test"):
        summary, errors, preds = evaluate(bundle, read(split))
        print(split, summary)
        (args.out / (split + ".json")).write_text(
            json.dumps(
                {"scores": summary, "errors": errors}, ensure_ascii=False, indent=2
            )
        )
        (args.out / (split + ".predictions.jsonl")).write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds)
        )


if __name__ == "__main__":
    main()
