"""Paired checkpoint scoring on an explicit, disjoint prompt partition."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from eval.eval_buckets import _Counter, length_bucket
from eval.fixed_scoring import score_case
from nanochat.checkpoint_manager import load_model, tokenizer_sha256
from nanochat.local_recipe import digest


def _prompt(tok, case):
    messages = case["messages"] + [dict(role="assistant", content="")]
    return tok.render_for_completion({"messages": messages})


def select(rows, split, *, tokenizer=None):
    if split not in ("dev", "test"):
        raise ValueError("only held-out partitions can be scored")
    seen, ids, selected = set(), set(), []
    for r in rows:
        if r["split"] not in ("train", "dev", "test"):
            raise ValueError("unknown partition")
        key = digest(_prompt(tokenizer, r) if tokenizer is not None else r["messages"])
        if key in seen or r["id"] in ids:
            raise ValueError("duplicate prompt or sample identity across suite")
        ids.add(r["id"])
        seen.add(key)
        if r["split"] == split:
            selected.append(r)
    if not selected:
        raise ValueError("empty evaluation split")
    return selected


@torch.inference_mode()
def measure(model, tok, case, budget):
    prompt = _prompt(tok, case)
    answer = tok.encode(case["answer"])
    eos = tok.encode_special("<|assistant_end|>")
    size = len(case["answer"].encode())
    if not size or not answer or budget < 1 or len(prompt)+max(len(answer), budget) > model.config.sequence_len:
        raise ValueError(f"empty answer or context budget exceeded for {case['id']}")
    device = model.get_device()
    x = torch.tensor([prompt + answer[:-1]], device=device)
    logits = model(x)[0, -len(answer):].float()
    gold = torch.tensor(answer, device=device)
    nats = torch.nn.functional.cross_entropy(logits, gold, reduction="sum").item()
    top = int((logits.argmax(-1) == gold).sum())
    output = []
    for _ in range(budget):
        token = int(model(torch.tensor([prompt+output], device=device), logits_mode="last").flatten().argmax())
        if token == eos:
            break
        output.append(token)
    text = tok.decode(output)
    scores = score_case({"metric": "exact", **case}, text)
    subject = case.get("subject")
    return dict(id=case["id"], domain=case["domain"], source=case["source_id"], language=case["language"],
                task=case["task"], text_length=length_bucket(size), context_length=length_bucket(len(prompt)),
                nats=nats, tokens=len(answer), bytes=size, top=top, em=scores["strict_correct"],
                correct=scores["normalized_correct"], ended=token == eos,
                repeated=any(text[i:i+2] == text[i+2:i+4] for i in range(len(text)-3)),
                subject=(subject in text) if subject else None)


def matrix(runs):
    result, previous = [], None
    for stage, checkpoint, records in runs:
        current = {r["id"]: r["correct"] for r in records}
        if (not current or len(current) != len(records) or
                (previous is not None and current.keys() != previous.keys())):
            raise ValueError("need identical, unique case IDs")
        groups = defaultdict(list)
        for row in records:
            groups["all", "all"].append(row)
            for key in ("source", "domain", "language", "text_length", "context_length", "task"):
                groups[key, row[key]].append(row)
        for (key, value), group in groups.items():
            acc = _Counter()
            for r in group:
                if not math.isfinite(r["nats"]) or r["tokens"] <= 0 or r["bytes"] <= 0:
                    raise ValueError("invalid token or byte denominator")
                acc.add_document(r["nats"], r["bytes"], r["tokens"], False, True)
            stats = acc.report()
            count = len(group)
            subjects = [r["subject"] for r in group if r["subject"] is not None]
            metrics = {k: sum(r[k] for r in group)/count for k in ("em", "correct", "ended", "repeated")}
            loss = stats["nll_nats"]/stats["target_count"]
            result.append(dict(stage=stage, checkpoint=checkpoint, axis=key, label=value, n=count,
                               loss=loss, nats_per_token=loss, bpb=stats["bpb"],
                               top1=sum(r["top"] for r in group)/stats["target_count"], **metrics,
                               subject_n=len(subjects), subject=sum(subjects)/len(subjects) if subjects else None,
                               gained=sum(r["correct"] and not previous[r["id"]] for r in group) if previous else None,
                               lost=sum(not r["correct"] and previous[r["id"]] for r in group) if previous else None))
        previous = current
    return result


def write(folder, rows, protocol):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "matrix.json").write_text(json.dumps(dict(protocol=protocol, rows=rows), ensure_ascii=False,
                                                  allow_nan=False, indent=2), encoding="utf-8")
    with (folder / "matrix.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (folder / "matrix.md").open("w", encoding="utf-8") as f:
        print("|".join(rows[0]), "|".join(["---"]*len(rows[0])), sep="\n", file=f)
        for row in rows:
            print("|".join(str(v).replace("|", r"\|") if v is not None else "—" for v in row.values()), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--run", nargs=3, action="append", metavar=("STAGE", "TAG", "STEP"), required=True)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--attention-backend", choices=("sdpa", "fa2", "fa2-torch", "fa3"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.suite.read_text(encoding="utf-8").splitlines()]
    suite = None
    protocol = dict(split=args.split, sha256=digest(rows), budget=args.budget, backend=args.attention_backend, checkpoints=[])
    runs = []
    for stage, tag, step in args.run:
        model, tok, meta = load_model(stage, torch.device(args.device), "eval", model_tag=tag, step=int(step),
                                      attention_backend=args.attention_backend)
        protocol["checkpoints"].append(dict(stage=stage, tag=tag, step=int(step), id=meta.get("checkpoint_id")))
        tokenizer_hash = tokenizer_sha256(tok)
        if protocol.setdefault("tokenizer", tokenizer_hash) != tokenizer_hash:
            raise ValueError("tokenizer mismatch")
        if suite is None:
            suite = select(rows, args.split, tokenizer=tok)
        runs.append((stage, f"{tag}/{step}", [measure(model, tok, r, args.budget) for r in suite]))
        del model
    write(args.output, matrix(runs), protocol)
