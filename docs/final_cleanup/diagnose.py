"""Score after decoding. Run model inference only against a directory of public prompts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import torch

from nanochat.checkpoint_manager import build_model, find_last_step, CheckpointError
from nanochat.model_eligibility import EXCLUDED_IDS
from nanochat.training_routes.encoding import encode_row
from data.zh_skills.prompt_io import put, prompts
from data.zh_skills.free import responses


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def targets(tok, dataset, eos):
    lengths = []
    for row in dataset:
        (((x, y),),) = encode_row(row, "distill", tok, 4096)
        a = row["messages"][-1]["content"]
        prefix = tok.render_for_completion(row)
        assert x[:len(prefix)] == prefix
        assert y[len(prefix)-1:] == tok.encode(a) + [eos]
        assert x[0] == tok.get_bos_token_id()
        assert tok.decode(tok.encode(a)) == a
        if len(row["messages"]) == 2:
            assert all(v == -100 for v in y[:len(prefix)-1])
        lengths.append((sum(v != -100 for v in y), y.count(eos), len(a)))
    total, stops, _ = map(sum, zip(*lengths))
    return dict(rows=len(lengths), supervised=total, end_targets=stops, fraction=stops/total,
                empty=sum(n == 0 for _, _, n in lengths), unsupervised=sum(s == 0 for s, _, _ in lengths))


@torch.no_grad()
def diagnose(path, step, public_root, out):
    dev = torch.device("cuda")
    model, tok, meta = build_model(path, step, dev, "eval", attention_backend="sdpa")
    uid = meta["checkpoint_id"]
    assert uid in EXCLUDED_IDS
    try:
        find_last_step(path)
    except CheckpointError as exc:
        assert "diagnostic-only" in str(exc)
    else:
        raise AssertionError("Selected a failed model")
    assert find_last_step(path, purpose="resume") == step
    eos = tok.encode_special("<|assistant_end|>")
    rows = prompts(public_root, "test", True)
    assert not set(sys.modules) & {"data.zh_skills.exact", "data.zh_skills.intent", "data.zh_skills.evaluate"}
    decoded = list(responses(model, tok, rows, dev, 96))
    put(out / f"{step}.jsonl", decoded)
    outputs = {r["task_id"]: r for r in decoded}
    metrics = []
    for i, row in enumerate(rows):
        template = {"messages": row["messages"] + [dict(role="assistant", content="")]}
        ids = tok.render_for_completion(template)
        assert ids[0] == tok.get_bos_token_id() and ids[-1] == tok.encode_special("<|assistant_start|>")
        prefix = torch.tensor([ids], device=dev)
        logits = model(prefix, logits_mode="last")[0, -1].float()
        probs = logits.softmax(-1)
        values, choices = probs.topk(3)
        metrics.append(dict(id=row["task_id"], p_eos=probs[eos].item(), top=choices.tolist(), p=values.tolist()))
        if i < 10:
            model.train()
            future = tok.encode("独立的后缀")
            full = torch.tensor([ids + future], device=dev)
            last = model(full)[0, len(ids)-1].float()
            metrics[-1].update(causal_max_abs=(last-logits).abs().max().item(),
                               train_argmax=last.argmax().item())
            model.eval()
    put(out / f"first-{step}.jsonl", metrics)
    assert all(r["output"] or r["finished"] for r in decoded)
    data = meta["stage_training"]["inputs"]["train"]
    assert digest(Path(data["path"])) == data["sha256"]
    dataset = [json.loads(line) for line in Path(data["path"]).open()]
    tensors = [p for p in path.glob("*.pt")]
    return dict(uid=uid, step=step, device=str(dev), dtype=str(model.compute_dtype),
                sha256={p.name:digest(p) for p in tensors}, sizes={p.name:p.stat().st_size for p in tensors},
                eos=eos, bos=tok.get_bos_token_id(), start=ids[-1],
                special=sorted(tok.get_special_tokens()), n=len(rows),
                empty=sum(not r["output"] for r in decoded),
                first=Counter(x["top"][0] for x in metrics),
                p_eos=sum(x["p_eos"] for x in metrics)/len(metrics),
                avg_length=sum(len(tok.encode(x["output"])) for x in decoded)/len(rows),
                max_causal_delta=max(x["causal_max_abs"] for x in metrics[:10]),
                train_agree=sum(x["train_argmax"] == x["top"][0] for x in metrics[:10]),
                stopped=sum(r["finished"] for r in outputs.values()),
                training=targets(tok, dataset, eos))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("public", type=Path)
    p.add_argument("experiments", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    reports = [diagnose(args.experiments / f"sft{i}", step, args.public, args.out)
               for i, step in [(1, 800), (2, 3000)]]
    (args.out / "summary.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2))

