"""Build a local Mandarin curriculum, or evaluate a checkpoint on unseen replies."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from nanochat.training_routes.admission import prompt_key, required_text
from scripts.daily_zh import dump

SOURCE = Path(__file__).resolve().parents[1] / "data/dialogue_zh.tsv"


def corpus(path=SOURCE):
    splits = dict(train=[], dev=[], test=[])
    seen, groups = set(), set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            turns = row["prompt"].split("|")
            if len(turns) % 2 != 1 or prompt_key(row["chosen"]) == prompt_key(row["rejected"]):
                raise ValueError(f"Invalid dialogue {row}")
            key = prompt_key(turns[-1])
            group = required_text(row["group_id"], "group_id")
            if key in seen or group in groups:
                raise ValueError("Duplicate final prompt or group")
            seen.add(key)
            groups.add(group)
            messages = [dict(role=("user", "assistant")[i % 2], content=required_text(t, "turn"))
                        for i, t in enumerate(turns)]
            splits[row["split"]].append(dict(group_id=group, domain=row["domain"], prompt=messages,
                                              chosen=row["chosen"], rejected=row["rejected"]))
    if not all(splits.values()):
        raise ValueError("Missing split")
    return splits


def export(root, source, step, steps):
    if steps < 2 or step < 0:
        raise ValueError("Need at least two updates and a nonnegative source step")
    splits = corpus()
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for split in ("train", "dev"):
        rows = splits[split]
        dump(root / f"{split}.dpo", rows)
        dump(root / f"{split}.distill", (
            dict(group_id=r["group_id"], messages=r["prompt"] + [dict(role="assistant", content=r["chosen"])])
            for r in rows))
        dump(root / f"{split}.cpt", (dict(group_id=r["group_id"], text=r["prompt"][-1]["content"]) for r in rows))
        if split == "train":
            dump(root / "answers.cpt", (dict(group_id=r["group_id"], text=r["chosen"]) for r in rows))
            single = [dict(r, prompt=r["prompt"][0]["content"]) for r in rows if len(r["prompt"]) == 1]
            dump(root / "reward.train", single[:-3])
            dump(root / "reward.dev", single[-3:])
            dump(root / "online.jsonl", (dict(group_id=r["group_id"], prompt=r["prompt"]) for r in single[:-3]))
        else:
            dump(root / "online.dev", (dict(r, prompt=r["prompt"][0]["content"]) for r in rows
                                       if len(r["prompt"]) == 1))
    schedule = root / "schedule.json"
    schedule.write_text(json.dumps([
        dict(start_step=1, weights=dict(train=3, answers=1)),
        dict(start_step=steps//2+1, weights=dict(train=1, answers=3))]))
    stages = []
    for mode in ("cpt", "distill", "dpo"):
        args = ["--train", str(root / f"train.{mode}"), "--validation", str(root / f"dev.{mode}")]
        if mode == "cpt":
            args += ["--task", "answers", str(root / "answers.cpt"), "--sampling-schedule",
                     str(schedule), "--lr-decay", "cosine"]
        gates = [dict(split="validation", metric="loss", op="max_increase", value=0)]
        if mode == "dpo":
            gates.append(dict(split="validation", metric="preference_accuracy", op="min", value=0.5))
        stages.append(dict(name=mode, mode=mode, args=args, steps=steps, gates=gates,
                           output_dir=str(root / mode)))
    plan = dict(version=1, profile="formal", source=dict(dir=str(source.resolve()), step=step), stages=stages)
    (root / "pipeline.json").write_text(json.dumps(plan, indent=2), encoding="utf8")


def evaluate(source, step, split, output, device):
    import torch
    from nanochat.checkpoint_manager import build_model
    from scripts.kd_generate import generate, InvalidAnswer

    model, tok, meta = build_model(source, step, torch.device(device), "eval")
    results = []
    for r in corpus()[split]:
        try:
            reply = generate(model, tok, r["prompt"], 192)
        except InvalidAnswer:
            reply = None
        results.append(dict(**r, response=reply, exact=reply == r["chosen"], checkpoint=meta["checkpoint_id"],
                            review="pending"))
    dump(output, results)
    print(json.dumps(dict(split=split, n=len(results), exact=sum(r["exact"] for r in results),
                          unfinished_or_invalid=sum(r["response"] is None for r in results),
                          data_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--evaluate", choices=("dev", "test"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.source_dir, args.source_step, args.evaluate, args.output, args.device)
    else:
        export(args.output, args.source_dir, args.source_step, args.steps)
