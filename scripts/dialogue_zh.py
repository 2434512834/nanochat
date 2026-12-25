"""Build a local Mandarin curriculum, or evaluate a checkpoint on unseen replies."""
import argparse
import csv
import json
from pathlib import Path

from eval.promotion import preference_gates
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


def export(root, source, step, steps, *, device="cpu"):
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
            # Retain the historical single-turn reward holdout. The multi-turn
            # training case was appended after it and must reach both learners.
            held = [r for r in rows if len(r["prompt"]) == 1][-3:]
            training = [r for r in rows if r not in held]
            if not training or len(held) != 3:
                raise ValueError("Insufficient dialogue data for an independent reward split")
            dump(root / "reward.train", training)
            dump(root / "reward.dev", held)
            dump(root / "online.jsonl", (dict(group_id=r["group_id"], prompt=r["prompt"]) for r in training))
        else:
            dump(root / "online.dev", rows)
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
            gates.extend(preference_gates())
        stages.append(dict(name=mode, mode=mode, args=args, steps=steps, gates=gates,
                           output_dir=str(root / mode)))
    plan = dict(version=1, profile="formal", source=dict(dir=str(source.resolve()), step=step), stages=stages,
                dev_gate=dict(suite=str(SOURCE.parents[1] / "eval/zh_capability_dev_v1.jsonl"),
                              sha256="a315a88fc978e84d0247b3a4b26bce51810af1ffa43e9317289549b4209246cb",
                              min_accuracy=0, max_drop=0.02, max_domain_drop=0.05))
    (root / "pipeline.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    # Separate loss/pair validation from greedy promotion. Leave sealed test untouched.
    development = splits["dev"]
    if len(development) < 4:
        raise ValueError("Need at least three validation pairs and an independent promotion prompt")
    dump(root / "rft.validation.jsonl", development[:3])
    dump(root / "rft.dev.jsonl", development[3:])
    for name, actions in (("rft", ["rft"]), ("iterative", ["rft", "dpo"])):
        config = dict(strategy="general", source=plan["source"], run_dir=str(root / f"{name}-run"),
                      train=str(root / "train.dpo"), validation=str(root / "rft.validation.jsonl"),
                      dev=str(root / "rft.dev.jsonl"), actions=actions, steps=steps, rounds=3, patience=2,
                      device=device, mine=dict(candidates=6, max_tokens=128))
        (root / f"{name}.json").write_text(json.dumps(config, indent=2), encoding="utf8")


from eval.chinese import evaluate_dialogue_zh as evaluate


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
        export(args.output, args.source_dir, args.source_step, args.steps, device=args.device)
