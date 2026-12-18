"""Export daily Mandarin classification tasks and verify sampled completions."""
import argparse
import csv
from nanochat.training_routes.admission import prompt_key
import json
from pathlib import Path
import unicodedata

SCENES = "物流 出行 餐饮 购物 工作 学习 居家 社交".split()
INTENTS = "请求 询问 告知 投诉 邀请 拒绝".split()
SOURCE = Path(__file__).resolve().parents[1] / "data/daily_zh.tsv"


def load(path=SOURCE):
    splits = {key: [] for key in ("train", "dev", "test")}
    seen = set()
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = "".join(c for c in unicodedata.normalize("NFKC", row["text"]) if c.isalnum())
            if not key or key in seen:
                raise ValueError(f"empty or duplicate: {row}")
            seen.add(key)
            if row["scene"] not in SCENES or row["intent"] not in INTENTS:
                raise ValueError(row)
            splits[row["split"]].append(row)
    for rows in splits.values():
        for field, labels in (("scene", SCENES), ("intent", INTENTS)):
            if {r[field] for r in rows} != set(labels):
                raise ValueError(f"incomplete {field} coverage")
    return splits


def prompt(row):
    return "按场景和主要意图分类，只答“场景/意图”。" + row["text"]


def answer(row):
    return row["scene"] + "/" + row["intent"]


def reward(row, reply):
    parts = reply.strip().split("/")
    if len(parts) != 2 or parts[0] not in SCENES or parts[1] not in INTENTS:
        return 0.0
    return (int(parts[0] == row["scene"]) + int(parts[1] == row["intent"])) / 2


def sample_id(row):
    return "daily-zh:" + prompt_key(row["text"]).hex()


def records(row, candidates=None):
    p, gold = prompt(row), answer(row)
    if candidates is None:
        wrong = INTENTS[(INTENTS.index(row["intent"]) + 1) % len(INTENTS)]
        candidates = [gold, row["scene"] + "/" + wrong]
    if not isinstance(candidates, list) or not all(isinstance(c, str) for c in candidates):
        raise ValueError("expected sampled replies")
    if not any(c.strip() == gold for c in candidates):
        return
    identity = dict(sample_id=sample_id(row), prompt=p)
    yield "distill", dict(**identity, response=gold, teacher="daily-zh-verifier")
    negatives = (c.strip() for c in candidates if c.strip() and c.strip() != gold)
    rejected = max(negatives, key=lambda c: reward(row, c), default=None)
    if rejected:
        yield "dpo", dict(**identity, chosen=gold, rejected=rejected)


def dump(path, rows):
    with path.open("x", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def export(directory, samples=None):
    splits = load()
    if samples is not None and (not isinstance(samples, dict) or
                                not set(samples) <= {r["text"] for r in splits["train"]}):
        raise ValueError("only train texts may be sampled")
    outputs = {}
    for split in ("train", "dev"):
        rows = splits[split]
        outputs[f"{split}.cpt.jsonl"] = [dict(text=r["text"], sample_id=sample_id(r)) for r in rows]
        tasks = {"distill": [], "dpo": []}
        for row in rows:
            replies = samples.get(row["text"], []) if samples is not None and split == "train" else None
            for task, item in records(row, replies):
                tasks[task].append(item)
        for task, items in tasks.items():
            if items:
                outputs[f"{split}.{task}.jsonl"] = items
            print(split, task, len(items))
    directory.mkdir(parents=True, exist_ok=False)
    for name, items in outputs.items():
        dump(directory / name, items)


def evaluate(split, predictions):
    rows = load()[split]
    if not isinstance(predictions, dict) or set(predictions) != {r["text"] for r in rows}:
        raise ValueError("expected exactly one prediction per evaluation text")
    scores = [reward(r, predictions[r["text"]]) for r in rows]
    return dict(n=len(rows), exact=scores.count(1) / len(rows), mean_reward=sum(scores) / len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    if args.predictions and not (args.output or args.samples):
        print(json.dumps(evaluate(args.split, json.loads(args.predictions.read_text(encoding="utf8")))))
    elif args.output and not args.predictions:
        export(args.output, json.loads(args.samples.read_text(encoding="utf8")) if args.samples else None)
    else:
        parser.error("provide --output [--samples] or --predictions")
