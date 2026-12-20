"""Audit the frozen tool-call SFT experiment after two independent evaluations."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from experiments.tool_call import build_examples, training_pairs
from nanochat.checkpoint_manager import build_model


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path("outputs/tool_call_v1")
    checkpoint = root / "sft"
    suite = json.loads((root / "suite.json").read_bytes())
    keys = suite["train_keys"]
    pairs = [json.loads(line) for line in (root / "training_pairs.jsonl").read_bytes().splitlines()]
    if pairs != list(training_pairs(keys)):
        raise ValueError("Exported training pairs differ from reconstructed pairs")
    _, tokenizer, meta = build_model(checkpoint, 600, torch.device("cpu"), "eval")
    examples = build_examples(tokenizer, keys)
    train_prompts = set()
    for tokens, labels, _ in examples:
        first_target = next(index for index, label in enumerate(labels) if label != -1)
        train_prompts.add(tuple(tokens[:first_target + 1]))
    train_keys = set(map(tuple, keys))
    def prefix_for(messages):
        return tuple(tokenizer.render_for_completion({"messages": [
            *messages, {"role": "assistant", "content": ""}]}))

    if any(prefix_for([{"role": "user", "content": p["prompt"]}]) not in train_prompts for p in pairs):
        raise ValueError("Positive control failed to recover a known training prompt")
    collisions = []
    primary_ids = set()
    for index, (group, prompt, _, fields) in enumerate(suite["cases"]):
        if group not in ("combination", "new_names"):
            continue
        primary_ids.add(index)
        prefix = tokenizer.render_for_completion({"messages": [
            {"role": "user", "content": prompt}, {"role": "assistant", "content": ""}]})
        key = tuple(fields[field] for field in ("path", "column", "operation"))
        if tuple(prefix) in train_prompts or key in train_keys:
            collisions.append(index)
    if collisions or len(primary_ids) != 24 or len(examples) != len(keys) + 192:
        raise ValueError(f"Unexpected split membership or counts: {collisions}")
    first, second = [json.loads(path.read_bytes()) for path in (args.first, args.second)]
    if first != second or first["checkpoint_id"] != meta["checkpoint_id"]:
        raise ValueError("Replay or checkpoint mismatch")
    expected = Counter((i, a) for i in range(len(suite["cases"])) for a in range(5))
    if Counter((r["index"], r["attempt"]) for r in first["rows"]) != expected:
        raise ValueError("Incomplete evaluation")
    metrics = {}
    for mode in ("greedy", "sampled"):
        rows = [r for r in first["rows"] if r["index"] in primary_ids and
                bool(r["attempt"]) == (mode == "sampled")]
        metrics[mode] = {"attempts": len(rows), **{
            field: sum(r[field] for r in rows) for field in ("exact_call", "passed")}}
    files = [root / "suite.json", root / "training_pairs.jsonl", checkpoint / "meta_000600.json",
             checkpoint / "model_000600.pt", *sorted((checkpoint / "tokenizers").glob("*.json")),
             Path("experiments/tool_call.py"), Path("experiments/stats_cold_start.py"),
             Path("experiments/tool_cold_start.py"), Path("scripts/kd_generate.py")]
    chinese_suite = Path("eval/zh_capability_dev_v1.jsonl")
    files.append(chinese_suite)
    chinese = [json.loads((args.output.parent / f"chinese-{run}.json").read_bytes()) for run in "ab"]
    if chinese[0]["items"] != chinese[1]["items"] or chinese[0]["protocol"] != chinese[1]["protocol"]:
        raise ValueError("Chinese suite replay mismatch")
    items = chinese[0]["items"]
    if len(items) != 15 or any(prefix_for(item["prompt_messages"]) in train_prompts for item in items):
        raise ValueError("Chinese suite size or prompt overlap check failed")
    report = dict(checkpoint_id=meta["checkpoint_id"], parent_id=meta["source_checkpoint_id"],
                  files_sha256={str(p): digest(p.read_bytes()) for p in files},
                  train_keys=len(keys), reconstructed_examples=len(examples),
                  training_ids_and_labels_sha256=digest(encoded([(x, y) for x, y, _ in examples])),
                  train_unique_first_turn_prefixes=len(train_prompts), primary_cases=len(primary_ids),
                  primary_split_collisions=collisions, all_attempts=len(first["rows"]),
                  historical_report_equal=first == json.loads((root / "sft.json").read_bytes()),
                  replay_sha256=digest(encoded(first)), torch_version=str(torch.__version__),
                  chinese_items=len(items), chinese_strict=sum(item["strict_correct"] for item in items),
                  metrics=metrics)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
