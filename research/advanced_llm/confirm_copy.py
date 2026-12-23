"""Confirm value transfer and query sensitivity without updating the frozen weights."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random

import torch

from advanced_llm.checkpoint import read, record, source_id
from advanced_llm.config import unique
from advanced_llm.model import build
from nanochat.tokenizer import RustBPETokenizer
from . import copy_replay as replay
from . import prompt_copy as pc

HERE = Path(__file__).resolve()
FROZEN = "28017ef75db2f4cae2956874257fc064220dd8e632282b1e367c44633b71b700"
SEED = 2026122403


def fresh():
    seen = set().union(*pc.pool(), *pc.VALUES, {"1294", "6371"})
    rng = random.Random(SEED)
    numbers = rng.sample([f"{i:04}" for i in range(10000) if f"{i:04}" not in seen], 128)
    for pair in range(64):
        names = rng.sample(pc.NAMES, 2)
        values = numbers[pair * 2 : pair * 2 + 2]
        for group in ("copy", "select"):
            for pick in (0, 1):
                text = pc.task(names, values, pick, group, None)
                yield (
                    dict(
                        group=group,
                        pair=pair,
                        side=pick,
                        expected=values[pick],
                        body=pc.digest(text.encode()),
                    ),
                    text,
                )


def rescore(rows):
    suite = list(fresh())
    pc.require(len(rows) == len(suite), "Incomplete set")
    stats = Counter()
    for i, (row, (case, _)) in enumerate(zip(rows, suite, strict=True)):
        pc.require(all(row[k] == v for k, v in case.items()), "Wrong case")
        ids = row["ids"]
        pc.require(
            len(ids) == row["output_tokens"] <= 16
            and row["terminal"] == 260
            and row["stop"] == ("budget" if len(ids) == 16 else "end")
            and all(type(x) is int and 0 <= x < 13000 and x != 260 for x in ids),
            "Bad tokens",
        )
        group = case["group"]
        pc.require(row["input_tokens"] == (17 if group == "copy" else 29), "Length mismatch")
        ok = ids == list(case["expected"].encode()) and row["stop"] == "end"
        stats[group] += ok
        if group == "select" and case["side"]:
            prev = rows[i - 1]
            first = list(prev["expected"].encode())
            second = list(case["expected"].encode())
            stats["both"] += ok and prev["ids"] == first
            stats["changed"] += ids != prev["ids"]
            stats["always_first"] += ids == prev["ids"] == first
            stats["always_second"] += ids == prev["ids"] == second
    return dict(stats)


def frozen():
    raw = (HERE.parent / "benchmarks" / "A1_copy_replay.json").read_bytes()
    pc.require(pc.digest(raw) == FROZEN, "Replay archive drift")
    report = json.loads(raw, object_pairs_hook=unique)
    replay.verify(report)
    return report["arms"]


def verify(report):
    parts = frozen()
    pc.require(
        report["seed"] == SEED
        and report["source"] == pc.digest(HERE.read_bytes())
        and report["prior"] == FROZEN
        and set(report["runs"]) == set(parts),
        "Protocol mismatch",
    )
    inputs = []
    for arm, run in report["runs"].items():
        pc.require(run["weights"] == parts[arm]["checkpoints"][-1], "Wrong weights")
        pc.require(run["scores"] == rescore(run["rows"]), "Score mismatch")
        inputs.append([r["prompt_sha256"] for r in run["rows"]])
    pc.require(inputs[0] == inputs[1] and len(set(inputs[0])) == 256, "Prompt mismatch")


def confirm(root, tokenizer):
    pc.require(
        torch.cuda.device_count() == 1
        and torch.cuda.is_bf16_supported()
        and int(os.environ.get("WORLD_SIZE", 1)) == 1
        and "LOCAL_RANK" not in os.environ
        and "RANK" not in os.environ,
        "Single BF16 GPU",
    )
    parts = frozen()
    blob = tokenizer.read_bytes()
    recipe = replay.configured()
    pc.require(pc.digest(blob) == pc.reference()["identity"]["sources"]["tokenizer"], "Tokenizer drift")
    tok = RustBPETokenizer.from_snapshot_bytes(blob, expected_vocab_size=recipe.model.vocab)
    report = dict(source=pc.digest(HERE.read_bytes()), prior=FROZEN, seed=SEED, runs={})
    for arm, rec in parts.items():
        state, stamp = read(root / arm / f"step-{replay.N:06}.json")
        pc.require(
            stamp == rec["checkpoints"][-1]
            and json.loads(json.dumps(state["identity"])) == rec["identity"]
            and source_id(recipe) == rec["identity"]["source"]
            and replay.environment(torch.device("cuda")) == rec["identity"]["environment"],
            "Mismatched run",
        )
        model = build(recipe, torch.device("cuda"))
        model.load_state_dict(state["model"], strict=True)
        rows = pc.predict(model, tok, "chat", fresh())
        report["runs"][arm] = dict(weights=stamp, rows=rows, scores=rescore(rows))
    verify(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    if args.root and args.tokenizer:
        data = confirm(args.root, args.tokenizer)
        record(args.path, data)
    elif not args.root and not args.tokenizer:
        data = json.loads(args.path.read_bytes(), object_pairs_hook=unique)
        verify(data)
    else:
        parser.error("Supply both root and tokenizer or neither")
    for name, item in data["runs"].items():
        print(name, item["scores"])
