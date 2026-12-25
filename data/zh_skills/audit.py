"""Offline data checks against the actual nanochat reader, tokenizer and loss masks."""

import argparse
import json
from pathlib import Path

from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_routes.admission import SplitGuard
from nanochat.training_routes.encoding import encode_row
from tasks.lccc import LCCC

from .build import check, messages, public
from .core import SPLITS, digest, dump
from .evaluate import read


def check_data(root, snapshot):
    manifest = json.loads((root / "manifest.json").read_bytes())
    for path, h in manifest["files"].items():
        if digest((root / path).read_bytes()) != h:
            raise ValueError(path)
    tok = RustBPETokenizer.from_snapshot_bytes(snapshot.read_bytes())
    end = tok.encode_special("<|assistant_end|>")
    result = {
        "tokenizer_sha256": digest(snapshot.read_bytes()),
        "vocabulary": tok.get_vocab_size(),
    }
    guard = SplitGuard("distill")
    allrows = []
    for split in reversed(SPLITS):
        rows = read(root, split, "tasks")
        sft = read(root, split, "sft")
        allrows += rows
        if split != "train":
            assert read(root, split, "prompts") == list(map(public, rows))
        ds = LCCC(root / "parquet", "val" if split == "validation" else split)
        assert len(rows) == len(sft) == ds.num_examples()
        token_total, targets, max_len, over, graphemes = 0, 0, 0, 0, 0
        for i, (task, sample) in enumerate(zip(rows, sft, strict=True)):
            assert ds.get_example(i) == sample == messages(task)
            guard.check(sample, split != "train")
            for msg in sample["messages"]:
                v = msg["content"]
                ids = tok.encode(v)
                assert v == tok.decode(ids) == "".join(tok.decode_stream(ids))
                graphemes += len(v)
            (((x, y),),) = encode_row(sample, "distill", tok, 4096)
            assert y[-1] == end and len(x) == len(y)
            prefix = tok.render_for_completion(
                {
                    "messages": public(task)["messages"]
                    + [{"role": "assistant", "content": ""}]
                }
            )
            assert x[: len(prefix)] == prefix
            assert y[len(prefix) - 1 :] == tok.encode(task["expected_output"]) + [end]
            if not task["context"]:
                assert all(v == -100 for v in y[: len(prefix) - 1])
            token_total += len(x)
            targets += sum(t != -100 for t in y)
            max_len = max(max_len, len(x))
            over += int(len(x) > 2048)
        result[split] = {
            "rows": len(rows),
            "codepoints": graphemes,
            "tokens": token_total,
            "targets": targets,
            "max_length": max_len,
            "over2048": over,
        }
    result["skills"] = len(check(allrows))
    lookup = {r["task_id"]: r for r in allrows if r["split"] == "train"}
    ids = read(root, "ids", "compact")
    slim = read(root, "train", "compact")
    assert slim == [messages(lookup[i["task_id"]]) for i in ids]
    result["compact"] = {
        "rows": len(slim),
        "tokens": sum(len(tok.render_conversation(m)[0]) - 1 for m in slim),
    }
    for subset in ("plans", "compact/P0", "compact/P1", "compact/P2"):
        guard = SplitGuard("distill")
        for split in ("validation", "train"):
            for r in read(root, split, subset):
                guard.check(r, split == "validation")
                assert len(list(encode_row(r, "distill", tok, 4096))) == 1
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    info = check_data(args.root, args.snapshot)
    print(dump(info))
    args.report.write_text(json.dumps(info, indent=2), encoding="utf8")
