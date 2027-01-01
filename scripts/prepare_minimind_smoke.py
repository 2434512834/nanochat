"""Prepare deterministic, isolated miniature data for the 64M training entry points."""

import argparse
import json
from pathlib import Path
import random
import string
import subprocess
import sys

from data.parquet.quality import sha256_file
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
from scripts.prepare_minimind import prepare


SEED = 42
READ_TOOL = {"type": "function", "function": {"name": "read", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}},
    "required": ["path"], "additionalProperties": False,
}}}


def base_rows():
    rng = random.Random(SEED)
    for index in range(64):
        count = 800 if index == 0 else 120 + 17 * (index % 7)
        words = ["".join(rng.choices(string.ascii_lowercase, k=rng.randrange(5, 14))) for _ in range(count)]
        yield {"text": f"Local verification document {index}. Numeric label {2000 + index}. " + " ".join(words)}


def tool_episode(index, reasoning):
    value = str(1000 + index)
    action = {"id": "call-1", "type": "function", "function": {
        "name": "read", "arguments": json.dumps({"path": "report.txt"}),
    }}
    call = {"role": "assistant", "content": "", "tool_calls": json.dumps([action])}
    if reasoning:
        call["reasoning_content"] = "The number must come from the record."
    elif index % 2:
        call["content"] = "I will read the record."
    return [
        {"role": "system", "content": "", "tools": json.dumps([READ_TOOL])},
        {"role": "user", "content": f"Case {index}: return the first line of the report."},
        call,
        {"role": "tool", "name": "read", "tool_call_id": "call-1", "content": json.dumps({
            "ok": True, "result": {"start": 0, "total": 1, "data": [value]},
        })},
        {"role": "assistant", "content": value},
    ]


def sft_rows():
    for index in range(20):
        value = 100 + index
        yield {"conversations": [
            {"role": "user", "content": f"Case {index}: repeat the identifier {value}."},
            {"role": "assistant", "content": str(value)},
        ]}
        yield {"conversations": [
            {"role": "user", "content": f"Case {index}: remember the number {value}."},
            {"role": "assistant", "content": "I will remember it."},
            {"role": "user", "content": f"What number did I ask you to remember in case {index}?"},
            {"role": "assistant", "content": str(value)},
        ]}
        yield {"conversations": [
            {"role": "user", "content": f"Case {index}: add {value} and 2."},
            {"role": "assistant", "reasoning_content": "Add two to the first quantity.", "content": str(value + 2)},
        ]}
        yield {"conversations": tool_episode(index, False)}
        yield {"conversations": tool_episode(index + 20, True)}


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"name": path.name, "size": path.stat().st_size, "sha256": sha256_file(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="New directory for the fixture and converted data")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir()
    raw = work / "fixture"
    raw.mkdir()
    pretrain = raw / "pretrain_t2t_mini.jsonl"
    sft = raw / "sft_t2t_mini.jsonl"
    base_source = write_rows(pretrain, base_rows())
    sft_source = write_rows(sft, sft_rows())
    prepare(pretrain, work / "base", base_source["sha256"], seed=SEED, dev_permyriad=2000)
    subprocess.run([sys.executable, "-m", "scripts.tok_train", "--dataset-path", str(work / "base"),
                    "--vocab-size", "6400", "--max-chars", "1000000", "--output-dir", str(work / "tokenizer")],
                   check=True)
    tokenizer = RustBPETokenizer.from_directory(work / "tokenizer")
    coverage = prepare(sft, work / "sft", sft_source["sha256"], tokenizer=tokenizer,
                       context=768, seed=SEED, dev_permyriad=3000, max_dev_rows=200)
    manifest = dict(data_kind="synthetic", seed=SEED, base_dev_permyriad=2000, sft_dev_permyriad=3000,
                    sft_max_dev_rows=200, sft_context=768, tokenizer_sha256=tokenizer_sha256(tokenizer),
                    sources=[base_source, sft_source], sft_coverage=coverage)
    (work / "fixture-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")


if __name__ == "__main__":
    main()
