"""Compare nanochat decoders on disjoint decimal addition problems.

Run from the repository root with the GPU environment's Python interpreter.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from nanochat.checkpoint_manager import load_model_from_dir
from nanochat.engine import KVCache
from nanochat.tokenizer import RustBPETokenizer

CONTEXT = 64
SEED = 1729
TAG = "addition"
REASONING_CONTEXT = 192
REASONING_PROMPT = "Add right to left with carry, then give the answer after #: "



def examples():
    rng = random.Random(SEED)
    splits = {name: [] for name in ("train", "val", "test")}
    for digits in range(1, 10):
        if digits == 1:
            pairs = [(a, b) for a in range(10) for b in range(a, 10)]
            rng.shuffle(pairs)
            counts = (35, 5, 15)
        else:
            counts = (3500 if digits == 2 else 8192, 128, 256)
            high = 10 ** digits
            low = high // 10
            pairs = []
            seen = set()
            while len(pairs) < sum(counts):
                a = rng.randrange(low, high)
                shorter = rng.choice((digits, digits, digits, rng.randint(1, digits)))
                b = rng.randrange(0 if shorter == 1 else 10 ** (shorter - 1), 10 ** shorter)
                key = tuple(sorted((a, b)))
                if key not in seen:
                    seen.add(key)
                    pairs.append(key)
            rng.shuffle(pairs)
        start = 0
        for name, count in zip(splits, counts):
            for a, b in pairs[start:start + count]:
                if rng.randrange(2):
                    a, b = b, a
                splits[name].append((digits, a, b, str(a + b)))
            start += count
    return splits


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def question(a, b, reasoning):
    return (REASONING_PROMPT if reasoning else "") + f"{a}+{b}="


def column_trace(a, b):
    columns, carry = [], 0
    for _ in range(len(str(max(a, b)))):
        total = a % 10 + b % 10 + carry
        columns.append(f"{a % 10}+{b % 10}+{carry}={total}")
        carry = total // 10
        a, b = a // 10, b // 10
    return ";".join(columns)


def publish(root, splits, reasoning):
    dataset = root / "dataset"
    for name, rows in splits.items():
        with (root / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for digits, a, b, answer in rows:
                stream.write(json.dumps(dict(digits=digits, a=a, b=b, answer=answer)) + "\n")
        if name == "test":
            continue
        directory = dataset / name
        directory.mkdir(parents=True)
        turns = [[question(a, b, reasoning),
                  f"{column_trace(a, b)}#{answer}" if reasoning else answer]
                 for _, a, b, answer in rows]
        table = pa.table({"text": ["".join(turn) + "\n" for turn in turns], "turns": turns})
        pq.write_table(table, directory / "addition.parquet", row_group_size=256)
    return dataset


def run(root, module, *args):
    # The CUDA environment can run these models eagerly on the RTX 2080 Ti.
    launch = (
        "import functools, runpy, sys, torch; "
        "torch.compile = functools.partial(torch.compile, backend='eager', disable=True); "
        "module = sys.argv.pop(1); runpy.run_module(module, run_name='__main__', alter_sys=True)"
    )
    command = [sys.executable, "-c", launch, module, *map(str, args)]
    env = os.environ.copy()
    env.update(NANOCHAT_BASE_DIR=str(root), NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1",
               WANDB_MODE="disabled", PYTHONUNBUFFERED="1", TORCH_COMPILE_DISABLE="1")
    log = root / f"{module.removeprefix('scripts.')}.log"
    print(f"{module} -> {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        print(json.dumps(command), file=stream, flush=True)
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


@torch.inference_mode()
def evaluate(model, rows, tokenizer, sft, reasoning):
    device = next(model.parameters()).device
    bos = tokenizer.get_bos_token_id()
    terminal = tokenizer.encode_special("<|assistant_end|>") if sft else tokenizer.encode("\n")[0]
    groups = defaultdict(list)
    for index, (_, a, b, _) in enumerate(rows):
        prompt = question(a, b, reasoning)
        if sft:
            encoded = tokenizer.render_for_completion({"messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": ""},
            ]})
        else:
            encoded = tokenizer.encode(prompt, prepend=bos)
        groups[len(encoded)].append((index, encoded))
    predictions = [None] * len(rows)
    for group in groups.values():
        for start in range(0, len(group), 128):
            batch = group[start:start + 128]
            ids = torch.tensor([encoded for _, encoded in batch], device=device)
            config = model.config
            budget = 128 if reasoning else 11
            capacity = ids.size(1) + budget
            if capacity > config.sequence_len:
                raise ValueError("Evaluation prompt and generation exceed model context")
            cache = KVCache(len(batch), config.n_kv_head, capacity,
                            config.n_embd // config.n_head, config.n_layer, device, model.compute_dtype)
            generated = []
            finished = torch.zeros(len(batch), device=device, dtype=torch.bool)
            for step in range(budget):
                ids = model(ids, kv_cache=cache)[:, -1].argmax(dim=-1, keepdim=True)
                generated.append(ids)
                finished |= ids[:, 0] == terminal
                if (step + 1) % 8 == 0 and finished.all().item():
                    break
            for (index, _), tail in zip(batch, torch.cat(generated, dim=1).tolist()):
                digits, a, b, expected = rows[index]
                end = tail.index(terminal) if terminal in tail else len(tail)
                completion = tokenizer.decode(tail[:end])
                trace, separator, answer = completion.partition("#") if reasoning else ("", "", completion)
                row = dict(digits=digits, a=a, b=b, expected=expected, generated=completion,
                           terminated=end < len(tail), correct=end < len(tail) and answer == expected)
                if reasoning:
                    expected_trace = column_trace(a, b)
                    row.update(expected_trace=expected_trace,
                               trace_correct=bool(separator and trace == expected_trace))
                predictions[index] = row
    counts = Counter(row["digits"] for row in predictions)
    correct = Counter(row["digits"] for row in predictions if row["correct"])
    summary = {str(d): {"correct": correct[d], "total": count, "accuracy": correct[d] / count}
               for d, count in sorted(counts.items())}
    total = sum(correct.values())
    result = dict(correct=total, total=len(rows), accuracy=total / len(rows),
                  macro_accuracy=sum(row["accuracy"] for row in summary.values()) / len(summary),
                  by_digits=summary)
    if reasoning:
        for digit, stats in summary.items():
            selected = [row for row in predictions if str(row["digits"]) == digit]
            stats["trace_correct"] = sum(row["trace_correct"] for row in selected)
            stats["complete_correct"] = sum(row["trace_correct"] and row["correct"] for row in selected)
        result["trace_correct"] = sum(stats["trace_correct"] for stats in summary.values())
        result["complete_correct"] = sum(stats["complete_correct"] for stats in summary.values())
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-steps", type=int, default=3500)
    parser.add_argument("--sft-steps", type=int, default=1000)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--reasoning", action="store_true", help="Train BASE and SFT with a column trace before the answer")
    parser.add_argument("--depth", type=int, action="append",
                        help="Decoder depth to train. Repeat to select multiple depths.")
    parser.add_argument("--hidden-size", type=int, default=24)
    args = parser.parse_args()
    context = REASONING_CONTEXT if args.reasoning else CONTEXT
    if args.batch is None:
        args.batch = 11 if args.reasoning else 32
    if min(args.base_steps, args.sft_steps, args.batch) < 1:
        parser.error("steps and batch must be positive")
    if args.hidden_size < 24 or args.hidden_size % 4:
        parser.error("hidden size must be at least 24 and a multiple of four for two rotary heads")
    depths = list(dict.fromkeys(args.depth or (1, 2)))
    if any(depth < 1 or args.hidden_size % depth for depth in depths):
        parser.error("each decoder depth must be a positive divisor of the hidden size")
    ffn_size = 4 * args.hidden_size
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    splits = examples()
    dataset = publish(root, splits, args.reasoning)
    run(root, "scripts.tok_train", "--dataset-path", dataset, "--vocab-size", 320,
        "--max-chars", 2000000, "--seed", SEED)
    tokenizer = RustBPETokenizer.from_directory(root / "tokenizer")
    if any(len(tokenizer.encode(char)) != 1 for char in "0123456789"):
        raise ValueError("Each digit must encode to one token")
    report = dict(seed=SEED, hidden_size=args.hidden_size, attention_heads=2, ffn_size=ffn_size,
                  dtype="float32", attention_backend="sdpa", gpu=torch.cuda.get_device_name(device),
                  torch=torch.__version__, batch=args.batch, context=context, reasoning=args.reasoning,
                  tokenizer_size=tokenizer.get_vocab_size(),
                  base_steps=args.base_steps, sft_steps=args.sft_steps,
                  test_sha256=hashlib.sha256((root / "test.jsonl").read_bytes()).hexdigest(),
                  data_counts={key: len(rows) for key, rows in splits.items()}, models={})
    write(root / "report.json", report)
    tokens = args.batch * context
    common = ("--device-type", "cuda", "--compute-dtype", "float32", "--attention-backend", "sdpa",
              "--model-tag", TAG, "--device-batch-size", args.batch, "--total-batch-size", tokens,
              "--max-seq-len", context, "--eval-tokens", 4 * tokens)
    for depth in depths:
        arm_path = root / f"d{depth}"
        arm_path.mkdir()
        (arm_path / "tokenizer").symlink_to(root / "tokenizer", target_is_directory=True)
        arm = {}
        report["models"][str(depth)] = arm
        for stage, family, steps, module, options in (
            ("base", "base_checkpoints", args.base_steps, "scripts.base_train",
             ("--dataset-path", dataset, "--depth", depth, "--aspect-ratio", args.hidden_size // depth,
              "--head-dim", args.hidden_size // 2, "--attention", "mha", "--ffn-activation", "relu2",
              "--ffn-hidden-dim", ffn_size, "--ffn-align", 8, "--window-pattern", "L",
              "--model-seed", SEED, "--data-shuffle-seed", SEED, "--warmup-steps", 2,
              "--independent-documents", "--reset-document-positions",
              "--core-metric-every=-1", "--sample-every=-1", "--eval-final-only",
              "--save-every", 500)),
            ("sft", "chatsft_checkpoints", args.sft_steps, "scripts.chat_sft",
             ("--sft-dataset-path", dataset, "--model-step", args.base_steps,
              "--sft-shuffle-seed", SEED, "--sft-packing-policy", "epoch_first",
              "--isolate-conversations", 1, "--reset-conversation-positions", 1,
              "--load-optimizer", 0, "--eval-every=-1", "--chatcore-every=-1",
              "--save-every", 250)),
        ):
            started = time.monotonic()
            run(arm_path, module, *common, "--num-iterations", steps, *options)
            model, snapshot, metadata = load_model_from_dir(
                arm_path / family, device, "eval", model_tag=TAG, step=steps, attention_backend="sdpa")
            config = model.config
            if (config.n_embd, config.n_layer) != (args.hidden_size, depth):
                raise ValueError("Checkpoint architecture differs from the requested architecture")
            arm["parameters"] = sum(p.numel() for p in model.parameters())
            arm[stage] = {"checkpoint_id": metadata["checkpoint_id"],
                          "training_seconds": time.monotonic() - started}
            for split in ("val", "test"):
                summary, predictions = evaluate(model, splits[split], snapshot, stage == "sft", args.reasoning)
                arm[stage][split] = summary
                if split == "test":
                    write(arm_path / f"{stage}-predictions.json", predictions)
                    print(f"depth={depth} stage={stage} test={summary['correct']}/{summary['total']}", flush=True)
            write(root / "report.json", report)
            del model


if __name__ == "__main__":
    main()
