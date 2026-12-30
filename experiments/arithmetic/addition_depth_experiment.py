"""Compare nanochat decoders on disjoint decimal addition problems.

Run from the repository root with the GPU environment's Python interpreter.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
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
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
from experiments.arithmetic.common.dataset import attempt_events
from experiments.arithmetic.common.model import require_device

CONTEXT = 64
SEED = 1729
TAG = "addition"
REASONING_CONTEXT = 192
REASONING_PROMPT = "Add right to left with carry, then give the answer after #: "



def examples(seed=SEED, cap=None):
    rng = random.Random(seed)
    splits = {name: [] for name in ("train", "val", "test")}
    for digits in range(1, 10):
        if digits == 1:
            pairs = [(a, b) for a in range(10) for b in range(a, 10)]
            rng.shuffle(pairs)
            counts = (35, 5, 15)
        else:
            counts = (3500 if digits == 2 else 8192, 128, 256)
            if cap is not None:
                counts = tuple(min(count, cap) for count in counts)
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
        for name, count in zip(splits, counts, strict=True):
            for a, b in pairs[start:start + count]:
                if rng.randrange(2):
                    a, b = b, a
                if cap is None or digits > 1 or len(splits[name]) < cap:
                    splits[name].append((digits, a, b, str(a + b)))
            start += count
    return splits


def extrapolation(seed, per_length):
    rng = random.Random(seed)
    rows = []
    for digits in (10, 12, 16):
        selected = set()
        while len(selected) < per_length:
            a, b = sorted(rng.randrange(10 ** (digits - 1), 10**digits) for _ in range(2))
            if (a, b) not in selected:
                selected.add((a, b))
                rows.append((digits, a, b, str(a + b)))
    return rows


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
        if name not in ("train", "val"):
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
    command = [sys.executable, "-m", module, *map(str, args)]
    env = os.environ.copy()
    env.update(NANOCHAT_BASE_DIR=str(root), NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1",
               WANDB_MODE="disabled", PYTHONUNBUFFERED="1", TORCH_COMPILE_DISABLE="1", NANOCHAT_MEASURE_CUDA="1")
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
    for index, (digits, a, b, _) in enumerate(rows):
        prompt = question(a, b, reasoning)
        if sft:
            encoded = tokenizer.render_for_completion({"messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": ""},
            ]})
        else:
            encoded = tokenizer.encode(prompt, prepend=bos)
        budget = 10 * digits + 32 if reasoning else digits + 2
        groups[len(encoded), budget].append((index, encoded))
    predictions = [None] * len(rows)
    for (length, nominal_budget), group in groups.items():
        for start in range(0, len(group), 128):
            batch = group[start:start + 128]
            ids = torch.tensor([encoded for _, encoded in batch], device=device)
            config = model.config
            budget = min(nominal_budget, config.sequence_len - length)
            capacity = ids.size(1) + budget
            if budget <= 0:
                for index, _ in batch:
                    digits, a, b, expected = rows[index]
                    predictions[index] = dict(digits=digits, a=a, b=b, expected=expected, generated="",
                                              terminated=False, correct=False, trace_correct=False,
                                              answer_correct=False, strict_exact=False, context_limited=True)
                continue
            cache = KVCache(len(batch), config.n_kv_head, capacity,
                            config.n_embd // config.n_head, config.n_layer, device, model.compute_dtype)
            generated = []
            finished = torch.zeros(len(batch), device=device, dtype=torch.bool)
            for step in range(budget):
                ids = model(ids, kv_cache=cache)[:, -1].argmax(dim=-1, keepdim=True)
                ids.masked_fill_(finished[:, None], terminal)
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
                           terminated=end < len(tail), answer_correct=answer == expected,
                           correct=end < len(tail) and answer == expected, context_limited=budget < nominal_budget,
                           generated_ids=tail[:end + int(end < len(tail))])
                if reasoning:
                    expected_trace = column_trace(a, b)
                    row.update(expected_trace=expected_trace,
                               trace_correct=bool(separator and trace == expected_trace))
                row["strict_exact"] = row["correct"] and (row["trace_correct"] if reasoning else True)
                predictions[index] = row
    counts = Counter(row["digits"] for row in predictions)
    correct = Counter(row["digits"] for row in predictions if row["correct"])
    summary = {str(d): {"correct": correct[d], "total": count, "accuracy": correct[d] / count}
               for d, count in sorted(counts.items())}
    total = sum(correct.values())
    result = dict(correct=total, total=len(rows), accuracy=total / len(rows), micro_accuracy=total / len(rows),
                  macro_accuracy=sum(row["accuracy"] for row in summary.values()) / len(summary),
                  answer_accuracy=sum(row["answer_correct"] for row in predictions) / len(rows),
                  strict_exact_match=sum(row.get("strict_exact", False) for row in predictions) / len(rows),
                  termination_rate=sum(row["terminated"] for row in predictions) / len(rows),
                  context_limited=sum(row["context_limited"] for row in predictions), by_digits=summary)
    if reasoning:
        for digit, stats in summary.items():
            selected = [row for row in predictions if str(row["digits"]) == digit]
            stats["trace_correct"] = sum(row["trace_correct"] for row in selected)
            stats["complete_correct"] = sum(row["trace_correct"] and row["correct"] for row in selected)
        result["trace_correct"] = sum(stats["trace_correct"] for stats in summary.values())
        result["complete_correct"] = sum(stats["complete_correct"] for stats in summary.values())
    return result, predictions


def architecture(depth, width, context, vocabulary):
    with torch.device("meta"):
        model = GPT(GPTConfig(sequence_len=context, vocab_size=vocabulary, n_layer=depth, n_embd=width,
                    n_head=2, n_kv_head=2, ffn_hidden_dim=4 * width, ffn_activation="relu2",
                    window_pattern="L", embedding_precision="C"))
    return sum(parameter.numel() for parameter in model.parameters()), model.estimate_flops()


def configurations(depths, width, context, vocabulary, controls, base_steps, sft_steps):
    anchor_parameters, anchor_flops = architecture(depths[0], width, context, vocabulary)
    arms = []
    for control in controls:
        for depth in depths:
            if control == "equal-parameters":
                stride = math.lcm(depth, 4)
                candidates = range(max(stride, math.ceil(24 / stride) * stride), max(2 * width, stride) + 1, stride)
                hidden = min(candidates, key=lambda w: abs(architecture(depth, w, context, vocabulary)[0] - anchor_parameters))
            else:
                if width % depth:
                    raise ValueError(f"Fixed width {width} is not divisible by depth {depth}")
                hidden = width
            parameters, flops = architecture(depth, hidden, context, vocabulary)
            ratio = anchor_flops / flops if control == "equal-flops" else 1
            arms.append({"control": control, "depth": depth, "hidden_size": hidden, "ffn_size": 4 * hidden,
                         "attention_heads": 2, "planned_parameters": parameters, "estimated_flops_per_token": flops,
                         "base_steps": max(1, round(base_steps * ratio)), "sft_steps": max(1, round(sft_steps * ratio))})
    return arms


def training_summary(path, metadata, device, seconds, flops):
    events = attempt_events(path, metadata)
    updates = [row for row in events if row["event"] == "update"]
    if not updates or events[-1]["event"] != "finished":
        raise ValueError(f"Missing a completed training attempt for {path}")
    tokens = sum(row["nominal_tokens"] for row in updates)
    return {"checkpoint_id": metadata["checkpoint_id"], "updates": len(updates), "training_tokens": tokens,
            "supervised_tokens": sum(row["valid_targets"] for row in updates),
            "estimated_training_flops": tokens * flops, "training_wall_seconds": seconds,
            "gpu_update_seconds": sum(row["cuda_ms"] for row in updates) / 1000
                if all("cuda_ms" in row for row in updates) else None,
            "gpu_update_wall_seconds": sum(row["step_seconds"] for row in updates) if device.type == "cuda" else None,
            "gpu_peak_allocated_bytes": events[-1].get("peak_memory_bytes"),
            "completed_example_exposures": updates[-1].get("committed_examples") if updates else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-steps", type=int, default=3500)
    parser.add_argument("--sft-steps", type=int, default=1000)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--reasoning", action="store_true", help="Train BASE and SFT with a column trace before the answer")
    parser.add_argument("--depth", type=int, action="append",
                        help="Decoder depth to train. Repeat to select multiple depths.")
    parser.add_argument("--hidden-size", type=int, default=24)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--control", choices=("fixed-width", "equal-parameters", "equal-flops"), action="append")
    parser.add_argument("--cap-per-length", type=int, help="Bound each IID split per operand length for a smoke run")
    parser.add_argument("--ood-per-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    context = REASONING_CONTEXT if args.reasoning else CONTEXT
    if args.batch is None:
        args.batch = 11 if args.reasoning else 32
    if min(args.base_steps, args.sft_steps, args.batch, args.ood_per_length) < 1 or (
            args.cap_per_length is not None and args.cap_per_length < 1):
        parser.error("steps and batch must be positive")
    if args.hidden_size < 24 or args.hidden_size % 4:
        parser.error("hidden size must be at least 24 and a multiple of four for two rotary heads")
    depths = list(dict.fromkeys(args.depth or (1, 2)))
    if any(depth < 1 for depth in depths):
        parser.error("Each decoder depth must be positive")
    controls = list(dict.fromkeys(args.control or ("fixed-width",)))
    device = require_device(args.device)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    splits = examples(args.seed, args.cap_per_length)
    splits["ood_length"] = extrapolation(args.seed + 1, args.ood_per_length)
    dataset = publish(root, splits, args.reasoning)
    run(root, "scripts.tok_train", "--dataset-path", dataset, "--vocab-size", 320,
        "--max-chars", 2000000, "--seed", args.seed, "--mode=character")
    tokenizer = RustBPETokenizer.from_directory(root / "tokenizer")
    if any(len(tokenizer.encode(char)) != 1 for char in "0123456789"):
        raise ValueError("Each digit must encode to one token")
    plan = configurations(depths, args.hidden_size, context, tokenizer.get_vocab_size(), controls,
                          args.base_steps, args.sft_steps)
    report = dict(schema_version=1, run_id=root.name, seed=args.seed, reference_width=args.hidden_size,
                  flops_estimator=LEGACY_FLOPS_ESTIMATE, train_max_operand_digits=9, ood_operand_digits=[10, 12, 16],
                  dtype="float32", attention_backend="sdpa", device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  torch=torch.__version__, batch=args.batch, context=context, reasoning=args.reasoning,
                  tokenizer_size=tokenizer.get_vocab_size(), tokenizer_sha256=tokenizer_sha256(tokenizer),
                  base_steps=args.base_steps, sft_steps=args.sft_steps,
                  split_sha256={name: hashlib.sha256((root / f"{name}.jsonl").read_bytes()).hexdigest() for name in splits},
                  plan=plan,
                  data_counts={key: len(rows) for key, rows in splits.items()}, models={})
    write(root / "report.json", report)
    tokens = args.batch * context
    common = ("--device-type", args.device, "--compute-dtype", "float32", "--attention-backend", "sdpa",
              "--execution-mode=eager",
              "--model-tag", TAG, "--device-batch-size", args.batch, "--total-batch-size", tokens,
              "--max-seq-len", context, "--eval-tokens", 4 * tokens)
    for design in plan:
        depth, hidden, ffn_size = design["depth"], design["hidden_size"], design["ffn_size"]
        label = f"{design['control']}-d{depth}"
        arm_path = root / label
        arm_path.mkdir()
        (arm_path / "tokenizer").symlink_to(root / "tokenizer", target_is_directory=True)
        arm = dict(design)
        report["models"][label] = arm
        for stage, family, steps, module, options in (
            ("base", "base_checkpoints", design["base_steps"], "scripts.base_train",
             ("--dataset-path", dataset, "--depth", depth, "--aspect-ratio", hidden // depth,
              "--head-dim", hidden // 2, "--attention", "mha", "--ffn-activation", "relu2", "--embedding-precision=C",
              "--ffn-hidden-dim", ffn_size, "--ffn-align", 8, "--window-pattern", "L",
              "--model-seed", args.seed, "--data-shuffle-seed", args.seed, "--warmup-steps", 2,
              "--core-metric-every=-1", "--sample-every=-1", "--eval-final-only",
              "--save-every", 500)),
            ("sft", "chatsft_checkpoints", design["sft_steps"], "scripts.chat_sft",
             ("--sft-dataset-path", dataset, "--model-step", design["base_steps"],
              "--sft-shuffle-seed", args.seed, "--sft-packing-policy", "epoch_first",
              "--load-optimizer", 0, "--eval-every=-1", "--chatcore-every=-1",
              "--min-val-examples", len(splits["val"]), "--min-val-targets", len(splits["val"]),
              "--min-val-task-examples", 1, "--eval-tokens", context * max(args.batch, len(splits["val"])),
              "--save-every", 250)),
        ):
            started = time.monotonic()
            run(arm_path, module, *common, "--num-iterations", steps, *options)
            elapsed = time.monotonic() - started
            model, snapshot, metadata = load_model_from_dir(
                arm_path / family, device, "eval", model_tag=TAG, step=steps, attention_backend="sdpa")
            config = model.config
            if (config.n_embd, config.n_layer, config.n_head, config.ffn_hidden_dim) != (hidden, depth, 2, ffn_size):
                raise ValueError("Checkpoint architecture differs from the requested architecture")
            if tokenizer_sha256(snapshot) != report["tokenizer_sha256"]:
                raise ValueError("Checkpoint tokenizer differs from the frozen experiment tokenizer")
            arm["parameters"] = sum(p.numel() for p in model.parameters())
            if arm["parameters"] != design["planned_parameters"]:
                raise ValueError("Checkpoint parameter count differs from the design")
            arm[stage] = training_summary(arm_path / family / TAG, metadata, device, elapsed, model.estimate_flops())
            for split in ("val", "test", "ood_length"):
                summary, predictions = evaluate(model, splits[split], snapshot, stage == "sft", args.reasoning)
                arm[stage][split] = summary
                if split in ("test", "ood_length"):
                    write(arm_path / f"{stage}-{split}-predictions.json", predictions)
                if split == "test":
                    print(f"depth={depth} stage={stage} test={summary['correct']}/{summary['total']}", flush=True)
            write(root / "report.json", report)
            del model


if __name__ == "__main__":
    main()
