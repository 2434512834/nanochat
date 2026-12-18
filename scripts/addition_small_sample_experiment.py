"""Test a two-layer decoder on at most 20 Chinese column-addition examples."""

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import random
import re
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from nanochat.checkpoint_manager import load_model_from_dir
from nanochat.engine import KVCache
from nanochat.tokenizer import RustBPETokenizer
from scripts.addition_depth_experiment import run, write

CONTEXT = 160
BATCH = 8
TAG = "addition20"
SEED = 1729
ANSWER = re.compile(r"答案：([0-9]+)。")
REVERSED_ANSWER = re.compile(r"([0-9]{3})\n")


def format_example(a, b, style="chinese"):
    if style in ("reverse-response", "reverse-all"):
        left, right = str(a), str(b)
        if style == "reverse-all":
            left, right = left[::-1], right[::-1]
        return f"{left} + {right} = ", f"{a + b:03d}"[::-1]
    ones = a % 10 + b % 10
    carry, digit = divmod(ones, 10)
    tens = a // 10 + b // 10 + carry
    tens_expression = f"{a // 10} + {b // 10}" + (f" + {carry}" if carry else "")
    carry_text = f"向十位进{carry}" if carry else "不进位"
    prompt = f"{a} + {b}。\n\n"
    if style == "aligned-chinese":
        prompt = f"个位：{a % 10} + {b % 10}；十位：{a // 10} + {b // 10}。\n\n"
    return (
        prompt,
        f"第一步：个位相加。\n{a % 10} + {b % 10} = {ones}。\n\n"
        f"第二步：拆分。\n{ones} = {carry * 10} + {digit}。\n\n"
        f"第三步：处理个位。\n个位写{digit}，{carry_text}。\n\n"
        + f"第四步：十位相加。\n{tens_expression} = {tens}。\n\n"
        + f"答案：{a + b}。",
    )


def carry_class(a, b):
    return (a % 10 + b % 10 >= 10, a + b >= 100)


def pair_key(a, b):
    return (min(a, b), max(a, b))


def select():
    rng = random.Random(SEED)
    buckets = defaultdict(list)
    for a, b in itertools.combinations_with_replacement(range(10, 100), 2):
        buckets[carry_class(a, b)].append((a, b))
    for bucket in buckets.values():
        rng.shuffle(bucket)
    train = []
    for index in range(5):
        for group in sorted(buckets):
            a, b = buckets[group][index]
            train.append((b, a) if rng.randrange(2) else (a, b))
    val = [pair for group in sorted(buckets) for pair in buckets[group][5:9]]
    return train, val


def publish(root, train, val, style):
    dataset = root / "dataset"
    for name, examples in (("train", train), ("val", val)):
        directory = dataset / name
        directory.mkdir(parents=True)
        turns = [format_example(a, b, style) for a, b in examples]
        pq.write_table(pa.table({"text": ["".join(turn) + "\n" for turn in turns],
                                 "turns": [list(turn) for turn in turns]}), directory / "examples.parquet")
        write(root / f"{name}.json", [dict(a=a, b=b, prompt=q, target=t)
                                      for (a, b), (q, t) in zip(examples, turns)])
    return dataset


def prompt_tokens(tokenizer, prompt, sft):
    if sft:
        return tokenizer.render_for_completion({"messages": [
            {"role": "user", "content": prompt}, {"role": "assistant", "content": ""},
        ]})
    return tokenizer.encode(prompt, prepend=tokenizer.get_bos_token_id())


def packable(tokenizer, pairs, style):
    max_prompt = max_target = 0
    for a, b in pairs:
        prompt, target = format_example(a, b, style)
        base = prompt_tokens(tokenizer, prompt, False)
        if tokenizer.encode(prompt + target, prepend=tokenizer.get_bos_token_id())[:len(base)] != base:
            raise ValueError("BASE input tokenization changes when appending its target")
        max_prompt = max(max_prompt, len(prompt_tokens(tokenizer, prompt, True)))
        max_target = max(max_target, len(tokenizer.encode(target)))
    budget = max_target + 8
    if max_prompt + budget > CONTEXT:
        raise ValueError(f"Context {CONTEXT} is too short for {max_prompt} prompt + {budget} output tokens")
    return budget


@torch.inference_mode()
def evaluate(model, tokenizer, pairs, sft, budget, style):
    grouped = defaultdict(list)
    for a, b in pairs:
        prompt, target = format_example(a, b, style)
        tokens = prompt_tokens(tokenizer, prompt, sft)
        grouped[len(tokens)].append((a, b, target, tokens))
    config = model.config
    device = next(model.parameters()).device
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    has_reasoning = style in ("chinese", "aligned-chinese")
    predictions = []
    for length, group in grouped.items():
        for start in range(0, len(group), 512):
            batch = group[start:start + 512]
            ids = torch.tensor([item[3] for item in batch], device=device)
            cache = KVCache(len(batch), config.n_kv_head, length + budget,
                            config.n_embd // config.n_head, config.n_layer, device, model.compute_dtype)
            output = []
            for _ in range(budget):
                ids = model(ids, kv_cache=cache)[:, -1].argmax(-1, keepdim=True)
                output.append(ids)
            for (a, b, target, _), tokens in zip(batch, torch.cat(output, 1).tolist()):
                if assistant_end in tokens:
                    tokens = tokens[:tokens.index(assistant_end)]
                decoded = tokenizer.decode(tokens)
                if has_reasoning:
                    match = ANSWER.search(decoded)
                    completion = decoded[:match.end()] if match else decoded
                    correct = bool(match and match[1] == str(a + b))
                else:
                    match = (re.fullmatch(r"[0-9]{3}", decoded) if sft
                             else REVERSED_ANSWER.match(decoded))
                    completion = decoded[:3] if match else decoded
                    correct = bool(match and completion == target)
                row = dict(a=a, b=b, expected=a + b, generated=completion, correct=correct)
                if has_reasoning:
                    row["reasoning_correct"] = correct and completion == target
                predictions.append(row)
    classes = defaultdict(Counter)
    for row in predictions:
        key = str(carry_class(row["a"], row["b"]))
        classes[key].update(total=1, correct=int(row["correct"]))
        if has_reasoning:
            classes[key].update(reasoning_correct=int(row["reasoning_correct"]))
    summary = dict(total=len(predictions), correct=sum(x["correct"] for x in predictions), by_carry=classes)
    if has_reasoning:
        summary["reasoning_correct"] = sum(x["reasoning_correct"] for x in predictions)
    return summary, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--counts", nargs="+", type=int, default=[20])
    parser.add_argument("--base-steps", type=int, default=1000)
    parser.add_argument("--sft-steps", type=int, default=500)
    parser.add_argument("--format", choices=("chinese", "reverse-response", "reverse-all", "aligned-chinese"),
                        default="chinese")
    parser.add_argument("--tokenizer", type=Path, help="Reuse a trained tokenizer directory")
    args = parser.parse_args()
    if any(not 1 <= count <= 20 for count in args.counts):
        parser.error("each training set must contain 1–20 examples")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    pool, val = select()
    universe = list(itertools.product(range(10, 100), repeat=2))
    device = torch.device("cuda")
    report = dict(seed=SEED, depth=2, hidden_size=24, context=CONTEXT, batch=BATCH,
                  base_steps=args.base_steps, sft_steps=args.sft_steps, format=args.format, runs={})
    common = ("--device-type", "cuda", "--compute-dtype", "float32", "--attention-backend", "sdpa",
              "--model-tag", TAG, "--device-batch-size", BATCH, "--total-batch-size", CONTEXT * BATCH,
              "--max-seq-len", CONTEXT, "--eval-tokens", CONTEXT * BATCH)
    for count in args.counts:
        arm = root / f"n{count}"
        arm.mkdir()
        train = pool[:count]
        dataset = publish(arm, train, val, args.format)
        if args.tokenizer:
            shutil.copytree(args.tokenizer, arm / "tokenizer")
        else:
            run(arm, "scripts.tok_train", "--dataset-path", dataset, "--vocab-size", 768,
                "--max-chars", 100000, "--seed", SEED)
        tokenizer = RustBPETokenizer.from_directory(arm / "tokenizer")
        budget = packable(tokenizer, universe, args.format)
        train_groups = {pair_key(*pair) for pair in train}
        val_groups = {pair_key(*pair) for pair in val}
        test = [pair for pair in universe if pair_key(*pair) not in train_groups | val_groups]
        scores = dict(train_count=count, validation_count=len(val), heldout_ordered_count=len(test),
                      generation_budget=budget, tokenizer_size=tokenizer.get_vocab_size())
        report["runs"][str(count)] = scores
        for stage, family, steps, module, flags in (
            ("base", "base_checkpoints", args.base_steps, "scripts.base_train",
             ("--dataset-path", dataset, "--depth", 2, "--aspect-ratio", 12, "--head-dim", 12,
              "--attention", "mha", "--ffn-hidden-dim", 96, "--ffn-align", 8, "--window-pattern", "L",
              "--model-seed", SEED, "--data-shuffle-seed", SEED, "--warmup-steps", 2,
              "--independent-documents", "--reset-document-positions", "--packing-buffer-size", 16,
              "--core-metric-every=-1", "--sample-every=-1", "--eval-final-only")),
            ("sft", "chatsft_checkpoints", args.sft_steps, "scripts.chat_sft",
             ("--sft-dataset-path", dataset, "--model-step", args.base_steps, "--sft-shuffle-seed", SEED,
              "--sft-packing-policy", "epoch_first", "--isolate-conversations", 1,
              "--reset-conversation-positions", 1, "--load-optimizer", 0,
              "--eval-every=-1", "--chatcore-every=-1")),
        ):
            run(arm, module, *common, "--num-iterations", steps, *flags)
            model, snapshot, metadata = load_model_from_dir(arm / family, device, "eval",
                                                             model_tag=TAG, step=steps, attention_backend="sdpa")
            scores[stage] = {"checkpoint_id": metadata["checkpoint_id"]}
            for split, pairs in (("train", train), ("validation", val), ("test", test)):
                summary, predictions = evaluate(model, snapshot, pairs, stage == "sft", budget, args.format)
                scores[stage][split] = summary
                write(arm / f"{stage}-{split}-predictions.json", predictions)
                print(f"N={count} {stage} {split}: {summary['correct']}/{summary['total']}, "
                      f"full reasoning={summary.get('reasoning_correct', 'n/a')}", flush=True)
            write(root / "report.json", report)
            del model


if __name__ == "__main__":
    main()
