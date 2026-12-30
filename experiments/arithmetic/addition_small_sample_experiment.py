"""Test a two-layer decoder on at most 20 Chinese column-addition examples."""

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
from pathlib import Path
import random
import re
import shutil
import sqlite3
import time

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from nanochat.checkpoint_manager import load_model_from_dir
from nanochat.engine import KVCache
from nanochat.exposure_audit import rank_database_path
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
from experiments.arithmetic.addition_depth_experiment import run, training_summary, write
from experiments.arithmetic.common.model import require_device

CONTEXT = 160
BATCH = 8
TAG = "addition20"
SEED = 1729
BASE_END = "|"
ANSWER = re.compile(r"答案：([0-9]+)。")
REVERSED_ANSWER = re.compile(r"([0-9]{3})(?![0-9])")
CHINESE_FORMAT = re.compile(
    r"第一步：个位相加。\n[0-9]+ \+ [0-9]+ = [0-9]+。\n\n"
    r"第二步：拆分。\n[0-9]+ = [0-9]+ \+ [0-9]+。\n\n"
    r"第三步：处理个位。\n个位写[0-9]+，(?:向十位进[0-9]+|不进位)。\n\n"
    r"第四步：十位相加。\n[0-9]+ \+ [0-9]+(?: \+ [0-9]+)? = [0-9]+。\n\n"
    r"答案：[0-9]+。"
)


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


def select(seed=SEED, test_per_class=None):
    rng = random.Random(seed)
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
    calibration = [pair for group in sorted(buckets) for pair in buckets[group][9:11]]
    holdout = [pair for group in sorted(buckets) for pair in buckets[group][11:][:test_per_class]]
    test = sorted(holdout + [(b, a) for a, b in holdout if a != b])
    seen = set()
    for split in (train, val, calibration, test):
        keys = {pair_key(*pair) for pair in split}
        if seen & keys:
            raise ValueError("Small-sample conditions share unordered pairs across splits")
        seen.update(keys)
    return train, val, calibration, test


def publish(root, train, val, style):
    dataset = root / "dataset"
    for name, examples in (("train", train), ("val", val)):
        directory = dataset / name
        directory.mkdir(parents=True)
        turns = [format_example(a, b, style) for a, b in examples]
        pq.write_table(pa.table({"text": ["".join(turn) + "\n" + BASE_END for turn in turns],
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
    stop = tokenizer.encode(BASE_END)
    if len(stop) != 1:
        raise ValueError("The BASE completion delimiter must be a single token")
    for a, b in pairs:
        prompt, target = format_example(a, b, style)
        base = prompt_tokens(tokenizer, prompt, False)
        document = tokenizer.encode(prompt + target + "\n" + BASE_END, prepend=tokenizer.get_bos_token_id())
        if document[:len(base)] != base:
            raise ValueError("BASE input tokenization changes when appending its target")
        if document[-1:] != stop:
            raise ValueError("The BASE completion delimiter merges with preceding text")
        max_prompt = max(max_prompt, len(prompt_tokens(tokenizer, prompt, True)))
        max_target = max(max_target, len(tokenizer.encode(target + "\n")))
    budget = max_target + 8
    if max_prompt + budget > CONTEXT:
        raise ValueError(f"Context {CONTEXT} is too short for {max_prompt} prompt + {budget} output tokens")
    return budget


def score_prediction(a, b, completion, ended, *, sft, style):
    _, target = format_example(a, b, style)
    text = completion if sft else completion.removesuffix("\n")
    has_reasoning = style in ("chinese", "aligned-chinese")
    if has_reasoning:
        expected_trace = target.split("答案：")[0]
        answer = ANSWER.search(text)
        trace = text[:answer.start()] if answer else text
        result = {"answer_correct": bool(answer and answer[1] == str(a + b)),
                  "reasoning_correct": trace == expected_trace,
                  "format_correct": bool(CHINESE_FORMAT.fullmatch(text))}
    else:
        answer = REVERSED_ANSWER.match(text)
        result = {"answer_correct": bool(answer and answer[1] == target),
                  "format_correct": bool(REVERSED_ANSWER.fullmatch(text))}
    expected = target if sft else target + "\n"
    result["format_correct"] &= sft or completion.endswith("\n")
    return dict(a=a, b=b, expected=a + b, generated=completion, eos=ended,
                exact=ended and completion == expected, **result)


@torch.inference_mode()
def evaluate(model, tokenizer, pairs, sft, budget, style):
    grouped = defaultdict(list)
    for a, b in pairs:
        prompt, _ = format_example(a, b, style)
        tokens = prompt_tokens(tokenizer, prompt, sft)
        grouped[len(tokens)].append((a, b, tokens))
    config = model.config
    device = next(model.parameters()).device
    stop = tokenizer.encode_special("<|assistant_end|>") if sft else tokenizer.encode(BASE_END)[0]
    predictions = []
    for length, group in grouped.items():
        for start in range(0, len(group), 512):
            batch = group[start:start + 512]
            ids = torch.tensor([tokens for _, _, tokens in batch], device=device)
            cache = KVCache(len(batch), config.n_kv_head, length + budget,
                            config.n_embd // config.n_head, config.n_layer, device, model.compute_dtype)
            output = []
            finished = torch.zeros(len(batch), dtype=torch.bool, device=device)
            for _ in range(budget):
                ids = model(ids, kv_cache=cache)[:, -1].argmax(-1, keepdim=True)
                ids.masked_fill_(finished[:, None], stop)
                output.append(ids)
                finished |= ids.squeeze(-1).eq(stop)
                if finished.all().item():
                    break
            for (a, b, _), tokens in zip(batch, torch.cat(output, 1).tolist(), strict=True):
                ended = stop in tokens
                end = tokens.index(stop) if ended else len(tokens)
                row = score_prediction(a, b, tokenizer.decode(tokens[:end]), ended, sft=sft, style=style)
                row["token_ids"] = tokens[:end + int(ended)]
                predictions.append(row)
    carry, categories, overall = defaultdict(Counter), defaultdict(Counter), Counter()
    metrics = ("answer_correct", "reasoning_correct", "format_correct", "eos", "exact")
    for row in predictions:
        a, b = row["a"], row["b"]
        category = "doubles" if a == b else ("same_tens" if a // 10 == b // 10 else "different_tens")
        counts = {key: int(row[key]) for key in metrics if key in row}
        for counter in (overall, carry[str(carry_class(a, b))], categories[category]):
            counter.update(total=1, **counts)
    def rates(counts):
        total = counts["total"]
        return dict(counts, answer_accuracy=counts["answer_correct"] / total,
                    trace_accuracy=counts["reasoning_correct"] / total if "reasoning_correct" in counts else None,
                    strict_exact_match=counts["exact"] / total, format_accuracy=counts["format_correct"] / total,
                    termination_rate=counts["eos"] / total)

    summary = dict(rates(overall), by_carry={key: rates(group) for key, group in carry.items()},
                   by_two_digit_category={key: rates(group) for key, group in categories.items()},
                   stop_token="assistant_end" if sft else "base_record_delimiter")
    return summary, predictions


def measured_exposure(arm, stage, metadata):
    if stage == "base":
        path = rank_database_path(arm / "exposure", 0)
        with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as database:
            committed, unique = database.execute(
                "SELECT COUNT(*), COUNT(DISTINCT sample_id) FROM exposures"
            ).fetchone()
    else:
        counts = metadata["sft_resume"]["rank_states"][0]["committed_counts"]
        committed, unique = sum(counts.values()), sum(count > 0 for count in counts.values())
    return {"example_exposures": committed, "unique_examples_exposed": unique,
            "repeat_exposures": committed - unique}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 2, 5, 10, 20])
    parser.add_argument("--base-steps", type=int, default=1000)
    parser.add_argument("--sft-steps", type=int, default=500)
    parser.add_argument("--format", choices=("chinese", "reverse-response", "reverse-all", "aligned-chinese"),
                        default="chinese")
    parser.add_argument("--tokenizer", type=Path, help="Reuse a trained tokenizer directory")
    parser.add_argument("--seed", type=int, action="append", help="Repeat for independent model initializations")
    parser.add_argument("--data-seed", type=int, default=SEED)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--test-per-class", type=int, help="Freeze a bounded test before executing any training")
    args = parser.parse_args(argv)
    if len(set(args.counts)) != len(args.counts) or any(not 1 <= count <= 20 for count in args.counts):
        parser.error("each training set must contain 1–20 examples")
    if min(args.base_steps, args.sft_steps, args.batch, args.test_per_class or 1) < 1 or args.test_per_class == 0:
        parser.error("steps, batch and the test size must be positive")
    root = args.root.resolve()
    device = require_device(args.device)
    root.mkdir(parents=True, exist_ok=False)
    pool, val, calibration, test = select(args.data_seed, args.test_per_class)
    splits = {"candidate_pool": pool, "validation": val, "tokenizer_calibration": calibration, "final_test": test}
    for name, pairs in splits.items():
        write(root / f"{name}.json", [dict(a=a, b=b, expected=a + b) for a, b in pairs])
    if args.tokenizer:
        shutil.copytree(args.tokenizer, root / "tokenizer")
        tokenizer_source = {"type": "external", "path": str(args.tokenizer.resolve()), "data_provenance": "unverified"}
    else:
        tokenizer = RustBPETokenizer.train_from_iterator(
            ("".join(format_example(a, b, args.format)) + "\n" + BASE_END for a, b in calibration),
            768, mode="character")
        tokenizer.save(root / "tokenizer")
        tokenizer_source = {"type": "disjoint_calibration", "examples": len(calibration)}
    tokenizer = RustBPETokenizer.from_directory(root / "tokenizer")
    budget = packable(tokenizer, pool + val + calibration, args.format)
    seeds = list(dict.fromkeys(args.seed or [SEED]))
    report = dict(schema_version=1, seeds=seeds, data_seed=args.data_seed, depth=2, hidden_size=24,
                  run_id=root.name, initialization="shared_model_seed_within_each_seed_block",
                  context=CONTEXT, batch=args.batch, device=str(device), torch=torch.__version__,
                  base_steps=args.base_steps, sft_steps=args.sft_steps, format=args.format,
                  splits={name: {"count": len(pairs), "sha256": hashlib.sha256(
                      (root / f"{name}.json").read_bytes()).hexdigest()} for name, pairs in splits.items()},
                  tokenizer=tokenizer_source, tokenizer_sha256=tokenizer_sha256(tokenizer),
                  tokenizer_size=tokenizer.get_vocab_size(), base_delimiter=BASE_END,
                  generation_budget=budget, runs={})
    write(root / "report.json", report)
    common = ("--device-type", args.device, "--compute-dtype", "float32", "--attention-backend", "sdpa",
              "--execution-mode=eager", "--model-tag", TAG, "--device-batch-size", args.batch,
              "--total-batch-size", CONTEXT * args.batch, "--max-seq-len", CONTEXT)
    for seed, count in itertools.product(seeds, args.counts):
        label = f"seed{seed}-n{count}"
        arm = root / label
        arm.mkdir()
        (arm / "tokenizer").symlink_to(root / "tokenizer", target_is_directory=True)
        train = pool[:count]
        dataset = publish(arm, train, val, args.format)
        scores = dict(seed=seed, train_count=count, validation_count=len(val), heldout_ordered_count=len(test),
                      train_sha256=hashlib.sha256((arm / "train.json").read_bytes()).hexdigest())
        report["runs"][label] = scores
        for stage, family, steps, module, flags in (
            ("base", "base_checkpoints", args.base_steps, "scripts.base_train",
             ("--dataset-path", dataset, "--depth", 2, "--aspect-ratio", 12, "--head-dim", 12,
              "--attention", "mha", "--ffn-hidden-dim", 96, "--ffn-align", 8, "--window-pattern", "L",
              "--model-seed", seed, "--data-shuffle-seed", seed, "--warmup-steps", 2,
              "--packing-buffer-size", 16, "--track-packed-refs", "--exposure-audit-dir", arm / "exposure",
              "--eval-tokens", CONTEXT * args.batch,
              "--core-metric-every=-1", "--sample-every=-1", "--eval-final-only")),
            ("sft", "chatsft_checkpoints", args.sft_steps, "scripts.chat_sft",
             ("--sft-dataset-path", dataset, "--model-step", args.base_steps, "--sft-shuffle-seed", seed,
              "--sft-packing-policy", "epoch_first", "--eval-tokens", CONTEXT * max(args.batch, len(val)),
              "--min-val-examples", len(val), "--min-val-targets", len(val), "--min-val-task-examples", 1,
              "--load-optimizer", 0,
              "--eval-every=-1", "--chatcore-every=-1")),
        ):
            started = time.monotonic()
            run(arm, module, *common, "--num-iterations", steps, *flags)
            elapsed = time.monotonic() - started
            model, snapshot, metadata = load_model_from_dir(arm / family, device, "eval",
                                                             model_tag=TAG, step=steps, attention_backend="sdpa")
            if tokenizer_sha256(snapshot) != report["tokenizer_sha256"]:
                raise ValueError("The checkpoint tokenizer differs from the frozen experiment tokenizer")
            scores[stage] = training_summary(
                arm / family / TAG, metadata, device, elapsed, model.estimate_flops())
            scores[stage].update(measured_exposure(arm, stage, metadata))
            for split, pairs in (("train", train), ("validation", val), ("test", test)):
                summary, predictions = evaluate(model, snapshot, pairs, stage == "sft", budget, args.format)
                scores[stage][split] = summary
                write(arm / f"{stage}-{split}-predictions.json", predictions)
                print(f"seed={seed} N={count} {stage} {split}: {summary['answer_correct']}/{summary['total']}, "
                      f"full reasoning={summary.get('reasoning_correct', 'n/a')}", flush=True)
            write(root / "report.json", report)
            del model


if __name__ == "__main__":
    main()
