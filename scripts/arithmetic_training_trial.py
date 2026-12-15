# 测试：九九加减乘除训练试验，无用可删除
"""Compile the supplied tables and train a small, task-local nanochat decoder."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import time

import torch

from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.gpt import GPT, GPTConfig


OPERATORS = {"add": ("+", "+"), "sub": ("-", "-"), "mul": ("×", "*"), "div": ("÷", "/")}
SIGNS = {"nonnegative": range(0, 10), "nonpositive": range(-9, 1)}
CHARS = "0123456789+-*/(),"
SPECIAL = ("<pad>", "<bos>", "<reply>", "<steps>", "<answer>", "<eos>")
VOCABULARY = (*SPECIAL, *CHARS)
PAD, BOS, REPLY, STEPS, ANSWER, EOS = range(len(SPECIAL))
CHAR_IDS = {char: len(SPECIAL) + index for index, char in enumerate(CHARS)}
INTEGER = re.compile(r"(?:0|-?[1-9][0-9]*)\Z")
OPERAND = r"(?:-?[0-9]|\(-?[0-9]\))"
EXPRESSION = re.compile(rf"\s*({OPERAND})\s*([+\-×÷])\s*({OPERAND})\s*=\s*\Z")


@dataclass(frozen=True)
class Problem:
    operation: str
    left: int
    right: int
    answer: int

    @property
    def question(self):
        symbol, _ = OPERATORS[self.operation]
        return f"{self.left} {symbol} ({self.right})"

    @property
    def prompt_tokens(self):
        _, symbol = OPERATORS[self.operation]
        # The explicit sign gives every original problem the same prefix length.
        return [BOS, *encode(f"{self.left:+d}{symbol}({self.right:+d})"), REPLY]

    @property
    def identity(self):
        return f"{self.operation}:{self.left}:{self.right}"


def encode(text):
    return [CHAR_IDS[char] for char in text]


def decode_text(tokens):
    if any(token < len(SPECIAL) or token >= len(VOCABULARY) for token in tokens):
        return None
    return "".join(VOCABULARY[token] for token in tokens)


def exact_answer(operation, a, b):
    if operation == "add":
        return a + b
    if operation == "sub":
        return a - b
    if operation == "mul":
        return a * b
    if b == 0:
        raise ValueError("The trial requires nonzero division denominators")
    result = Fraction(a, b)
    if result.denominator != 1:
        raise ValueError("The supplied division corpus is expected to contain only exact integer quotients")
    return result.numerator


def read_tables(directory):
    tables = {f"{op}_{sign}.jsonl": (op, valid) for op in OPERATORS for sign, valid in SIGNS.items()}
    cases = {}
    source_hashes = {}
    source_rows = 0
    for name, (operation, valid) in tables.items():
        raw = (directory / name).read_bytes()
        source_hashes[name] = hashlib.sha256(raw).hexdigest()
        for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            table = json.loads(line)
            for index, item in enumerate(table["数据"], 1):
                trace = f"{name}:{line_number}#{index}"
                a, b = item["数值1"], item["数值2"]
                if type(a) is not int or type(b) is not int or a not in valid or b not in valid:
                    raise ValueError(f"Operands do not match the table domain at {trace}")
                match = EXPRESSION.fullmatch(item["表达式"])
                if (not match or (int(match[1].strip("()")), match[2], int(match[3].strip("()")))
                        != (a, OPERATORS[operation][0], b)):
                    raise ValueError(f"Expression does not match the operand fields at {trace}")
                answer = exact_answer(operation, a, b)
                if Fraction(item["答案"]) != answer:
                    raise ValueError(f"Incorrect answer at {trace}")
                problem = Problem(operation, a, b, answer)
                _, provenance = cases.setdefault(problem.identity, (problem, []))
                provenance.append({"source": name, "line": line_number, "item": index,
                                   "source_strategies": [strategy["策略名称"] for strategy in item["推理策略"]]})
                source_rows += 1
    if not cases:
        raise ValueError("No arithmetic rules were read from the eight input tables")
    return list(cases.values()), {"source_rows": source_rows, "distinct_questions": len(cases),
                                 "duplicate_rows": source_rows - len(cases), "source_sha256": source_hashes}


def result_sign(a, b):
    return 0 if a == 0 or b == 0 else (1 if (a < 0) == (b < 0) else -1)


def proof(problem):
    """Compile a compact canonical trace with explicit dependencies in the dataset."""
    a, b = problem.left, problem.right
    steps = []

    def emit(rule, inputs, value):
        name = f"s{len(steps) + 1}"
        steps.append({"id": name, "rule": rule, "inputs": list(inputs), "result": value})
        return name

    if problem.operation in ("add", "sub"):
        delta = b if problem.operation == "add" else -b
        direction = 1 if delta > 0 else -1 if delta < 0 else 0
        change = emit("signed_change", ["b"], delta)
        last, value = "a", a
        for _ in range(max(1, abs(delta))):
            value += direction
            last = emit("advance_one_unit", [last, change], value)
    elif problem.operation == "mul":
        sign = emit("product_sign", ["a", "b"], result_sign(a, b))
        last, magnitude = "zero", 0
        for _ in range(abs(b)):
            magnitude += abs(a)
            last = emit("add_absolute_left", [last, "a"], magnitude)
        if last == "zero":
            last = emit("zero_product", ["b"], 0)
        value = steps[0]["result"] * magnitude
        last = emit("apply_product_sign", [sign, last], value)
    else:
        sign = emit("quotient_sign", ["a", "b"], result_sign(a, b))
        remainder, last, count = abs(a), "abs(a)", 0
        while remainder:
            remainder -= abs(b)
            count += 1
            if remainder < 0:
                raise ValueError("Division trace is not exact")
            last = emit("subtract_absolute_divisor", [last, "b"], remainder)
        value = steps[0]["result"] * count
        quotient = emit("count_subtractions_and_apply_sign", [sign, last], value)
        emit("verify_product_equals_numerator", [quotient, "b", "a"], value * b)
        last = quotient
    if value != problem.answer:
        raise ValueError(f"Compiled final answer differs for {problem.identity}")
    return steps, last


def step_body(steps):
    return ",".join(str(step["result"]) for step in steps)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(cases, directory):
    lines, outcomes, encoded = [], [], []
    for problem, sources in cases:
        steps, reference = proof(problem)
        body = step_body(steps)
        reasoning = [STEPS, *encode(body)]
        result = [ANSWER, *encode(str(problem.answer)), EOS]
        sequence = [*problem.prompt_tokens, *reasoning, *result]
        regions = [0] * len(problem.prompt_tokens) + [1] * len(reasoning) + [2] * len(result)
        encoded.append((sequence, regions))
        outcomes.append(steps)
        lines.append(json.dumps({
            "id": problem.identity, "operation": problem.operation, "operands": [problem.left, problem.right],
            "answer": problem.answer, "steps": steps, "answer_from": reference, "sources": sources,
            "messages": [{"role": "user", "content": problem.question}, {"role": "assistant", "content": [
                {"type": "reasoning", "text": body}, {"type": "final", "text": str(problem.answer)}]}],
        }, ensure_ascii=False, separators=(",", ":")))
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    for split in ("train", "validation", "test"):
        (directory / f"{split}.jsonl").write_bytes(payload)
    return encoded, outcomes, hashlib.sha256(payload).hexdigest()


def make_tensors(encoded, device):
    width = max(len(tokens) for tokens, _ in encoded)
    rows, regions = [], []
    for tokens, labels in encoded:
        padding = width - len(tokens)
        rows.append(tokens + [PAD] * padding)
        regions.append(labels + [0] * padding)
    tokens = torch.tensor(rows, dtype=torch.long, device=device)
    target_regions = torch.tensor(regions, dtype=torch.int8, device=device)[:, 1:].contiguous()
    targets = tokens[:, 1:].masked_fill(target_regions == 0, -1)
    return tokens[:, :-1].contiguous(), targets, target_regions


def regional_ce(model, batch):
    x, labels, regions = batch
    token_ce = model(x, labels, loss_reduction="none").view_as(labels)
    step_mask, answer_mask = regions == 1, regions == 2
    return (torch.where(step_mask, token_ce, 0).sum(), step_mask.sum(),
            torch.where(answer_mask, token_ce, 0).sum(), answer_mask.sum())


@torch.inference_mode()
def greedy(model, problems, max_new_tokens, batch_size, device):
    for offset in range(0, len(problems), batch_size):
        prompts = [problem.prompt_tokens for problem in problems[offset:offset + batch_size]]
        tokens = torch.tensor(prompts, dtype=torch.long, device=device)
        prefix_len = tokens.size(1)
        finished = torch.zeros(len(prompts), dtype=torch.bool, device=device)
        for index in range(max_new_tokens):
            next_ids = model(tokens, logits_mode="last")[:, -1].argmax(dim=-1)
            next_ids = torch.where(finished, EOS, next_ids)
            tokens = torch.cat((tokens, next_ids[:, None]), dim=1)
            finished |= next_ids.eq(EOS)
            if (index + 1) % 8 == 0 and finished.all().item():
                break
        for row in tokens[:, prefix_len:].tolist():
            ended = EOS in row
            yield (row[:row.index(EOS)] if ended else row), ended


def parse_generated(tokens, ended, expected_steps):
    if not ended or tokens.count(ANSWER) != 1:
        return None, None
    boundary = tokens.index(ANSWER)
    answer_text = decode_text(tokens[boundary + 1:])
    answer = int(answer_text) if answer_text is not None and INTEGER.fullmatch(answer_text) else None
    if not tokens or tokens[0] != STEPS or tokens.count(STEPS) != 1:
        return answer, None
    trace = decode_text(tokens[1:boundary])
    fields = trace.split(",") if trace is not None else []
    if not 0 < len(fields) <= expected_steps + 4 or not all(INTEGER.fullmatch(field) for field in fields):
        return answer, None
    return answer, [int(field) for field in fields]


def metrics(rows):
    count = len(rows)
    return {"questions": count,
            "answer_correct": sum(row["answer_correct"] for row in rows),
            "answer_accuracy": sum(row["answer_correct"] for row in rows) / count,
            "all_steps_correct": sum(row["all_steps_correct"] for row in rows),
            "all_steps_accuracy": sum(row["all_steps_correct"] for row in rows) / count,
            "required_steps_correct": sum(row["required_steps_correct"] for row in rows),
            "required_steps_total": sum(row["required_steps_total"] for row in rows),
            "required_step_accuracy": (sum(row["required_steps_correct"] for row in rows) /
                                       sum(row["required_steps_total"] for row in rows)),
            "complete_correct": sum(row["complete_correct"] for row in rows),
            "complete_accuracy": sum(row["complete_correct"] for row in rows) / count,
            "answer_correct_steps_wrong": sum(row["answer_correct"] and not row["all_steps_correct"] for row in rows),
            "eos": sum(row["eos"] for row in rows),
            "format_invalid": sum(not row["format_valid"] for row in rows)}


@torch.inference_mode()
def evaluate(model, batch, problems, outcomes, args, device):
    model.eval()
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    for start in range(0, len(problems), args.eval_batch_size):
        window = tuple(tensor[start:start + args.eval_batch_size] for tensor in batch)
        totals += torch.stack(regional_ce(model, window)).to(torch.float64)
    step_sum, step_count, answer_sum, answer_count = totals.tolist()
    rows = []
    for problem, steps, (tokens, ended) in zip(problems, outcomes, greedy(
            model, problems, args.max_generation_tokens, args.eval_batch_size, device), strict=True):
        reference = [step["result"] for step in steps]
        answer, claims = parse_generated(tokens, ended, len(reference))
        correct = answer == problem.answer
        process = claims == reference
        rows.append({"id": problem.identity, "operator": problem.operation, "question": problem.question,
                     "expected_answer": problem.answer, "generated_answer": answer,
                     "expected_steps": reference, "generated_steps": claims, "eos": ended,
                     "format_valid": answer is not None and claims is not None,
                     "answer_correct": correct, "all_steps_correct": process, "complete_correct": correct and process,
                     "required_steps_total": len(reference),
                     "required_steps_correct": sum(a == b for a, b in zip(reference, claims or ())),
                     "generated": "".join(VOCABULARY[token] for token in tokens)})
    model.train()
    result = metrics(rows)
    result["by_operation"] = {op: metrics([row for row in rows if row["operator"] == op]) for op in OPERATORS}
    result["teacher_forced_loss"] = {"step_ce": step_sum / step_count, "step_tokens": int(step_count),
                                     "answer_and_eos_ce": answer_sum / answer_count, "answer_tokens": int(answer_count)}
    return result, rows


def learning_rate(update, args):
    if update <= args.warmup:
        return args.lr * update / max(1, args.warmup)
    fraction = (update - args.warmup) / max(1, args.updates - args.warmup)
    return args.lr * (0.22 + 0.78 * 0.5 * (1 + math.cos(math.pi * fraction)))


def checkpoint(path, model, optimizer, update, args, dataset_sha256, evaluation):
    if any(not torch.isfinite(parameter).all().item() for parameter in model.parameters()):
        raise ValueError("Non-finite model parameter in checkpoint")
    for state in optimizer.state.values():
        if any(torch.is_tensor(value) and not torch.isfinite(value).all().item() for value in state.values()):
            raise ValueError("Non-finite optimizer state in checkpoint")
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"step": update, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "model_config": asdict(model.config), "vocabulary": VOCABULARY,
                "dataset_sha256": dataset_sha256, "evaluation": evaluation,
                "step_loss_weight": args.step_weight, "answer_loss_weight": args.answer_weight}, temporary)
    temporary.replace(path)


def train(args):
    start = time.monotonic()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    cases, source = read_tables(args.input_dir)
    encoded, outcomes, dataset_sha256 = prepare(cases, args.run_dir)
    problems = [problem for problem, _ in cases]
    longest_prompt = max(len(problem.prompt_tokens) for problem in problems)
    longest_sequence = max(len(tokens) for tokens, _ in encoded)
    args.max_generation_tokens = longest_sequence - longest_prompt + 8
    context = ((longest_prompt + args.max_generation_tokens + 15) // 16) * 16
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    policy = resolve_precision_policy(device, args.dtype)
    apply_precision_policy(policy)
    config = GPTConfig(sequence_len=context, vocab_size=len(VOCABULARY), n_layer=args.depth,
                       n_embd=args.width, n_head=4, n_kv_head=2, ffn_hidden_dim=3 * args.width,
                       ffn_activation="swiglu", window_pattern="L", embedding_precision="C",
                       compute_dtype=policy.dtype_name)
    with torch.device(device):
        model = GPT(config)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01, fused=True)
    data = make_tensors(encoded, device)
    rng = torch.Generator().manual_seed(args.seed)
    settings = source | {"data_sha256": dataset_sha256, "split_policy": "identical_train_validation_test",
                         "model": asdict(config), "parameters": sum(param.numel() for param in model.parameters()),
                         "vocabulary": VOCABULARY, "device": torch.cuda.get_device_name(device),
                         "seed": args.seed, "batch_size": args.batch_size, "max_updates": args.updates,
                         "step_loss_weight": args.step_weight, "answer_loss_weight": args.answer_weight,
                         "eval_every": args.eval_every}
    write_json(args.run_dir / "experiment.json", settings)
    print(json.dumps(settings, ensure_ascii=False), flush=True)
    order, cursor = torch.empty(0, dtype=torch.long), 0
    best_key = (-1, -1, -1)
    best_step = 0
    best_metrics, best_rows = None, None
    with (args.run_dir / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for update in range(1, args.updates + 1):
            if cursor >= len(order):
                order, cursor = torch.randperm(len(problems), generator=rng), 0
            idx = order[cursor:cursor + args.batch_size].to(device)
            cursor += args.batch_size
            optimizer.param_groups[0]["lr"] = learning_rate(update, args)
            optimizer.zero_grad(set_to_none=True)
            step_sum, step_tokens, answer_sum, answer_tokens = regional_ce(model, tuple(t[idx] for t in data))
            step_loss, answer_loss = step_sum / step_tokens, answer_sum / answer_tokens
            loss = (args.step_weight * step_loss + args.answer_weight * answer_loss) / (args.step_weight + args.answer_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if update == 1 or update % 50 == 0:
                values = {"update": update, "loss": float(loss.detach()), "step_ce": float(step_loss.detach()),
                          "answer_and_eos_ce": float(answer_loss.detach()), "seconds": time.monotonic() - start}
                print(json.dumps(values), file=log)
                print(json.dumps(values), flush=True)
            if update % args.eval_every and update != args.updates:
                continue
            result, rows = evaluate(model, data, problems, outcomes, args, device)
            key = (result["complete_correct"], result["answer_correct"], result["required_steps_correct"])
            values = {"update": update, "validation": result, "seconds": time.monotonic() - start}
            print(json.dumps(values), file=log)
            print(json.dumps(values), flush=True)
            if key > best_key:
                best_key, best_step, best_metrics, best_rows = key, update, result, rows
                checkpoint(args.run_dir / "best.pt", model, optimizer, update, args, dataset_sha256, result)
                write_json(args.run_dir / "best_validation.json", values)
            if result["complete_correct"] == len(problems):
                break
    checkpoint(args.run_dir / "last.pt", model, optimizer, update, args, dataset_sha256, result)
    (args.run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in best_rows), encoding="utf-8",
    )
    # Both named evaluation splits contain exactly the same bytes and use deterministic greedy generation.
    report = settings | {"completed_updates": update, "selected_update": best_step, "validation": best_metrics,
                         "test": best_metrics, "test_reuses_identical_validation_predictions": True,
                         "elapsed_seconds": time.monotonic() - start}
    write_json(args.run_dir / "report.json", report)
    print(json.dumps({"selected_update": best_step, "validation": best_metrics, "elapsed_seconds": report["elapsed_seconds"]}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Eight normalized arithmetic table filenames")
    parser.add_argument("--run-dir", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--updates", type=int, default=2400)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--step-weight", type=float, default=1.0)
    parser.add_argument("--answer-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.depth, args.width, args.batch_size, args.eval_batch_size, args.updates, args.eval_every) < 1:
        parser.error("Model size, batch sizes and update budgets must be positive")
    if args.depth < 2 or args.width % 8 or args.warmup < 0 or args.warmup > args.updates:
        parser.error("Use at least two decoder blocks, a width divisible by eight, and valid warmup")
    if any(not math.isfinite(value) or value <= 0 for value in (args.lr, args.step_weight, args.answer_weight)):
        parser.error("Learning rate and both loss weights must be finite and positive")
    train(args)


if __name__ == "__main__":
    main()
