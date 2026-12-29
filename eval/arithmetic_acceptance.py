"""Greedy, calculator-free evaluation for frozen arithmetic acceptance suites."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import torch

from eval.fixed_scoring import fingerprint_protocol, sha256_file
from nanochat.checkpoint_manager import build_model, tokenizer_sha256
from nanochat.common import resolve_precision_policy
from nanochat.engine import KVCache
from nanochat.generation_config import validate_prompt_tokens
from nanochat.run_identity import _write_json_atomic
from nanochat.validation import unique_keys


TARGETS = {
    "one_digit": (100, 1.0), "two_digit": (500, .95), "carry": (200, .95),
    "three_digit": (200, .80), "two_term": (200, .95), "four_term": (200, .95),
    "eight_term": (100, .80), "sixteen_term": (100, .80), "chinese": (200, .80),
}
LENGTHS = {"A": 24, "B": 72, "C": 112}
ANSWER = re.compile(r"答案:\s*([0-9]{1,9})")
FINAL_NUMBER = re.compile(r"(?:最终)?答案:\s*([0-9]{1,9})[。.]?")
BARE_NUMBER = re.compile(r"([0-9]{1,9})[。.]?")
COLUMN = re.compile(r"([0-9]+),([0-9]),([0-9]+)")
PLAN = "计划:从个位向高位逐位相加"
CHAIN_DEFAULT = "请计算整数加法：{lhs}+{rhs}。只输出一行，格式为“答案：整数”。"


@dataclass(frozen=True)
class Completion:
    text: str
    tokens: list[int]
    finish_reason: str


def read_suite(path, digest, split, full_suite):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Frozen arithmetic suite SHA256 changed")
    rows = [json.loads(line, object_pairs_hook=unique_keys) for line in raw.splitlines() if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Empty suite or repeated case identifiers")
    source_split = {"seen": "train", "small_test": "test"}.get(split, split)
    for row in rows:
        operands = row["operands"]
        if (row["split"] != source_split or row["arm"] not in LENGTHS or not isinstance(row["prompt"], str)
                or not row["prompt"].strip() or not isinstance(operands, list) or len(operands) < 2
                or any(type(number) is not int or number < 0 for number in operands)
                or type(row["expected"]) is not int):
            raise ValueError(f"Invalid arithmetic case {row['id']!r}")
    if full_suite:
        if split != "test" or {row["kind"] for row in rows} != TARGETS.keys():
            raise ValueError("Full acceptance expects exactly the registered Test cohorts")
        for kind, (expected_count, _) in TARGETS.items():
            if sum(row["kind"] == kind for row in rows) != expected_count:
                raise ValueError(f"Unexpected number of cases for {kind}")
    return rows


class GreedyEvaluator:
    """Evaluate independent equal-length prefixes through the existing native KV cache."""

    def __init__(self, model, tokenizer, profile, batch_size):
        self.model = model
        self.tokenizer = tokenizer
        self.profile = profile
        self.batch_size = batch_size
        self.bos = tokenizer.get_bos_token_id()
        self.assistant_end = tokenizer.encode_special("<|assistant_end|>")
        self.special = {tokenizer.encode_special(token) for token in tokenizer.get_special_tokens()}

    def prompt_tokens(self, prompt):
        if self.profile == "text":
            return self.tokenizer.encode(prompt + "\n", prepend=self.bos)
        return self.tokenizer.render_for_completion({"messages": [
            {"role": "user", "content": prompt}, {"role": "assistant", "content": ""},
        ]})

    def __call__(self, requests):
        results = [None] * len(requests)
        groups = defaultdict(list)
        for index, (prompt, max_tokens) in enumerate(requests):
            tokens = self.prompt_tokens(prompt)
            validate_prompt_tokens(tokens, self.model.config.vocab_size)
            try:
                self.model.context_policy.check_request(len(tokens), max_tokens, model=self.model)
            except ValueError:
                results[index] = Completion("", [], "context_limit")
                continue
            groups[len(tokens), max_tokens].append((index, tokens))
        for (_, limit), group in sorted(groups.items()):
            for start in range(0, len(group), self.batch_size):
                batch = group[start:start + self.batch_size]
                generated = self._batch([tokens for _, tokens in batch], limit)
                for (index, _), completion in zip(batch, generated):
                    results[index] = completion
        return results

    @torch.inference_mode()
    def _batch(self, prompts, limit):
        model = self.model
        config = model.config
        device = model.get_device()
        ids = torch.tensor(prompts, device=device, dtype=torch.long)
        cache = KVCache(
            batch_size=len(prompts), num_heads=config.n_kv_head, head_dim=config.attention_head_dim,
            seq_len=ids.shape[1] + limit - 1, num_layers=config.n_layer, device=device,
            dtype=model.compute_dtype, **model.kv_cache_options(),
        )
        suffixes = [[] for _ in prompts]
        stops = [None] * len(prompts)
        for _ in range(limit):
            logits = model(ids, logits_mode="last", kv_cache=cache)[:, -1, :]
            next_ids = logits.argmax(dim=-1)
            for row, token in enumerate(next_ids.tolist()):
                if stops[row] is not None:
                    continue
                suffixes[row].append(token)
                if token in self.special:
                    if token == self.assistant_end:
                        stops[row] = "eos"
                    elif token == self.bos:
                        stops[row] = "doc_eos" if self.profile == "text" else "bos"
                    else:
                        stops[row] = "unexpected_special"
            if all(stops):
                break
            ids = next_ids.unsqueeze(1)
        return [Completion(self.tokenizer.decode(tokens[:-1] if stop else tokens), tokens, stop or "length")
                for tokens, stop in zip(suffixes, stops)]


def _normalized(text):
    return unicodedata.normalize("NFKC", text).strip()


def direct_answer(completion):
    match = ANSWER.fullmatch(_normalized(completion.text))
    return int(match[1]) if match else None


def _reference_columns(operands):
    result = []
    carry = 0
    place = 1
    for _ in range(len(str(max(operands)))):
        subtotal = sum(number // place % 10 for number in operands) + carry
        carry, digit = divmod(subtotal, 10)
        result.append([subtotal, digit, carry])
        place *= 10
    return result


def score(row, completion):
    if row["expected"] != sum(row["operands"]):
        raise ValueError("Frozen arithmetic answer differs from the independent scoring oracle")
    text = _normalized(completion.text)
    lines = [line.strip() for line in text.splitlines()]
    final_lines = [line for line in lines if FINAL_NUMBER.fullmatch(line)]
    final_value = FINAL_NUMBER.fullmatch(lines[-1]) if len(final_lines) == 1 else None
    answer = ANSWER.fullmatch(lines[-1]) if final_value else None
    bare = BARE_NUMBER.fullmatch(text)
    value = int(final_value[1]) if final_value else int(bare[1]) if bare else None
    arm = row["arm"]
    format_valid = answer is not None and len(lines) == {"A": 1, "B": 2, "C": 4}[arm]
    observed = None
    column_accuracy = None
    carry_accuracy = None
    positive_carry_accuracy = None
    plan_correct = None
    verified = None
    steps_correct = None
    if arm != "A":
        column_line = lines[0 if arm == "B" else 1] if len(lines) > (0 if arm == "B" else 1) else ""
        if column_line.startswith("逐位:"):
            parts = [COLUMN.fullmatch(part.strip()) for part in column_line.removeprefix("逐位:").split(";")]
            if parts and all(parts):
                observed = [list(map(int, part.groups())) for part in parts]
        columns = _reference_columns(row["operands"])
        if row["columns"] != columns:
            raise ValueError("Frozen derivation differs from the independent scoring oracle")
        format_valid = format_valid and observed is not None and len(observed) == len(columns)
        pairs = list(zip(observed or (), columns))
        column_accuracy = sum(left == right for left, right in pairs) / len(columns)
        carry_accuracy = sum(left[2] == right[2] for left, right in pairs) / len(columns)
        positive_carries = sum(column[2] > 0 for column in columns)
        if positive_carries:
            positive_carry_accuracy = sum(left[2] == right[2] > 0 for left, right in pairs) / positive_carries
        steps_correct = observed == columns
        if arm == "C":
            plan_correct = bool(lines and lines[0] == PLAN)
            check = re.fullmatch(r"校验:\s*([0-9]{1,9})", lines[2]) if len(lines) > 2 else None
            verified = bool(check and int(check[1]) == sum(row["operands"][:-1]))
            format_valid = format_valid and plan_correct and check is not None
    eos = completion.finish_reason in ("eos", "doc_eos")
    return {**asdict(completion), "answer": value, "answer_content_correct": value == row["expected"],
            "exact_success": bool(value == row["expected"] and format_valid and eos),
            "format_valid": bool(format_valid), "eos": eos,
            "complete_success": bool(value == row["expected"] and format_valid and eos
                                     and steps_correct is not False and verified is not False),
            "observed_columns": observed, "steps_correct": steps_correct, "plan_correct": plan_correct,
            "verification_correct": verified, "column_accuracy": column_accuracy,
            "carry_accuracy": carry_accuracy, "positive_carry_accuracy": positive_carry_accuracy}


def chain_inference(operands, generate, template, limit):
    """Run only model-generated partial sums. Reference answers never enter this function."""
    traces = [[] for _ in operands]
    partials = [numbers[0] for numbers in operands]
    for offset in range(1, max(map(len, operands))):
        indices = [index for index, values in enumerate(operands) if len(values) > offset and partials[index] is not None]
        if not indices:
            break
        requests = [(template.format(lhs=partials[index], rhs=operands[index][offset]), limit) for index in indices]
        for index, completion in zip(indices, generate(requests)):
            value = direct_answer(completion)
            traces[index].append({"left": partials[index], "right": operands[index][offset],
                                  "partial": value, **asdict(completion)})
            partials[index] = value if completion.finish_reason in ("eos", "doc_eos") else None
    return list(zip(partials, traces))


def score_chain(row, partial, trace):
    running = row["operands"][0]
    for step, operand in zip(trace, row["operands"][1:]):
        running += operand
        step["trajectory_prefix_correct"] = step["partial"] == running
        step["local_arithmetic_correct"] = step["partial"] == step["left"] + step["right"]
    return {"final": partial, "correct": partial == row["expected"], "steps": trace,
            "all_steps_correct": len(trace) == len(row["operands"]) - 1
            and all(step["trajectory_prefix_correct"] for step in trace)}


def summarize(predictions):
    def mean(values):
        values = [value for value in values if value is not None]
        return sum(values) / len(values) if values else None

    def metrics(rows):
        report = {"count": len(rows), "distinct_operations": len({tuple(sorted(row["operands"])) for row in rows})}
        for field in ("answer_content_correct", "exact_success", "complete_success", "format_valid", "eos",
                      "steps_correct", "column_accuracy", "carry_accuracy", "positive_carry_accuracy",
                      "plan_correct", "verification_correct"):
            report[field] = mean(row["generation"][field] for row in rows)
        report["chain_accuracy"] = mean(row["chain"]["correct"] for row in rows if "chain" in row)
        report["chain_all_steps_correct"] = mean(row["chain"]["all_steps_correct"] for row in rows if "chain" in row)
        return report

    by_kind = defaultdict(list)
    for row in predictions:
        by_kind[row["kind"]].append(row)
    cohorts = {}
    for kind, rows in sorted(by_kind.items()):
        report = metrics(rows)
        if kind in TARGETS:
            minimum, target = TARGETS[kind]
            report.update(planned_count=minimum, target=target)
            report["status"] = ("PARTIAL" if len(rows) < minimum else
                                "PASS" if report["answer_content_correct"] >= target else "FAIL")
            report["strict_status"] = ("PARTIAL" if len(rows) < minimum else
                                       "PASS" if report["exact_success"] >= target else "FAIL")
        if kind == "one_digit":
            sorted_groups = defaultdict(list)
            for row in rows:
                sorted_groups[tuple(sorted(row["operands"]))].append(row)
            report["operation_coverage"] = {
                "groups": [{"canonical_operands": list(key), "questions": len(group),
                            "correct_answers": sum(row["generation"]["answer_content_correct"] for row in group)}
                           for key, group in sorted(sorted_groups.items())],
                "possible_unordered_two_operand_0_to_9_pairs": 55,
            }
        cohorts[kind] = report
    return {"all": metrics(predictions), "by_kind": cohorts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--suite-sha256", required=True)
    parser.add_argument("--split", required=True, choices=("dev", "test", "seen", "small_test"))
    parser.add_argument("--full-suite", action="store_true")
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--tokenizer-sha256", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--profile", required=True, choices=("text", "chat"))
    parser.add_argument("--stage", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chain", action="store_true")
    parser.add_argument("--chain-template", default=CHAIN_DEFAULT)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.step < 0:
        parser.error("Invalid batch size or checkpoint step")
    if args.output_dir.exists():
        parser.error("Use a new output directory")
    rows = read_suite(args.suite, args.suite_sha256, args.split, args.full_suite)
    device = torch.device(args.device)
    precision = resolve_precision_policy(device, "bfloat16" if device.type == "cuda" else "float32")
    model, tokenizer, metadata = build_model(args.checkpoint_dir, args.step, device, "eval",
                                             precision_policy=precision, attention_backend="sdpa")
    if metadata["checkpoint_id"] != args.checkpoint_id or tokenizer_sha256(tokenizer) != args.tokenizer_sha256:
        parser.error("Checkpoint or tokenizer identity changed")
    evaluator = GreedyEvaluator(model, tokenizer, args.profile, args.batch_size)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    outputs = evaluator([(row["prompt"], LENGTHS[row["arm"]]) for row in rows])
    elapsed_direct = perf_counter() - started
    predictions = [{**row, "generation": score(row, generation)} for row, generation in zip(rows, outputs)]
    settings = {"temperature": 0, "tools": False, "mode": args.profile, "batch_size": args.batch_size,
                "direct_completion_budgets": LENGTHS, "chain": args.chain,
                "chain_template": args.chain_template if args.chain else None, "device": str(device),
                "attention_backend": model.attention_backend, "checkpoint_step": args.step,
                "gate": "unique explicit final integer or a standalone integer",
                "strict_gate": "correct integer, specified full-answer format and native EOS", "version": 2}
    protocol = fingerprint_protocol(suite_sha256=args.suite_sha256, tokenizer_sha256=args.tokenizer_sha256,
                                    checkpoint_id=args.checkpoint_id, settings=settings)
    summary = {"stage": args.stage, "split": args.split, "full_suite": args.full_suite,
               "suite_path": str(args.suite.resolve()), "protocol": protocol, **summarize(predictions),
               "seconds": {"direct": elapsed_direct, "chain": None},
               "chain_status": "pending" if args.chain else "not_run",
               "checkpoint": {"directory": str(args.checkpoint_dir.resolve()), "checkpoint_id": args.checkpoint_id,
                              "step": args.step}}
    if device.type == "cuda":
        summary["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        summary["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    raw_predictions = args.output_dir / "predictions.jsonl"
    with raw_predictions.open("x", encoding="utf-8") as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary["predictions_sha256"] = sha256_file(raw_predictions)
    _write_json_atomic(args.output_dir / "summary.json", summary)
    if args.chain:
        started_chain = perf_counter()
        chain = chain_inference([row["operands"] for row in rows], evaluator, args.chain_template, LENGTHS["A"])
        chain_predictions = args.output_dir / "chain_predictions.jsonl"
        with chain_predictions.open("x", encoding="utf-8") as file:
            for prediction, row, result in zip(predictions, rows, chain):
                prediction["chain"] = score_chain(row, *result)
                record = {key: prediction[key] for key in ("id", "kind", "operands", "expected", "chain")}
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        summary["chain_predictions_sha256"] = sha256_file(chain_predictions)
        summary.update(summarize(predictions), chain_status="completed")
        summary["seconds"]["chain"] = perf_counter() - started_chain
        if device.type == "cuda":
            summary["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            summary["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        _write_json_atomic(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
