"""
Evaluate the Chat model.
All the generic code lives here, and all the evaluation-specific
code lives in nanochat directory and is imported from here.

Example runs:
python -m tasks.chat_eval -i sft -a ARC-Easy
torchrun --nproc_per_node=8 -m tasks.chat_eval -- -i sft -a ARC-Easy
"""

import argparse
import hashlib
import json
import math
import os
from functools import partial

import torch
import torch.distributed as dist

from chat.engine import Engine
from nanochat.common import (
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_dist_info,
    print0,
)
from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step
from nanochat.runtime.paths import get_base_dir
from tasks.arc import ARC
from tasks.chinese_mc import CMMLU, CEval
from tasks.common import collect_hub_dataset_contracts
from tasks.eval_artifacts import (
    atomic_write_json,
    checkpoint_report_filename,
    ensure_distinct_paths,
    report_identity_fields,
    resolved_checkpoint_from_meta,
    validate_output_target,
)
from tasks.gsm8k import GSM8K
from tasks.math import MATH, MATH500, AIMELite
from tasks.mmlu import MMLU
from tasks.p0_manifest import verify_manifest
from tasks.university import (
    BBH,
    GPQA,
    BigBenchLite,
    ChineseUniversity,
    IFEval,
    MMLUPro,
    SWEbenchLite,
    SWEbenchVerified,
    TruthfulQA,
)

CHATCORE_TASKS = ["ARC-Easy", "ARC-Challenge", "MMLU", "HumanEval"]
CHATCORE_CATEGORICAL_TASKS = ["ARC-Easy", "ARC-Challenge", "MMLU"]
CHINESE_GATE_TASKS = ["C-Eval", "C-Eval-Hard", "CMMLU"]
UNIVERSITY_GATE_TASKS = [
    "MMLU-Pro",
    "GPQA",
    "BBH",
    "IFEval",
    "TruthfulQA",
    "MBPP",
    "MATH500",
    "AIME-Lite",
]
DEFAULT_CHAT_TASKS = CHATCORE_TASKS + CHINESE_GATE_TASKS
UNAVAILABLE_CODE_TASKS = frozenset({"HumanEval", "MBPP"})
CHINESE_SMOKE_PROBLEMS = 32
CHAT_EVAL_SCHEMA = "nanochat.chat_eval.v3"

CHAT_TASKS = {
    "MMLU": partial(MMLU, subset="all", split="test"),
    "ARC-Easy": partial(ARC, subset="ARC-Easy", split="test"),
    "ARC-Challenge": partial(ARC, subset="ARC-Challenge", split="test"),
    "C-Eval": partial(CEval, subset="all", split="val"),
    "C-Eval-Hard": partial(CEval, subset="hard", split="val"),
    "CMMLU": partial(CMMLU, subset="all", split="test"),
    "GSM8K": partial(GSM8K, subset="main", split="test"),
    "MATH": partial(MATH, subset="default", split="test"),
    "MATH500": partial(MATH500, subset="default", split="test"),
    "AIME-Lite": partial(AIMELite, subset="default", split="test"),
    "MMLU-Pro": partial(MMLUPro, subset="default", split="test"),
    "GPQA": partial(GPQA, subset="gpqa_diamond", split="train"),
    "BBH": partial(BBH, subset="default", split="test"),
    "Big-Bench-Lite": partial(BigBenchLite, subset="default", split="test"),
    "IFEval": partial(IFEval, subset="default", split="train"),
    "TruthfulQA": partial(TruthfulQA, subset="multiple_choice", split="validation"),
    "SWE-bench-Lite": partial(SWEbenchLite, subset="default", split="test"),
    "SWE-bench-Verified": partial(SWEbenchVerified, subset="default", split="test"),
    "Chinese-University": partial(ChineseUniversity, subset="default", split="test"),
}

BASELINE_ACCURACIES = {
    "ARC-Easy": 0.25,  # multiple choice 1 of 4 => 25%
    "ARC-Challenge": 0.25,  # multiple choice 1 of 4 => 25%
    "MMLU": 0.25,  # multiple choice 1 of 4 => 25%
    "HumanEval": 0.0,  # open-ended => 0%
    "C-Eval": 0.25,  # multiple choice 1 of 4 => 25%
    "C-Eval-Hard": 0.25,  # multiple choice 1 of 4 => 25%
    "CMMLU": 0.25,  # multiple choice 1 of 4 => 25%
    "GSM8K": 0.0,  # generative exact/numeric answer
    "MATH": 0.0,  # generative exact/numeric answer
    "MATH500": 0.0,  # generative exact/numeric answer
    "AIME-Lite": 0.0,  # generative exact/numeric answer
    "MMLU-Pro": 0.1,  # multiple choice, commonly 10 choices
    "GPQA": 0.25,  # multiple choice 1 of 4
    "BBH": 0.0,  # generative exact/rule answer
    "Big-Bench-Lite": 0.0,  # generative exact/rule answer
    "IFEval": 0.0,  # official instruction-following strict prompt accuracy
    "MBPP": 0.0,  # code generation
    "SWE-bench-Lite": 0.0,  # unified-diff smoke only, not resolved rate
    "SWE-bench-Verified": 0.0,  # unified-diff smoke only, not resolved rate
    "Chinese-University": 0.25,  # multiple choice 1 of 4 by default
}


def task_random_baseline(task_name, task_object, num_problems):
    """Return the expected accuracy of uniform random categorical choices."""
    if task_object.eval_type == "categorical":
        if num_problems < 1:
            raise ValueError(f"{task_name}: cannot calculate a random baseline for an empty suite")
        reciprocal_choice_counts = []
        for index in range(num_problems):
            problem = task_object[index]
            letters = problem.get("letters")
            if not isinstance(letters, (list, tuple)) or len(letters) < 2:
                raise ValueError(
                    f"{task_name}:{index}: categorical random baseline requires at least two choices"
                )
            reciprocal_choice_counts.append(1.0 / len(letters))
        return sum(reciprocal_choice_counts) / len(reciprocal_choice_counts)
    return BASELINE_ACCURACIES.get(task_name, 0.0)


def _reported_random_baseline(task_name, result_details):
    detail = result_details.get(task_name, {})
    baseline = detail.get("random_baseline")
    if baseline is None:
        baseline = BASELINE_ACCURACIES.get(task_name)
    if (
        isinstance(baseline, bool)
        or not isinstance(baseline, (int, float))
        or not math.isfinite(baseline)
        or not 0.0 <= baseline < 1.0
    ):
        raise ValueError(f"{task_name}: missing or invalid random_baseline in result details")
    return float(baseline)


def validate_chat_eval_request(
    *,
    batch_size,
    num_samples,
    max_new_tokens,
    temperature,
    top_k,
    top_p=1.0,
    repetition_penalty=1.0,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    max_problems=None,
):
    for name, value in (
        ("batch_size", batch_size),
        ("num_samples", num_samples),
        ("max_new_tokens", max_new_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("temperature must be finite and non-negative")
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0.0 < top_p <= 1.0
    ):
        raise ValueError("top_p must be finite and in (0, 1]")
    if (
        isinstance(repetition_penalty, bool)
        or not isinstance(repetition_penalty, (int, float))
        or not math.isfinite(repetition_penalty)
        or repetition_penalty <= 0.0
    ):
        raise ValueError("repetition_penalty must be positive and finite")
    for name, value in (
        ("presence_penalty", presence_penalty),
        ("frequency_penalty", frequency_penalty),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be finite")
    if max_problems is not None and (
        isinstance(max_problems, bool) or not isinstance(max_problems, int) or max_problems < 1
    ):
        raise ValueError("max_problems must be None or a positive integer")


def resolve_task_plan(
    task_name,
    *,
    eval_profile,
    include_chinese_gate,
    include_university_gate,
    max_problems,
    chinese_smoke_problems,
):
    if task_name is not None:
        task_names = [name.strip() for name in task_name.split("|")]
        return task_names, dict.fromkeys(task_names, max_problems)
    task_names = (
        CHATCORE_TASKS
        + (CHINESE_GATE_TASKS if include_chinese_gate else [])
        + (UNIVERSITY_GATE_TASKS if include_university_gate else [])
    )
    # Keep historical full-suite metric definitions intact. An incomplete suite
    # cannot produce ChatCORE or university-gate scores.
    task_names = [name for name in task_names if name not in UNAVAILABLE_CODE_TASKS]
    limits = dict.fromkeys(task_names, max_problems)
    if eval_profile == "development" and max_problems is None:
        for name in CHINESE_GATE_TASKS:
            if name in limits:
                limits[name] = chinese_smoke_problems
    return task_names, limits


def task_suite_identity(task_object, num_problems):
    """Bind a score to the exact ordered normalized problems it evaluated."""
    digest = hashlib.sha256()
    for index in range(num_problems):
        encoded = json.dumps(
            task_object[index],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return {
        "schema": "nanochat.chat_task_suite.v1",
        "problem_count": num_problems,
        "ordered_problem_fingerprint": "sha256:" + digest.hexdigest(),
        "data_contracts": collect_hub_dataset_contracts(task_object),
    }


# -----------------------------------------------------------------------------
# Generative evaluation loop (we go one problem at a time, sample, evaluate)


def run_generative_eval(
    task_object,
    tokenizer,
    model,
    engine,
    num_samples,
    max_new_tokens,
    temperature,
    top_k,
    top_p,
    repetition_penalty,
    presence_penalty,
    frequency_penalty,
    max_problems=None,
    seed=42,
    response_mode="direct",
    thinking_stats=None,
):

    ddp, ddp_rank, _ddp_local_rank, ddp_world_size = get_dist_info()
    device = model.get_device()

    num_problems = len(task_object) if max_problems is None else min(len(task_object), max_problems)

    # Run the evaluation
    num_passed, total = 0, 0
    close_token = tokenizer.encode_special("</think>") if response_mode == "thinking" else None
    stats = dict(samples=0, closed=0, nonempty_reasoning=0, closed_without_answer=0)
    for i in range(ddp_rank, num_problems, ddp_world_size):
        conversation = task_object[i]

        # Tokenize the prompt
        encoded_prompt = (
            tokenizer.render_for_completion(conversation, assistant_prefill_mode="thinking")
            if close_token is not None
            else tokenizer.render_for_completion(conversation)
        )
        # Get the completions
        results, _ = engine.generate_batch(
            encoded_prompt,
            num_samples=num_samples,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed + i,
        )
        # Decode the completions as text
        prefix_length = len(encoded_prompt)
        completions = []
        for result_tokens in results:
            generated = result_tokens[prefix_length:]
            if close_token is None:
                completions.append(tokenizer.decode(generated))
                continue
            stats["samples"] += 1
            if close_token not in generated:
                continue
            boundary = generated.index(close_token)
            stats["closed"] += 1
            stats["nonempty_reasoning"] += bool(tokenizer.decode(generated[:boundary]).strip())
            answer = tokenizer.decode(generated[boundary + 1:]).strip()
            if answer:
                completions.append(answer)
            else:
                stats["closed_without_answer"] += 1
        # Evaluate success criteria
        outcomes = [task_object.evaluate(conversation, completion) for completion in completions]
        passed = any(outcomes)

        # Keep stats
        total += 1
        num_passed += int(passed)

        # Logging (overwrite the same line in the console)
        print(
            f"\r\033[KRank {ddp_rank} | {num_passed}/{total} ({100 * num_passed / total:.2f}%)",
            end="",
            flush=True,
        )

    # Finish the in-place progress line with a newline before final summary
    print()

    # Aggregate results across all ranks
    if ddp:
        num_passed_tensor = torch.tensor([num_passed], dtype=torch.long, device=device)
        total_tensor = torch.tensor([total], dtype=torch.long, device=device)
        dist.all_reduce(num_passed_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
        num_passed = num_passed_tensor.item()
        total = total_tensor.item()

    if thinking_stats is not None and close_token is not None:
        if ddp:
            counts = torch.tensor(list(stats.values()), dtype=torch.long, device=device)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            stats = dict(zip(stats, counts.tolist()))
        thinking_stats.update(stats)
        for key in ("closed", "nonempty_reasoning", "closed_without_answer"):
            thinking_stats[f"{key}_rate"] = stats[key] / stats["samples"] if stats["samples"] else 0.0

    print0("=" * 50)
    print0(f"Final: {num_passed}/{total} ({100 * num_passed / total:.2f}%)")

    return num_passed, total


# -----------------------------------------------------------------------------
# Categorical evaluation loop
# A lot easier because we don't have to sample. Therefore, we can actually go
# batches at a time and just check the logits for correct answer choices.


def run_categorical_eval(task_object, tokenizer, model, batch_size, max_problems=None):

    ddp, ddp_rank, _ddp_local_rank, ddp_world_size = get_dist_info()
    device = model.get_device()
    pad_token_id = (
        tokenizer.get_pad_token_id()
    )  # padding positions are ignored by the categorical mask

    # We'll process batches of independent problems at a time because there is no sampling needed
    num_problems = len(task_object) if max_problems is None else min(len(task_object), max_problems)

    def ceil_div(x, y):
        return -(-x // y)

    num_batches = ceil_div(num_problems, batch_size)

    # Run the evaluation
    letter_to_id_cache = {}  # many letters will repeat often, let's save the tokenizer some work
    num_passed, total = 0, 0
    for i in range(ddp_rank, num_batches, ddp_world_size):
        i0, i1 = i * batch_size, min((i + 1) * batch_size, num_problems)

        # Prepare the batch of problems. They might all be of different length, so we pad/collate them.
        conversations = [task_object[ii] for ii in range(i0, i1)]
        # SFT teaches the first direct-answer token only after the canonical
        # empty thinking wrapper. Score choices at that same conditional
        # position instead of asking logits immediately after ``assistant\n``.
        prompt_ids = [
            tokenizer.render_for_completion(conversation) for conversation in conversations
        ]
        max_length = max(len(ids) for ids in prompt_ids)
        answer_time_positions = [
            len(ids) - 1 for ids in prompt_ids
        ]  # where the last token is (and the predicted answer)
        padded_prompt_ids = [ids + [pad_token_id] * (max_length - len(ids)) for ids in prompt_ids]
        prompt_ids = torch.tensor(padded_prompt_ids, dtype=torch.long, device=device)

        # Get the logits for the whole batch of conversations in parallel (efficiency win here)
        with torch.no_grad():
            logits = model(prompt_ids)  # (B, T, V)

        # Focus on the available answer on just the letters corresponding to choices
        # Note that this helps the evaluation a lot because it specifically narrows the focus to only the available letters
        # The much harder alternative would be to just generate from the Assistant and check if it responded with the correct
        # letter (e.g. A, B, C, D), but evaluations typically make the task easier in this way.
        for idx, conversation in enumerate(conversations):
            # get the token ids of all the available letters of this problem
            letters = conversation["letters"]
            letter_ids = []
            for letter in letters:
                if letter not in letter_to_id_cache:
                    encoded_letter = tokenizer.encode(letter)
                    if len(encoded_letter) != 1:
                        raise ValueError(
                            f"answer choice {letter!r} must encode to exactly one token, got {len(encoded_letter)}"
                        )
                    letter_to_id_cache[letter] = encoded_letter[0]
                letter_ids.append(letter_to_id_cache[letter])
            # focus logits just down to the answer position and the available letters of the answer
            answer_pos = answer_time_positions[idx]
            focus_logits = logits[idx, answer_pos, letter_ids]
            # get the argmax letter (the predicted answer)
            argmax_letter_id = focus_logits.argmax(dim=-1).item()
            predicted_letter = letters[argmax_letter_id]
            # evaluate the outcome
            outcome = task_object.evaluate(conversation, predicted_letter)
            num_passed += int(outcome)
            total += 1

    # Aggregate results across all ranks
    if ddp:
        num_passed_tensor = torch.tensor([num_passed], dtype=torch.long, device=device)
        total_tensor = torch.tensor([total], dtype=torch.long, device=device)
        dist.all_reduce(num_passed_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
        num_passed = num_passed_tensor.item()
        total = total_tensor.item()

    average = num_passed / total
    print0(f"Final: {num_passed}/{total} ({100 * average:.2f}%)")
    return num_passed, total


# -----------------------------------------------------------------------------


def run_chat_eval(
    task_name,
    model,
    tokenizer,
    engine,
    batch_size=1,
    num_samples=1,
    max_new_tokens=512,
    temperature=0.0,
    top_k=50,
    top_p=1.0,
    repetition_penalty=1.0,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    max_problems=None,
    seed=42,
    return_details=False,
    response_mode="direct",
):
    if response_mode not in ("direct", "thinking"):
        raise ValueError("response_mode must be direct or thinking")
    validate_chat_eval_request(
        batch_size=batch_size,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        max_problems=max_problems,
    )
    # Create the evaluation object
    if task_name in UNAVAILABLE_CODE_TASKS:
        raise ValueError(f"{task_name} requires an isolated code-evaluation runner; unavailable")
    if task_name not in CHAT_TASKS:
        valid = "|".join(CHAT_TASKS)
        raise KeyError(f"Unknown chat eval task {task_name!r}. Valid tasks: {valid}")
    task_module = CHAT_TASKS[task_name]
    task_object = task_module()
    if len(task_object) == 0:
        raise ValueError(f"chat eval task {task_name!r} contains no problems")
    # Run the evaluation
    thinking_stats = {}
    effective_mode = response_mode if task_object.eval_type == "generative" else "direct"
    if task_object.eval_type == "generative":
        num_passed, total = run_generative_eval(
            task_object,
            tokenizer,
            model,
            engine,
            num_samples,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            max_problems=max_problems,
            seed=seed,
            response_mode=effective_mode,
            thinking_stats=thinking_stats,
        )
        default_metric_name = "accuracy" if num_samples == 1 else f"pass@{num_samples}"
    elif task_object.eval_type == "categorical":
        num_passed, total = run_categorical_eval(
            task_object,
            tokenizer,
            model,
            batch_size,
            max_problems=max_problems,
        )
        default_metric_name = "accuracy"
    else:
        raise ValueError(f"Unsupported task evaluation type: {task_object.eval_type}")
    metric_resolver = getattr(task_object, "result_metric_name", None)
    metric_name = metric_resolver(num_samples) if callable(metric_resolver) else default_metric_name
    if not isinstance(metric_name, str) or not metric_name.strip():
        raise ValueError(f"{task_name}: result metric name must be non-empty text")
    metric_name = metric_name.strip()
    score = num_passed / total
    if not return_details:
        return score
    num_problems = len(task_object) if max_problems is None else min(len(task_object), max_problems)
    quality_gate_eligible = getattr(task_object, "quality_gate_eligible", True)
    if not isinstance(quality_gate_eligible, bool):
        raise TypeError(f"{task_name}: quality_gate_eligible must be boolean")
    metric_semantics = getattr(task_object, "metric_semantics", "")
    if not isinstance(metric_semantics, str):
        raise TypeError(f"{task_name}: metric_semantics must be text")
    if not metric_semantics:
        metric_semantics = (
            "constrained_choice_accuracy"
            if task_object.eval_type == "categorical"
            else "problem_success_rate"
        )
    return {
        "score": score,
        "metric": metric_name,
        "passed": num_passed,
        "total": total,
        "eval_type": task_object.eval_type,
        "response_mode": effective_mode,
        **({"thinking": thinking_stats} if thinking_stats else {}),
        "random_baseline": task_random_baseline(task_name, task_object, num_problems),
        "quality_gate_eligible": quality_gate_eligible and effective_mode == "direct",
        "metric_semantics": metric_semantics,
        "suite_identity": task_suite_identity(task_object, num_problems),
    }


# -----------------------------------------------------------------------------


def resolve_output_path(path, resolved_checkpoint, response_mode="direct"):
    if path != "auto":
        return path
    base_dir = get_base_dir()
    prefix = "chat_eval_thinking" if response_mode == "thinking" else "chat_eval"
    filename = checkpoint_report_filename(prefix, resolved_checkpoint)
    return os.path.join(base_dir, "chat_eval", filename)


def build_chat_eval_report(
    args,
    meta,
    task_names,
    results,
    chatcore_metric,
    chinese_gate_metric,
    university_gate_metric,
    *,
    device_type,
    manifest_info=None,
    result_details,
    task_problem_limits=None,
):
    metrics = {}
    for task_name, score in results.items():
        metric_name = result_details[task_name]["metric"]
        metrics[f"{task_name}_{metric_name}"] = score
    if chatcore_metric is not None:
        metrics["chatcore_metric"] = chatcore_metric
    if chinese_gate_metric is not None:
        metrics["chinese_gate_metric"] = chinese_gate_metric
    if university_gate_metric is not None:
        metrics["university_gate_metric"] = university_gate_metric

    suite_config = {
        "tasks": list(task_names),
        "max_problems": args.max_problems,
        "eval_profile": args.eval_profile,
        "task_problem_limits": task_problem_limits,
        "task_suites": {
            task_name: result_details[task_name]["suite_identity"] for task_name in task_names
        },
    }
    inference_config = {
        "response_mode": getattr(args, "response_mode", "direct"),
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "num_samples": args.num_samples,
        "top_k": args.top_k,
        "top_p": getattr(args, "top_p", 1.0),
        "repetition_penalty": getattr(args, "repetition_penalty", 1.0),
        "presence_penalty": getattr(args, "presence_penalty", 0.0),
        "frequency_penalty": getattr(args, "frequency_penalty", 0.0),
        "batch_size": args.batch_size,
        "concurrency": 1,
        "max_problems": args.max_problems,
        "stop_condition": "tokenizer_stop_tokens_or_max_new_tokens",
        "include_terminal_tokens": False,
        "seed": args.seed,
        "seed_strategy": "base_seed_plus_problem_index",
    }
    identity = report_identity_fields(
        meta,
        seed=args.seed,
        suite_config=suite_config,
        inference_config=inference_config,
        eval_suite_fingerprint=(
            manifest_info["eval_suite_fingerprint"] if manifest_info is not None else None
        ),
    )
    report = {
        "schema": CHAT_EVAL_SCHEMA,
        **identity,
        "tasks": task_names,
        "config": {
            "response_mode": inference_config["response_mode"],
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "num_samples": args.num_samples,
            "top_k": args.top_k,
            "top_p": getattr(args, "top_p", 1.0),
            "repetition_penalty": getattr(args, "repetition_penalty", 1.0),
            "presence_penalty": getattr(args, "presence_penalty", 0.0),
            "frequency_penalty": getattr(args, "frequency_penalty", 0.0),
            "batch_size": args.batch_size,
            "concurrency": 1,
            "max_problems": args.max_problems,
            "eval_profile": args.eval_profile,
            "chinese_smoke_problems": args.chinese_smoke_problems,
            "include_university_gate": getattr(args, "include_university_gate", False),
            "stop_condition": "tokenizer_stop_tokens_or_max_new_tokens",
            "include_terminal_tokens": False,
            "device_type": device_type,
            "seed": args.seed,
        },
        "metrics": metrics,
        "results": results,
        "result_details": result_details,
    }
    if manifest_info is not None:
        report["manifest"] = manifest_info
    return report


# -----------------------------------------------------------------------------
def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--source",
        type=str,
        required=True,
        choices=["base", "mid", "sft", "dpo", "rl"],
        help="Source of the model: base|mid|sft|dpo|rl",
    )
    parser.add_argument(
        "-a",
        "--task-name",
        type=str,
        required=True,
        help="Task name, a | separated list, or all for the configured benchmark suite.",
    )
    parser.add_argument("-t", "--temperature", type=float, default=0.0)
    parser.add_argument(
        "--response-mode",
        choices=("direct", "thinking"),
        default="direct",
        help="Prefill for generative tasks. Categorical tasks always score direct choices.",
    )
    parser.add_argument("-m", "--max-new-tokens", type=int, default=512)
    parser.add_argument("-n", "--num-samples", type=int, default=1)
    parser.add_argument("-k", "--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument(
        "-b", "--batch-size", type=int, default=8, help="Batch size for categorical evaluation"
    )
    parser.add_argument("-g", "--model-tag", type=str, default=None, help="Model tag to load")
    parser.add_argument(
        "-s", "--step", type=parse_checkpoint_step, default=None, help="Step to load (or 'best')"
    )
    parser.add_argument(
        "-x", "--max-problems", type=int, default=None, help="Max problems to evaluate"
    )
    parser.add_argument(
        "--eval-profile",
        choices=["development", "release"],
        default="development",
        help="development caps default Chinese tasks to a smoke sample; release runs the full Chinese gate",
    )
    parser.add_argument("--chinese-smoke-problems", type=int, default=CHINESE_SMOKE_PROBLEMS)
    parser.add_argument(
        "--include-chinese-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include C-Eval, C-Eval-Hard and CMMLU when no explicit task list is supplied",
    )
    parser.add_argument(
        "--include-university-gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="include university-level gates when no explicit task list is supplied",
    )
    parser.add_argument(
        "--device-type",
        type=str,
        default="",
        choices=["cuda", "cpu", "mps"],
        help="Device type for evaluation: cuda|cpu|mps. empty => autodetect",
    )
    parser.add_argument("--seed", type=int, default=42, help="evaluation sampling seed")
    parser.add_argument(
        "--p0-manifest",
        type=str,
        default="",
        help="verified frozen P0 suite manifest recorded in the output",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Write machine-readable JSON report to this path; use 'auto' for NANOCHAT_BASE_DIR/chat_eval",
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON report")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing JSON report")
    args = parser.parse_args()
    manifest_info = (
        verify_manifest(args.p0_manifest, require_p0_coverage=True) if args.p0_manifest else None
    )

    try:
        validate_chat_eval_request(
            batch_size=args.batch_size,
            num_samples=args.num_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            presence_penalty=args.presence_penalty,
            frequency_penalty=args.frequency_penalty,
            max_problems=args.max_problems,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.chinese_smoke_problems < 1:
        parser.error("--chinese-smoke-problems must be positive")
    task_names, task_problem_limits = resolve_task_plan(
        None if args.task_name == "all" else args.task_name,
        eval_profile=args.eval_profile,
        include_chinese_gate=args.include_chinese_gate,
        include_university_gate=args.include_university_gate,
        max_problems=args.max_problems,
        chinese_smoke_problems=args.chinese_smoke_problems,
    )
    unavailable_tasks = [name for name in task_names if name in UNAVAILABLE_CODE_TASKS]
    if unavailable_tasks:
        parser.error(f"code evaluation unavailable: {', '.join(unavailable_tasks)}")
    unknown_tasks = [name for name in task_names if name not in CHAT_TASKS]
    if unknown_tasks:
        parser.error(f"unknown task name(s): {', '.join(repr(name) for name in unknown_tasks)}")
    if args.p0_manifest:
        if args.response_mode != "direct":
            parser.error("formal manifest-bound evaluation requires --response-mode=direct")
        if UNAVAILABLE_CODE_TASKS.intersection(DEFAULT_CHAT_TASKS):
            parser.error("formal manifest-bound ChatCORE is unavailable without an isolated code-evaluation runner")
        if args.eval_profile != "release":
            parser.error("formal manifest-bound evaluation requires --eval-profile=release")
        if args.num_samples != 1:
            parser.error("formal manifest-bound ChatCORE requires --num-samples=1")
        if args.max_problems is not None:
            parser.error("formal manifest-bound ChatCORE forbids --max-problems")
        if task_names != DEFAULT_CHAT_TASKS:
            parser.error(
                "formal manifest-bound ChatCORE plus Chinese gate requires the exact task order: "
                + "|".join(DEFAULT_CHAT_TASKS)
            )

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, ddp_rank, _, _, device = compute_init(
        device_type, seed=args.seed
    )

    model, tokenizer, meta = load_model(
        args.source,
        device,
        phase="eval",
        model_tag=args.model_tag,
        step=args.step,
        optimize_for_inference=True,
    )
    resolved_checkpoint = resolved_checkpoint_from_meta(meta)
    output_path = (
        resolve_output_path(args.output, resolved_checkpoint, args.response_mode)
        if args.output else None
    )
    if output_path is not None:
        artifact_paths = {"JSON report": output_path}
        if args.p0_manifest:
            artifact_paths["P0 manifest input"] = args.p0_manifest
        ensure_distinct_paths(artifact_paths)
        validate_output_target(output_path, overwrite=args.overwrite)
    engine = Engine(model, tokenizer)

    # Run all the task evaluations sequentially
    results = {}
    result_details = {}
    for task_name in task_names:
        detail = run_chat_eval(
            task_name,
            model,
            tokenizer,
            engine,
            batch_size=args.batch_size,
            num_samples=args.num_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            presence_penalty=args.presence_penalty,
            frequency_penalty=args.frequency_penalty,
            max_problems=task_problem_limits[task_name],
            seed=args.seed,
            return_details=True,
            response_mode=args.response_mode,
        )
        if (
            not isinstance(detail, dict)
            or isinstance(detail.get("score"), bool)
            or not isinstance(detail.get("score"), (int, float))
            or not isinstance(detail.get("metric"), str)
        ):
            raise TypeError(f"{task_name} evaluation did not return score details")
        result_details[task_name] = detail
        results[task_name] = detail["score"]
        print0(f"{task_name} {detail['metric']}: {100 * detail['score']:.2f}%")
        if "thinking" in detail:
            stats = detail["thinking"]
            print0(
                f"{task_name} thinking (per sample) | closed {stats['closed_rate']:.2%} | "
                f"closed with nonempty reasoning {stats['nonempty_reasoning_rate']:.2%} | "
                f"closed without answer {stats['closed_without_answer_rate']:.2%}"
            )

    # calculate the ChatCORE metric if we can (similar to CORE, it's the mean centered accuracy)
    # this way, ChatCORE ranges from 0 (at random baseline) to 1 (peak performance)
    all_tasks_were_evaluated = all(task_name in results for task_name in CHATCORE_TASKS)
    chatcore_metric = None
    if (
        args.response_mode == "direct"
        and all_tasks_were_evaluated
        and args.num_samples == 1
        and args.max_problems is None
    ):
        centered_mean = 0
        for task_name in CHATCORE_TASKS:
            acc = results[task_name]
            baseline_acc = _reported_random_baseline(task_name, result_details)
            centered_acc = (acc - baseline_acc) / (1.0 - baseline_acc)
            centered_mean += centered_acc
        chatcore_metric = centered_mean / len(CHATCORE_TASKS)
        print0(f"ChatCORE metric: {chatcore_metric:.4f}")

    chinese_gate_metric = None
    if (
        args.response_mode == "direct"
        and all(task_name in results for task_name in CHINESE_GATE_TASKS)
        and args.eval_profile == "release"
        and args.num_samples == 1
        and args.max_problems is None
    ):
        centered_mean = 0
        for task_name in CHINESE_GATE_TASKS:
            acc = results[task_name]
            baseline_acc = _reported_random_baseline(task_name, result_details)
            centered_mean += (acc - baseline_acc) / (1.0 - baseline_acc)
        chinese_gate_metric = centered_mean / len(CHINESE_GATE_TASKS)
        print0(f"Chinese gate metric: {chinese_gate_metric:.4f}")

    university_gate_metric = None
    if (
        args.response_mode == "direct"
        and all(task_name in results for task_name in UNIVERSITY_GATE_TASKS)
        and args.eval_profile == "release"
        and args.num_samples == 1
        and args.max_problems is None
        and all(
            result_details[task_name].get("quality_gate_eligible") is True
            for task_name in UNIVERSITY_GATE_TASKS
        )
    ):
        centered_mean = 0
        for task_name in UNIVERSITY_GATE_TASKS:
            acc = results[task_name]
            baseline_acc = _reported_random_baseline(task_name, result_details)
            centered_mean += (acc - baseline_acc) / max(1e-12, 1.0 - baseline_acc)
        university_gate_metric = centered_mean / len(UNIVERSITY_GATE_TASKS)
        print0(f"University gate metric: {university_gate_metric:.4f}")

    if args.output and ddp_rank == 0:
        report = build_chat_eval_report(
            args,
            meta,
            task_names,
            results,
            chatcore_metric,
            chinese_gate_metric,
            university_gate_metric,
            device_type=device_type,
            manifest_info=manifest_info,
            result_details=result_details,
            task_problem_limits=task_problem_limits,
        )
        atomic_write_json(
            output_path,
            report,
            pretty=args.pretty,
            overwrite=args.overwrite,
        )
        print0(f"JSON report written to: {output_path}")

    compute_cleanup()


if __name__ == "__main__":
    main()
