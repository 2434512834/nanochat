"""Compare single sampling and Self-Consistency on the local GSM8K test split."""

import argparse
import json
from collections import Counter
from time import perf_counter

from chat.chat import load_chat_session
from chat.self_consistency import (
    DEFAULT_MIN_AGREEMENT,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    extract_answer_for_vote,
    validate_self_consistency,
)
from nanochat.report_artifacts import atomic_write_json
from nanochat.runtime.checkpoint_manager import (
    RESOLVED_CHECKPOINT_KEY,
    TOKENIZER_FINGERPRINT_KEY,
    parse_checkpoint_step,
)
from tasks.chat_eval import task_suite_identity
from tasks.gsm8k import GSM8K


def compare_sampling(session, task, *, limit, num_samples, min_agreement, max_tokens, temperature, seed):
    problem_count = min(len(task), limit) if limit is not None else len(task)
    if problem_count < 1:
        raise ValueError("evaluation must include at least one test problem")
    totals = {"single_sample": Counter(), "self_consistency": Counter()}
    for index in range(problem_count):
        problem = task[index]
        messages = [*problem["messages"][:-1]]
        messages[-1] = {
            **messages[-1],
            "content": messages[-1]["content"] + "\nPut your final answer in <answer>...</answer>.",
        }
        prompt_fit = session.render_messages_for_completion_with_budget(
            messages, max_new_tokens=max_tokens, summary_compression_tokens=0,
        )
        settings = dict(max_tokens=max_tokens, temperature=temperature, seed=seed + index, prompt_fit=prompt_fit)
        modes = tuple(totals)
        # Alternate order to avoid giving the same mode every cold start.
        for mode in modes if index % 2 == 0 else reversed(modes):
            started = perf_counter()
            if mode == "single_sample":
                reply = session.generate_messages_reply(messages, **settings)
                # The existing single-reply path appends a synthetic terminator on truncation.
                completion_tokens = min(len(reply.token_ids), max_tokens)
                answer, _ = extract_answer_for_vote(reply.text if len(reply.token_ids) <= max_tokens else None)
            else:
                reply = session.generate_messages_self_consistent_reply(
                    messages, num_samples=num_samples, min_agreement=min_agreement, **settings,
                )
                answer = reply.self_consistency.answer
                completion_tokens = reply.completion_tokens
                totals[mode]["agreement"] += reply.self_consistency.agreement_rate
                totals[mode]["consensus"] += reply.self_consistency.consensus
            totals[mode]["seconds"] += perf_counter() - started
            totals[mode]["completion_tokens"] += completion_tokens
            if answer is not None:
                totals[mode]["valid"] += 1
                totals[mode]["correct"] += task.evaluate(problem, answer)
    return {
        "suite_identity": task_suite_identity(task, problem_count),
        "settings": dict(num_samples=num_samples, min_agreement=min_agreement, max_tokens=max_tokens,
                         temperature=temperature, seed=seed),
        "metrics": {
            mode: {
                "correct": counts["correct"],
                "valid": counts["valid"],
                "answer_accuracy": counts["correct"] / problem_count,
                "valid_response_rate": counts["valid"] / problem_count,
                "mean_completion_tokens": counts["completion_tokens"] / problem_count,
                "mean_generation_seconds": counts["seconds"] / problem_count,
                "mean_agreement_rate": counts["agreement"] / problem_count if mode == "self_consistency" else None,
                "consensus_rate": counts["consensus"] / problem_count if mode == "self_consistency" else None,
            }
            for mode, counts in totals.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("base", "mid", "sft", "dpo", "rl"), default="sft")
    parser.add_argument("--model-tag")
    parser.add_argument("--step", type=parse_checkpoint_step)
    parser.add_argument("--device-type", choices=("cpu", "cuda"), default="")
    parser.add_argument("--limit", type=int, help="evaluate a deterministic subset of the test split")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--min-agreement", type=float, default=DEFAULT_MIN_AGREEMENT)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output")
    args = parser.parse_args()
    try:
        validate_self_consistency(args.num_samples, args.min_agreement, args.temperature)
        if args.max_tokens < 1 or (args.limit is not None and args.limit < 1) or args.seed < 0:
            raise ValueError("max-tokens and limit must be positive, and seed must be non-negative")
    except ValueError as exc:
        parser.error(str(exc))
    task = GSM8K(split="test")
    session, metadata = load_chat_session(args.source, args.model_tag, args.step, args.device_type)
    result = compare_sampling(
        session, task, limit=args.limit, num_samples=args.num_samples, min_agreement=args.min_agreement,
        max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed,
    )
    result.update(
        dataset="openai/gsm8k:main:test",
        checkpoint=metadata.get(RESOLVED_CHECKPOINT_KEY),
        tokenizer_fingerprint=metadata.get(TOKENIZER_FINGERPRINT_KEY),
        device=str(session.engine.model.get_device()),
    )
    if args.output:
        atomic_write_json(args.output, result, pretty=True)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
