"""Policy evaluation for reinforcement learning."""

from itertools import pairwise

import torch
import torch.distributed as dist

from nanochat.post_training.reasoning import (
    decode_rollout_completion,
    extract_final_answer,
    parse_reasoning_trace,
)


def _run_task_eval(
    task,
    tokenizer,
    engine,
    *,
    args,
    ddp_rank,
    ddp_world_size,
    render_rollout_prompt,
    stable_seed,
    max_examples,
    num_samples,
    max_completion_tokens,
    temperature,
    top_k,
):
    """
    Evaluates an answer-verifiable task and yields per-problem outcomes.
    In a distributed setting, all ranks cooperate but this function will NOT
    do the reduction across ranks. This is the responsibility of the caller.
    Because the evaluation can take a while, this function will yield records one by one.
    """
    max_examples = min(max_examples, len(task)) if max_examples is not None else len(task)
    terminal_token_ids = set(tokenizer.get_stop_token_ids())
    for idx in range(ddp_rank, max_examples, ddp_world_size):
        conversation = task[idx]
        tokens = render_rollout_prompt(conversation)
        prefix_length = len(tokens)
        # Generate k samples using batched generation inside the Engine
        generated_token_sequences = []
        remaining_samples = num_samples
        sampling_step = 0
        while remaining_samples > 0:
            current_batch_size = min(args.device_batch_size, remaining_samples)
            seed = stable_seed(
                args.seed,
                "eval",
                idx,
                sampling_step,
                ddp_rank,
                args.device_batch_size,
                current_batch_size,
            )
            generation_kwargs = {
                "num_samples": current_batch_size,
                "max_tokens": max_completion_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "seed": seed,
            }
            generated_token_sequences_batch, _ = engine.generate_batch(
                tokens,
                **generation_kwargs,
            )
            if len(generated_token_sequences_batch) != current_batch_size:
                raise RuntimeError(
                    f"RL evaluation prompt {idx} returned {len(generated_token_sequences_batch)} "
                    f"candidates, expected {current_batch_size}"
                )
            generated_token_sequences.extend(generated_token_sequences_batch)
            remaining_samples -= current_batch_size
            sampling_step += 1
        # Check each sample for correctness
        outcomes = []
        stopped = tokens_generated = bigrams = repetitions = 0
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = decode_rollout_completion(
                tokenizer, generated_tokens,
                reasoning_mode=args.reasoning_mode, terminal_token_ids=terminal_token_ids,
            )
            detail = (
                task.evaluate_detail(conversation, generated_text)
                if hasattr(task, "evaluate_detail")
                else None
            )
            scored_text = (
                extract_final_answer(generated_text) if args.reasoning_mode else generated_text
            )
            is_correct = (
                detail.correct if detail is not None else task.evaluate(conversation, scored_text)
            )
            normal_stop = bool(generated_tokens and generated_tokens[-1] in terminal_token_ids)
            response_tokens = generated_tokens[:-1] if normal_stop else generated_tokens
            bigram_count = max(0, len(response_tokens) - 1)
            stopped += normal_stop
            tokens_generated += len(response_tokens)
            bigrams += bigram_count
            repetitions += bigram_count - len(set(pairwise(response_tokens)))
            outcome = {"is_correct": is_correct}
            if detail is not None:
                outcome["process_score"] = detail.process_score
                outcome["domain"] = detail.domain
            if args.reasoning_mode:
                trace = parse_reasoning_trace(generated_text)
                outcome.update(
                    {
                        "format_valid": trace.valid,
                        "thinking_chars": len(trace.thinking),
                    }
                )
            outcomes.append(outcome)
        # A bit bloated because I wanted to do more complex logging at one point.
        record = {
            "idx": idx,
            "outcomes": outcomes,
            "response_counts": (len(outcomes), stopped, tokens_generated, bigrams, repetitions),
        }
        yield record


def evaluate_policy(
    model,
    val_task,
    tokenizer,
    engine,
    *,
    args,
    device,
    ddp,
    ddp_rank,
    ddp_world_size,
    render_rollout_prompt,
    stable_seed,
    evaluation_generation_sampling_contract,
):
    """Evaluate the current RL policy and reduce metrics across ranks."""
    model.eval()
    passk = torch.zeros(args.eval_num_samples, device=device)
    records = list(
        _run_task_eval(
            val_task,
            tokenizer,
            engine,
            args=args,
            ddp_rank=ddp_rank,
            ddp_world_size=ddp_world_size,
            render_rollout_prompt=render_rollout_prompt,
            stable_seed=stable_seed,
            num_samples=args.eval_num_samples,
            max_examples=args.eval_examples,
            max_completion_tokens=args.max_new_tokens,
            temperature=args.eval_temperature,
            top_k=args.eval_top_k,
        )
    )
    for k in range(1, args.eval_num_samples + 1):
        passk[k - 1] = sum(
            any(outcome["is_correct"] for outcome in record["outcomes"][:k]) for record in records
        )
    num_records = torch.tensor(len(records), dtype=torch.long, device=device)
    response_totals = [
        sum(record["response_counts"][index] for record in records)
        for index in range(5)
    ]
    response_counts = torch.tensor(
        response_totals,
        dtype=torch.long,
        device=device,
    )
    format_valid = torch.tensor(
        sum(
            outcome.get("format_valid", False)
            for record in records
            for outcome in record["outcomes"]
        ),
        dtype=torch.long,
        device=device,
    )
    format_total = torch.tensor(
        sum(len(record["outcomes"]) for record in records) if args.reasoning_mode else 0,
        dtype=torch.long,
        device=device,
    )
    thinking_chars = torch.tensor(
        sum(
            outcome.get("thinking_chars", 0)
            for record in records
            for outcome in record["outcomes"]
        ),
        dtype=torch.long,
        device=device,
    )
    if ddp:
        dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
        dist.all_reduce(passk, op=dist.ReduceOp.SUM)
        dist.all_reduce(format_valid, op=dist.ReduceOp.SUM)
        dist.all_reduce(format_total, op=dist.ReduceOp.SUM)
        dist.all_reduce(thinking_chars, op=dist.ReduceOp.SUM)
        dist.all_reduce(response_counts, op=dist.ReduceOp.SUM)
    if num_records.item() == 0:
        return None

    passk = passk / num_records.item()
    metrics = {
        **{f"pass@{k}": passk[k - 1].item() for k in range(1, args.eval_num_samples + 1)},
        "eval_records": num_records.item(),
        "evaluation_sampling_contract": evaluation_generation_sampling_contract,
    }
    responses, stops, tokens, bigrams, repeats = response_counts.tolist()
    if responses:
        metrics.update(
            eval_responses=responses,
            normal_stop_rate=stops / responses,
            average_response_tokens=tokens / responses,
            response_token_bigram_repetition_rate=repeats / bigrams if bigrams else None,
        )
    if args.reasoning_mode and format_total.item() > 0:
        metrics.update(
            reasoning_format_rate=format_valid.item() / format_total.item(),
            reasoning_mean_thinking_chars=thinking_chars.item() / format_total.item(),
        )
    return metrics
