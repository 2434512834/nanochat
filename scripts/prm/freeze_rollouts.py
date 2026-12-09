"""Capture paired prompt-protocol rollouts on a fixed verifier task split."""

import argparse
import json
from itertools import islice
from pathlib import Path

import torch

from chat.engine import Engine
from nanochat.post_training.reasoning import (
    decode_rollout_completion,
    extract_final_answer,
    rollout_assistant_prefill_mode,
    with_reasoning_instruction,
)
from nanochat.post_training.rl_context import validate_rollout_context
from nanochat.runtime.checkpoint_manager import load_model
from scripts.prm.rollout_audit import audit_rollouts
from tasks.multidomain import MultiDomainTask


def capture(task, model, tokenizer, args, *, process_steps, add_reasoning_instruction=True):
    engine = Engine(model, tokenizer)
    terminal = set(tokenizer.get_stop_token_ids())
    prefill_mode = rollout_assistant_prefill_mode(add_reasoning_instruction)
    for index, original in enumerate(islice(task, args.examples)):
        conversation = (
            with_reasoning_instruction(original, process_steps=process_steps)
            if add_reasoning_instruction else original
        )
        tokens = tokenizer.render_for_completion(conversation, assistant_prefill_mode=prefill_mode)
        validate_rollout_context(
            len(tokens),
            args.max_new_tokens,
            model.config.sequence_len,
            source=f"PRM probe[{index}]",
        )
        sequences, _ = engine.generate_batch(
            tokens,
            num_samples=args.samples,
            max_tokens=args.max_new_tokens,
            temperature=1.0,
            top_k=0,
            seed=args.seed + index,
            include_terminal_tokens=True,
        )
        candidates = []
        for sequence in sequences:
            generated = sequence[len(tokens) :]
            stopped = bool(generated and generated[-1] in terminal)
            completion = decode_rollout_completion(
                tokenizer, generated, reasoning_mode=add_reasoning_instruction,
                terminal_token_ids=terminal,
            )
            detail = task.evaluate_detail(original, completion)
            candidates.append(
                {
                    "completion": completion,
                    "generation_truncated": not stopped and len(generated) >= args.max_new_tokens,
                    "answer": extract_final_answer(completion),
                    "correct": detail.correct,
                    "verifier_reward": float(detail.correct),
                }
            )
        yield {"conversation": {"messages": conversation["messages"]}, "candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-source", choices=["base", "mid", "sft", "dpo", "rl"], default="sft"
    )
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--model-step", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--examples", type=int, default=32)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()
    if min(args.examples, args.samples, args.max_new_tokens) < 1:
        parser.error("examples, samples and max-new-tokens must be positive")
    for name in ("baseline.jsonl", "tagged.jsonl"):
        if (args.output_dir / name).exists():
            parser.error(f"output already exists: {args.output_dir / name}")
    task = MultiDomainTask(args.tasks)
    model, tokenizer, _ = load_model(
        args.model_source,
        torch.device(args.device),
        phase="eval",
        model_tag=args.model_tag,
        step=args.model_step,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, process_steps in (("baseline", False), ("tagged", True)):
        groups = list(capture(task, model, tokenizer, args, process_steps=process_steps))
        report = audit_rollouts(groups)
        with (args.output_dir / f"{name}.jsonl").open("x", encoding="utf-8") as output:
            for group in groups:
                output.write(json.dumps(group, ensure_ascii=False) + "\n")
        print(json.dumps({"protocol": name, **report}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
