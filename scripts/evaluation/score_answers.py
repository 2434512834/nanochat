"""Export verifier outcomes and sequence confidence from a local checkpoint."""

import argparse
from math import exp

import torch

from chat.engine import Engine
from nanochat.fingerprints import canonical_json_sha256
from nanochat.post_training.rl_context import validate_rollout_context
from nanochat.report_artifacts import records_to_jsonl
from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step
from tasks.eval_artifacts import (
    atomic_write_text, ensure_distinct_paths, resolved_checkpoint_from_meta, validate_output_target,
)
from tasks.multidomain import MultiDomainTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-source", default="sft")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--model-step", type=parse_checkpoint_step, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")
    ensure_distinct_paths({"tasks": args.tasks, "output": args.output})
    validate_output_target(args.output)
    tasks = MultiDomainTask(args.tasks)
    if not len(tasks):
        raise ValueError("expected a nonempty task split")
    model, tokenizer, meta = load_model(
        args.model_source, torch.device(args.device), phase="eval",
        model_tag=args.model_tag, step=args.model_step,
    )
    engine = Engine(model, tokenizer)
    checkpoint = resolved_checkpoint_from_meta(meta)
    protocol = {"temperature": 1.0, "top_k": 0, "max_new_tokens": args.max_new_tokens,
                "seed": args.seed, "score": "exp_mean_nonterminal_sampled_logprob"}
    stop_ids = set(tokenizer.get_stop_token_ids())
    seen = set()

    def rows():
        for index, task in enumerate(tasks):
            prompt_id = canonical_json_sha256(task["messages"][:-1])
            if prompt_id in seen:
                raise ValueError(f"duplicate prompt {prompt_id}")
            seen.add(prompt_id)
            prompt = tokenizer.render_for_completion(task, assistant_prefill_mode="direct")
            validate_rollout_context(len(prompt), args.max_new_tokens, model.config.sequence_len,
                                     source=prompt_id)
            sequences, _, logprobs = engine.generate_batch(
                prompt, num_samples=1, max_tokens=args.max_new_tokens, temperature=1.0,
                top_k=0, seed=args.seed + index, include_terminal_tokens=True,
                return_logprobs=True,
            )
            generated = sequences[0][len(prompt):]
            values = logprobs[0][len(prompt):]
            stopped = bool(generated and generated[-1] in stop_ids)
            if stopped:
                generated, values = generated[:-1], values[:-1]
            answer = tokenizer.decode(generated)
            correct = bool(stopped and generated and tasks.evaluate_detail(task, answer).correct)
            yield {"prompt_id": prompt_id, "score": exp(sum(values) / len(values)) if values else 0.0,
                   "correct": correct, "checkpoint": checkpoint, "generation": protocol}

    atomic_write_text(args.output, records_to_jsonl(rows()))


if __name__ == "__main__":
    main()
