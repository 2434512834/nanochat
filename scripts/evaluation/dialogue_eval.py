"""Generate held-out assistant turns using the real preceding dialogue history."""

import argparse
from itertools import islice
from pathlib import Path

import torch

from chat.engine import Engine
from nanochat.report_artifacts import (
    atomic_write_json,
    ensure_distinct_paths,
    validate_output_target,
)
from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step
from data.sft.records import iter_records, normalize_record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=("base", "sft"), default="sft")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=parse_checkpoint_step)
    parser.add_argument("--device-type", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--max-conversations", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args(argv)
    if args.max_conversations < 1 or args.max_new_tokens < 1:
        parser.error("evaluation limits must be positive")
    ensure_distinct_paths({"input": args.input, "output": args.output})
    validate_output_target(args.output)

    model, tokenizer, metadata = load_model(
        args.source, torch.device(args.device_type), phase="eval",
        model_tag=args.model_tag, step=args.step,
    )
    engine = Engine(model, tokenizer)
    turns = []
    for location, raw in islice(iter_records(args.input), args.max_conversations):
        messages = normalize_record(raw, source=location)["messages"]
        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prompt = tokenizer.render_for_completion({"messages": messages[:index]})
            capacity = model.config.sequence_len - len(prompt)
            row = {"source": location, "message_index": index, "prompt_tokens": len(prompt)}
            if capacity <= 0:
                turns.append({**row, "status": "context_limit"})
                continue
            generated, _ = engine.generate_batch(
                prompt, temperature=0, top_k=1, max_tokens=min(capacity, args.max_new_tokens)
            )
            completion = generated[0][len(prompt):]
            turns.append({
                **row, "status": "generated", "generated_tokens": len(completion),
                "generation": tokenizer.decode(completion), "reference": message["content"],
            })
    generated = sum(turn["status"] == "generated" for turn in turns)
    atomic_write_json(args.output, {
        "schema": "nanochat.dialogue_generation_review.v1",
        "history": "reference",
        "model_source": args.source,
        "model_tag": args.model_tag,
        "checkpoint_step": metadata.get("step"),
        "generated_turns": generated,
        "skipped_turns": len(turns) - generated,
        "turns": turns,
    }, pretty=True)
    print(f"Generated {generated} held-out turns; report: {args.output}")
    return 0 if generated else 1


if __name__ == "__main__":
    raise SystemExit(main())
