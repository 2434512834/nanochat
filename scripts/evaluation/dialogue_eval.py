"""Generate assistant turns using reference or model-generated dialogue history."""

import argparse
from itertools import islice
from pathlib import Path
from unicodedata import normalize

import torch

from chat.engine import Engine
from data.sft.records import iter_records
from nanochat.fingerprints import canonical_json_sha256
from nanochat.post_training.sft_records import normalize_record
from nanochat.report_artifacts import (
    atomic_write_json,
    ensure_distinct_paths,
    validate_output_target,
)
from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step
from tasks import eval_artifacts
from tasks.eval_artifacts import report_identity_fields

GREEDY_GENERATION = {"temperature": 0, "top_k": 1, "seed": 42}
ASSISTANT_PREFILL_MODE = "direct"


def generate_dialogue(
    engine,
    tokenizer,
    messages,
    *,
    context_limit,
    max_new_tokens,
    history,
    require_full_budget=False,
):
    """Yield one result per reference assistant turn, with explicit skip reasons."""
    preceding = []
    blocked = False
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            preceding.append(message)
            continue

        row = {"message_index": index, "reference": message["content"]}
        if blocked:
            yield {**row, "status": "history_unavailable"}
            continue

        prompt = tokenizer.render_for_completion(
            {"messages": preceding},
            assistant_prefill_mode=ASSISTANT_PREFILL_MODE,
        )
        row["prompt_tokens"] = len(prompt)
        # The last sampled token is returned from logits and takes no KV slot.
        capacity = context_limit - len(prompt) + 1
        if capacity < (max_new_tokens if require_full_budget else 1):
            yield {**row, "status": "context_limit"}
            blocked = history == "generated"
            preceding.append(message)
            continue

        sequences, _ = engine.generate_batch(
            prompt,
            max_tokens=min(capacity, max_new_tokens),
            include_terminal_tokens=True,
            **GREEDY_GENERATION,
        )
        completion = sequences[0][len(prompt) :]
        stopped = bool(completion and completion[-1] in tokenizer.get_stop_token_ids())
        if stopped:
            completion = completion[:-1]
        generation = tokenizer.decode(completion)
        yield {
            **row,
            "status": "generated",
            "generated_tokens": len(completion),
            "generation": generation,
            "stopped": stopped,
            "finish_reason": (
                "stop_token" if stopped else
                "context_truncated" if capacity < max_new_tokens else
                "max_new_tokens"
            ),
            "exact_match": normalize("NFC", generation.strip())
            == normalize("NFC", message["content"].strip()),
        }
        preceding.append(
            {"role": "assistant", "content": generation} if history == "generated" else message
        )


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
    parser.add_argument("--history", choices=("reference", "generated"), default="reference")
    args = parser.parse_args(argv)
    if args.max_conversations < 1 or args.max_new_tokens < 1:
        parser.error("evaluation limits must be positive")
    ensure_distinct_paths({"input": args.input, "output": args.output})
    if args.input.is_dir() and args.output.resolve().is_relative_to(args.input.resolve()):
        parser.error("output must be outside the input directory")
    validate_output_target(args.output)

    model, tokenizer, metadata = load_model(
        args.source,
        torch.device(args.device_type),
        phase="eval",
        model_tag=args.model_tag,
        step=args.step,
    )
    engine = Engine(model, tokenizer)
    turns = []
    inputs = []
    for location, raw in islice(iter_records(args.input), args.max_conversations):
        messages = normalize_record(raw, source=location)["messages"]
        inputs.append(messages)
        turns.extend(
            {"source": location, **turn}
            for turn in generate_dialogue(
                engine,
                tokenizer,
                messages,
                context_limit=model.config.sequence_len,
                max_new_tokens=args.max_new_tokens,
                history=args.history,
            )
        )
    generated = sum(turn["status"] == "generated" for turn in turns)
    atomic_write_json(
        args.output,
        {
            "schema": "nanochat.dialogue_generation_review.v2",
            **report_identity_fields(
                metadata,
                seed=GREEDY_GENERATION["seed"],
                eval_code_files=(__file__, eval_artifacts.__file__),
                suite_config={
                    "input_fingerprint": canonical_json_sha256(inputs),
                    "conversations": len(inputs),
                    "history": args.history,
                },
                inference_config={
                    **GREEDY_GENERATION,
                    "max_new_tokens": args.max_new_tokens,
                    "context_limit": model.config.sequence_len,
                    "assistant_prefill_mode": ASSISTANT_PREFILL_MODE,
                },
            ),
            "history": args.history,
            "model_source": args.source,
            "model_tag": args.model_tag,
            "checkpoint_step": metadata.get("step"),
            "generated_turns": generated,
            "skipped_turns": len(turns) - generated,
            "turns": turns,
        },
        pretty=True,
    )
    print(f"Generated {generated} held-out turns; report: {args.output}")
    return 0 if generated else 1


if __name__ == "__main__":
    raise SystemExit(main())
