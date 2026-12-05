"""Generate assistant turns using reference or model-generated dialogue history."""

import argparse
import re
from collections import Counter
from itertools import islice
from pathlib import Path
from unicodedata import normalize

import torch

from chat.engine import Engine
from data.sft.records import iter_records
from scripts.evaluation.generation_metrics import GenerationMetrics
from nanochat.data_loaders.disk_rows import DiskRows
from nanochat.post_training.sft_records import normalize_record
from nanochat.report_artifacts import (
    atomic_write_json_with_rows,
    ensure_distinct_paths,
    validate_output_target,
)
from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step

GREEDY_GENERATION = {"temperature": 0, "top_k": 1, "seed": 42}
GENERATION_PROFILES = {
    "greedy": GREEDY_GENERATION,
    "sampling": {"temperature": 0.7, "top_k": 50, "top_p": 0.9, "seed": 42},
}
ASSISTANT_PREFILL_MODE = "direct"
# Require three consecutive copies with at least four characters per copy.
REPEATED_PHRASE = re.compile(r"(\S.{2,30}?\S)(?:\s*\1){2}")


def count_turn_outcomes(counts: Counter, turn: dict) -> None:
    """Count observable outcomes, including skipped turns in the coverage denominator."""
    counts[turn.get("finish_reason", turn["status"])] += 1
    for flag in ("empty_reply", "repeated_reply", "repeated_phrase"):
        if turn.get(flag):
            counts[flag] += 1


def generate_dialogue(
    engine,
    tokenizer,
    messages,
    *,
    context_limit,
    max_new_tokens,
    history,
    require_full_budget=False,
    generation_profile="greedy",
):
    """Yield one result per reference assistant turn, with explicit skip reasons."""
    preceding = []
    previous_replies = set()
    stop_tokens = tokenizer.get_stop_token_ids()
    eos_token = tokenizer.get_eos_token_id()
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
        capacity = context_limit - len(prompt)
        if capacity < (max_new_tokens if require_full_budget else 1):
            yield {**row, "status": "context_limit"}
            blocked = history == "generated"
            preceding.append(message)
            continue

        budget = min(capacity, max_new_tokens)
        sequences, _ = engine.generate_batch(
            prompt,
            max_tokens=budget,
            include_terminal_tokens=True,
            **GENERATION_PROFILES[generation_profile],
        )
        completion = sequences[0][len(prompt) :]
        terminal_token = completion[-1] if completion and completion[-1] in stop_tokens else None
        stopped = terminal_token is not None
        if stopped:
            completion = completion[:-1]
            finish_reason = "eos" if terminal_token == eos_token else "stop_token"
        elif len(completion) == budget:
            finish_reason = "context_truncated" if capacity < max_new_tokens else "max_new_tokens"
        else:
            finish_reason = "unexpected_end"
        generation = tokenizer.decode(completion)
        normalized = normalize("NFC", generation.strip())
        repeated_phrase = REPEATED_PHRASE.search(normalized)
        yield {
            **row,
            "status": "generated",
            "generated_tokens": len(completion),
            "generation": generation,
            "context": list(preceding),
            "stopped": stopped,
            "finish_reason": finish_reason,
            "terminal_token_id": terminal_token,
            "empty_reply": not normalized,
            "repeated_phrase": repeated_phrase.group(1) if repeated_phrase else None,
            "repeated_reply": len(normalized) >= 8 and normalized in previous_replies,
            "exact_match": normalized == normalize("NFC", message["content"].strip()),
        }
        if len(normalized) >= 8:
            previous_replies.add(normalized)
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
    parser.add_argument("--generation-profile", choices=GENERATION_PROFILES, default="greedy")
    args = parser.parse_args(argv)
    if args.max_conversations < 1 or args.max_new_tokens < 1:
        parser.error("evaluation limits must be positive")
    ensure_distinct_paths({"input": args.input, "output": args.output})
    validate_output_target(args.output)

    model, tokenizer, metadata = load_model(
        args.source,
        torch.device(args.device_type),
        phase="eval",
        model_tag=args.model_tag,
        step=args.step,
    )
    engine = Engine(model, tokenizer)
    turns = DiskRows()
    generated = 0
    outcomes = Counter()
    metrics = GenerationMetrics()
    for location, raw in islice(iter_records(args.input), args.max_conversations):
        messages = normalize_record(raw, source=location)["messages"]
        for turn in generate_dialogue(
            engine,
            tokenizer,
            messages,
            context_limit=model.config.sequence_len,
            max_new_tokens=args.max_new_tokens,
            history=args.history,
            generation_profile=args.generation_profile,
        ):
            generated += turn["status"] == "generated"
            count_turn_outcomes(outcomes, turn)
            metrics.add(turn)
            turns.append({"source": location, **turn})
    turns.freeze()
    atomic_write_json_with_rows(
        args.output,
        {
            "schema": "nanochat.dialogue_generation_review.v1",
            "history": args.history,
            "model_source": args.source,
            "model_tag": args.model_tag,
            "checkpoint_step": metadata.get("step"),
            "generation": {
                **GENERATION_PROFILES[args.generation_profile],
                "max_new_tokens": args.max_new_tokens,
                "assistant_prefill_mode": ASSISTANT_PREFILL_MODE,
            },
            "generated_turns": generated,
            "skipped_turns": len(turns) - generated,
            "turn_outcomes": dict(outcomes),
            "generation_metrics": metrics.report(),
        },
        "turns",
        turns,
    )
    print(f"Generated {generated} held-out turns; report: {args.output}")
    return 0 if generated else 1


if __name__ == "__main__":
    raise SystemExit(main())
