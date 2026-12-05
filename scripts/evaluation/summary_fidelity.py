"""Compare full and compressed history on held-out questions with verifiable answers."""

import argparse
from pathlib import Path

from chat.chat import load_chat_session
from data.sft.records import iter_records
from nanochat.fingerprints import sha256_file
from nanochat.post_training.sft_records import normalize_record
from nanochat.report_artifacts import atomic_write_json, ensure_distinct_paths, validate_output_target
from nanochat.runtime.checkpoint_identity import CHECKPOINT_SHA256_KEY, TOKENIZER_FINGERPRINT_KEY
from nanochat.runtime.checkpoint_manager import parse_checkpoint_step
from scripts.evaluation.dialogue_eval import GREEDY_GENERATION
from tasks.verifiers import DEFAULT_VERIFIER_REGISTRY


def evaluate_case(session, messages, verifier, *, context_limit, summary_tokens, answer_tokens):
    prompt = messages[:-1]
    full = session.render_messages_for_completion_with_budget(
        prompt, max_context_tokens=session.get_model_context_tokens(),
        max_new_tokens=answer_tokens, summary_compression_tokens=0,
    )
    if full.truncated_tokens:
        return {"status": "full_history_exceeds_model_context"}

    compressed = session.render_messages_for_completion_with_budget(
        prompt, max_context_tokens=context_limit,
        max_new_tokens=answer_tokens, summary_compression_tokens=summary_tokens,
    )
    row = {
        "full_prompt_tokens": len(full.tokens),
        "limited_prompt_tokens": len(compressed.tokens),
        "summary_tokens": compressed.summary_tokens,
    }
    if not compressed.summary_tokens:
        status = "summary_unavailable" if compressed.truncated_tokens else "compression_not_needed"
        return {**row, "status": status}

    row["status"] = "scored"
    for name, fit in (("full", full), ("compressed", compressed)):
        response = session.generate_messages_reply(
            prompt, prompt_fit=fit, max_tokens=answer_tokens, **GREEDY_GENERATION,
        )
        row[name] = {"text": response.text, "correct": verifier.verify(prompt[-1]["content"], response.text).correct}
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--source", choices=("base", "sft"), default="sft")
    parser.add_argument("--step", type=parse_checkpoint_step)
    parser.add_argument("--device-type", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--context-limit", type=int, required=True)
    parser.add_argument("--summary-tokens", type=int, default=200)
    parser.add_argument("--answer-tokens", type=int, default=32)
    args = parser.parse_args(argv)
    if args.answer_tokens < 1 or args.summary_tokens < 1 or args.context_limit <= args.answer_tokens:
        parser.error("positive answer and summary budgets are required, and context must exceed the answer budget")
    ensure_distinct_paths({"input": args.input, "output": args.output})
    validate_output_target(args.output)
    input_hash = sha256_file(args.input)
    cases = []
    for location, raw in iter_records(args.input):
        messages = normalize_record(raw, source=location)["messages"]
        if (
            sum(item["role"] == "user" for item in messages) < 2
            or [item["role"] for item in messages[-2:]] != ["user", "assistant"]
        ):
            raise ValueError(f"{location}: expected a multi-turn conversation ending in a question and gold answer")
        verifier = DEFAULT_VERIFIER_REGISTRY.build(raw.get("verifier"), online_safe_only=True)
        if verifier is None or not verifier.verify(messages[-2]["content"], messages[-1]["content"]).correct:
            raise ValueError(f"{location}: provide a verifier that accepts the gold answer")
        cases.append((location, messages, verifier))
    if not cases or input_hash != sha256_file(args.input):
        raise ValueError("evaluation input is empty or changed while reading")

    session, metadata = load_chat_session(args.source, args.model_tag, args.step, args.device_type)
    if args.context_limit >= session.get_model_context_tokens():
        parser.error("--context-limit must be smaller than the checkpoint context")
    rows = [
        {"source": location, **evaluate_case(
            session, messages, verifier, context_limit=args.context_limit,
            summary_tokens=args.summary_tokens, answer_tokens=args.answer_tokens,
        )}
        for location, messages, verifier in cases
    ]
    scored = [row for row in rows if row["status"] == "scored"]
    full_correct = sum(row["full"]["correct"] for row in scored)
    lost = sum(row["full"]["correct"] and not row["compressed"]["correct"] for row in scored)
    atomic_write_json(args.output, {
        "schema": "nanochat.summary_fidelity.v1",
        "input_sha256": input_hash,
        "model_source": args.source, "model_tag": args.model_tag, "step": metadata.get("step"),
        CHECKPOINT_SHA256_KEY: metadata.get(CHECKPOINT_SHA256_KEY),
        TOKENIZER_FINGERPRINT_KEY: metadata.get(TOKENIZER_FINGERPRINT_KEY),
        "context_limit": args.context_limit, "summary_tokens": args.summary_tokens,
        "answer_tokens": args.answer_tokens, "generation": GREEDY_GENERATION,
        "cases": len(rows), "scored_pairs": len(scored), "full_correct": full_correct,
        "compressed_correct": sum(row["compressed"]["correct"] for row in scored),
        "lost_after_compression": lost,
        "loss_rate_on_full_correct": lost / full_correct if full_correct else None,
        "rows": rows,
    }, pretty=True)
    return 0 if scored else 1


if __name__ == "__main__":
    raise SystemExit(main())
