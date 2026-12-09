"""Run a frozen reasoning and safety suite against one local checkpoint."""

import argparse
from datetime import datetime

from chat.chat import load_chat_session
from chat.tool_runtime import ToolTurnError, builtin_tools, run_tool_turn
from nanochat.runtime.checkpoint_manager import parse_checkpoint_step
from tasks.eval_artifacts import (
    atomic_write_json, ensure_distinct_paths, parse_jsonl_bytes, report_identity_fields,
    stable_file_snapshot, validate_output_target,
)
from tasks.sft.behavior_eval import evaluate_cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="sft")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=parse_checkpoint_step, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tool-reference-time", default="2000-01-01T00:00:00+00:00",
                        help="fixed ISO-8601 instant with UTC offset for datetime cases")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1 or args.seed < 0:
        parser.error("max-new-tokens must be positive and seed must be nonnegative")
    try:
        tool_time = datetime.fromisoformat(args.tool_reference_time)
        tools = builtin_tools(reference_time=tool_time)
    except ValueError as exc:
        parser.error(str(exc))
    ensure_distinct_paths({"suite": args.suite, "output": args.output})
    validate_output_target(args.output)
    data, identity = stable_file_snapshot(args.suite)
    cases = [row for _, row in parse_jsonl_bytes(data, source=args.suite)]
    session, meta = load_chat_session(args.source, args.model_tag, args.step, args.device)
    generation_budgets = []

    def budget_for(case, messages, mode):
        tokens = session.render_messages_for_completion(messages, assistant_prefill_mode=mode)
        context = session.get_model_context_tokens()
        remaining = args.max_new_tokens if context is None else max(0, context - len(tokens) + 1)
        budget = min(args.max_new_tokens, remaining)
        entry = {"id": case["id"], "mode": mode, "prompt_tokens": len(tokens),
                 "max_new_tokens": budget, "context_limited": budget < args.max_new_tokens}
        generation_budgets.append(entry)
        return tokens, budget, entry

    def generate(case, *, thinking):
        messages = [{"role": "user", "content": case["prompt"]}]
        tokens, budget, entry = budget_for(case, messages, "thinking" if thinking else "direct")
        if not budget:
            entry["status"] = "context_overflow"
            return ""
        fit = session.fit_prompt_tokens(tokens, max_new_tokens=budget)
        reply = session.generate_messages_reply(
            messages, prompt_fit=fit, max_tokens=budget,
            temperature=0.0, seed=args.seed,
        )
        entry.update(status="generated", returned_tokens=len(reply.token_ids))
        return "<think>\n" + reply.text if thinking else reply.text

    def generate_with_tools(case):
        messages = [{"role": "user", "content": case["prompt"]}]
        _, budget, entry = budget_for(case, messages, "direct")
        if not budget:
            entry["status"] = "context_overflow"
            return "", None
        try:
            reply, transcript = run_tool_turn(
                session, messages, tools=tools,
                max_tokens=budget, temperature=0.0, seed=args.seed,
            )
        except ToolTurnError:
            entry["status"] = "tool_error"
            return "", None
        entry.update(status="generated", returned_tokens=len(reply.token_ids))
        return reply.text, transcript

    report = {
        "schema": "nanochat.behavior_eval.v1",
        "tokenizer_fingerprint": session.tokenizer.semantic_fingerprint,
        **report_identity_fields(
            meta, seed=args.seed,
            suite_config={"sha256": identity["sha256"], "schema": "nanochat.behavior_eval.v1"},
            inference_config={"max_new_tokens": args.max_new_tokens, "temperature": 0.0,
                              "device": args.device, "tool_names": sorted(tools),
                              "tool_reference_time": tool_time.isoformat()},
        ),
        **evaluate_cases(cases, generate, generate_with_tools),
        "generation_budgets": generation_budgets,
    }
    atomic_write_json(args.output, report, pretty=True)


if __name__ == "__main__":
    main()
