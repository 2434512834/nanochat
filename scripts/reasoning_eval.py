"""Measure free generation on a pinned reasoning corpus dev or test split."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from data.reasoning_corpus import load_manifest, load_split
from nanochat.assistant_response import AssistantResponseParser
from nanochat.chat_protocol import chat_protocol_record
from nanochat.checkpoint_manager import load_model, tokenizer_sha256
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init, get_dist_info, resolve_precision_policy
from nanochat.context_policy import resolve_context_policy
from nanochat.engine import Engine
from nanochat.fixed_eval import fingerprint_protocol, sha256_file
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.generation_config import (
    FIXED_EVAL_GENERATION_DEFAULTS, add_generation_arguments, resolve_generation_config,
)
from nanochat.reasoning.verifier import VERIFIER_VERSION, score_completion
from nanochat.run_identity import _write_json_atomic


def _ordered_groups(cases):
    groups = {}
    seen = set()
    for case in cases:
        sample_id = case["sample_id"]
        if sample_id in seen:
            raise ValueError(f"Repeated sample ID: {sample_id!r}")
        seen.add(sample_id)
        episode_id = case.get("episode_id")
        if (episode_id is None) != ("turn_index" not in case):
            raise ValueError(f"Incomplete episode identity: {sample_id!r}")
        groups.setdefault(("episode", episode_id) if episode_id is not None else ("single", sample_id), []).append(case)
    for (kind, identifier), group in groups.items():
        if kind == "episode":
            if any(type(case.get("turn_index")) is not int for case in group):
                raise ValueError(f"Invalid turn indexes: {identifier!r}")
            group.sort(key=lambda case: case["turn_index"])
            if ([case["turn_index"] for case in group] != list(range(len(group)))
                    or len({case["group_id"] for case in group}) != 1):
                raise ValueError(f"Invalid reasoning episode: {identifier!r}")
    return list(groups.values())


def _failed_prediction(case, reason):
    process = "unverifiable" if case["output_mode"] == "steps" else "not_applicable"
    return {"format_valid": False, "final_answer_correct": False, "process_status": process,
            "dependency_status": process, "verification_status": "not_applicable", "first_error_step": None,
            "reason_code": reason, "finish_reason": reason, "complete_success": False, "content": "",
            "output_tokens": 0, "sampled_tokens": 0, "forced_tool_tokens": 0, "step_count": 0,
            "truncated": False, "repeated_3gram_ratio": 0.0}


def _score_response(case, response):
    grade = score_completion(case, response.visible_content)
    parsed_ok = grade["format_valid"] and response.format_valid
    terminated = response.finish_reason == "eos"
    answer_correct = parsed_ok and terminated and grade["final_answer_correct"]
    if not parsed_ok and case["output_mode"] == "steps":
        grade.update(process_status="unverifiable", dependency_status="unverifiable")
    process_ok = (case["output_mode"] != "steps" or (
        grade["process_status"] == "correct" and grade["dependency_status"] == "correct"
        and grade["verification_status"] in ("correct", "not_applicable")))
    tool_ok = all(event.status not in ("incomplete", "budget_exceeded") for event in response.tool_results)
    reason = response.reason_code or grade["reason_code"]
    if not terminated:
        reason = response.finish_reason
    elif not tool_ok:
        reason = "tool_incomplete"
    content_ids = response.content_token_ids
    grams = list(zip(content_ids, content_ids[1:], content_ids[2:]))
    output_tokens = len(response.raw_token_ids)
    sampled_tokens = sum(response.sample_masks)
    return {
        **grade, "format_valid": parsed_ok, "final_answer_correct": answer_correct,
        "reason_code": reason, "finish_reason": response.finish_reason,
        "complete_success": bool(answer_correct and process_ok and tool_ok),
        "content": response.content, "visible_completion": response.visible_content,
        "raw_token_ids": response.raw_token_ids, "sample_masks": response.sample_masks,
        "step_count": response.step_count, "truncated": response.truncated,
        "output_tokens": output_tokens, "sampled_tokens": sampled_tokens,
        "forced_tool_tokens": output_tokens - sampled_tokens,
        "tool_statuses": [event.status for event in response.tool_results],
        "repeated_3gram_ratio": 1 - len(set(grams)) / len(grams) if grams else 0.0,
    }


def evaluate_cases(cases, engine, tokenizer, generation, *, history_mode="self", max_steps=None):
    items = []
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    for group in _ordered_groups(cases):
        history_tokens = None
        blocked = False
        for index, case in enumerate(group):
            item = {key: case[key] for key in (
                "sample_id", "group_id", "task", "slice", "output_mode", "answer",
            )}
            if case["output_mode"] == "steps" and "steps" in case:
                item["reference_step_count"] = len(case["steps"])
            if "episode_id" in case:
                item.update(episode_id=case["episode_id"], turn_index=case["turn_index"])
            if blocked:
                items.append({**item, **_failed_prediction(case, "history_unavailable")})
                continue
            if history_mode == "self" and index:
                user_text = case["messages"][-2]["content"]
                prompt = tokenizer.render_next_turn(user_text, history_tokens=history_tokens)
            else:
                # render_for_completion removes this gold final assistant turn.
                prompt = tokenizer.render_for_completion({"messages": case["messages"]})
            item["prompt_tokens"] = len(prompt)
            item["prompt_sha256"] = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode("ascii")).hexdigest()
            try:
                engine.context_policy.check_request(len(prompt), generation.max_new_tokens, model=engine.model)
            except ValueError as error:
                items.append({**item, **_failed_prediction(case, "context_limit"), "detail": str(error)})
                blocked = history_mode == "self"
                continue
            response_parser = AssistantResponseParser(
                tokenizer, enable_tools=generation.enable_tools, answer_mode=case["output_mode"], max_steps=max_steps,
            )
            for step in engine.generate_steps(prompt, **generation.engine_kwargs()):
                response_parser.feed(step)
            response_parser.close()
            response = response_parser.response
            # The final marker frames the next turn without changing the recorded finish reason.
            history_tokens = [*prompt, *response.history_token_ids, assistant_end]
            items.append({**item, **_score_response(case, response)})
    return items


def _metrics(items):
    total = len(items)
    if total < 1:
        raise ValueError("Cannot report an empty evaluation")
    eligible = [item for item in items if item["output_mode"] == "steps"]
    checked = [item for item in eligible if item["process_status"] in ("correct", "incorrect")]
    return {
        "total": total,
        "question_groups": len({item["group_id"] for item in items}),
        "answer_accuracy": sum(item["final_answer_correct"] for item in items) / total,
        "complete_success_rate": sum(item["complete_success"] for item in items) / total,
        "format_success_rate": sum(item["format_valid"] for item in items) / total,
        "eos_rate": sum(item["finish_reason"] == "eos" for item in items) / total,
        "truncation_rate": sum(item["truncated"] for item in items) / total,
        "mean_repeated_3gram_ratio": sum(item["repeated_3gram_ratio"] for item in items) / total,
        "mean_output_tokens": sum(item["output_tokens"] for item in items) / total,
        "mean_sampled_tokens": sum(item["sampled_tokens"] for item in items) / total,
        "mean_forced_tool_tokens": sum(item["forced_tool_tokens"] for item in items) / total,
        "mean_steps": sum(item["step_count"] for item in eligible) / len(eligible) if eligible else None,
        "process_eligible": len(eligible), "process_checkable": len(checked),
        "process_coverage": len(checked) / len(eligible) if eligible else None,
        "process_success_rate": (sum(item["process_status"] == "correct" for item in eligible) / len(eligible)
                                 if eligible else None),
        "answer_correct_process_incorrect_rate": (sum(item["final_answer_correct"] and item["process_status"] == "incorrect"
                                                      for item in eligible) / len(eligible) if eligible else None),
    }


def summarize(items):
    result = {"summary": _metrics(items), "items": items}
    for field, key in (("output_mode", "mode"), ("slice", "slice"), ("task", "task")):
        groups = defaultdict(list)
        for item in items:
            groups[item[field]].append(item)
        result[f"by_{key}"] = {value: _metrics(rows) for value, rows in sorted(groups.items())}
    step_groups = defaultdict(list)
    for item in items:
        if "reference_step_count" in item:
            step_groups[item["reference_step_count"]].append(item)
    result["by_reference_step_count"] = {str(value): _metrics(rows) for value, rows in sorted(step_groups.items())}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_attention_backend_argument(parser)
    add_generation_arguments(parser)
    parser.add_argument("--source", choices=("base", "sft", "rl"), default="sft")
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--corpus-manifest-sha256", help="Pin evaluation to this externally recorded corpus manifest digest")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--mode", choices=("chat", "direct", "steps"), help="Evaluate only this output mode")
    parser.add_argument("--history", choices=("self", "gold"), default="self")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int,
                        help="Reject outputs with more than this many nonblank derivation lines after generation")
    parser.add_argument("--device-type", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--compute-dtype", choices=("auto", "bfloat16", "float16", "float32"))
    args = parser.parse_args(argv)
    if args.step < 0:
        parser.error("--step must be nonnegative")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.output.exists():
        parser.error(f"Report already exists: {args.output}")
    if args.output.resolve().is_relative_to(args.corpus_dir.resolve()):
        parser.error("Write the report outside the immutable corpus directory")
    if get_dist_info()[3] > 1:
        parser.error("Run reasoning evaluation as one process")
    try:
        generation = resolve_generation_config(args, defaults=FIXED_EVAL_GENERATION_DEFAULTS)
        manifest_sha = args.corpus_manifest_sha256 or sha256_file(args.corpus_dir / "manifest.json")
        cases = load_split(args.corpus_dir, args.split, expected_manifest_sha256=manifest_sha)
        if args.mode is not None:
            cases = [case for case in cases if case["output_mode"] == args.mode]
        if not cases:
            raise ValueError("The selected reasoning split has no cases")
        manifest = load_manifest(args.corpus_dir, expected_sha256=manifest_sha)
        suite_sha = manifest["files"][args.split]["sha256"]
    except (ValueError, OSError) as error:
        parser.error(str(error))

    _, _, _, _, device = compute_init(args.device_type or autodetect_device_type())
    try:
        precision = resolve_precision_policy(device, args.compute_dtype)
        model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag,
                                            step=args.step, attention_backend=args.attention_backend,
                                            precision_policy=precision)
        context_policy = resolve_context_policy(model.config, meta)
        engine = Engine(model, tokenizer, context_policy)
        items = evaluate_cases(cases, engine, tokenizer, generation, history_mode=args.history, max_steps=args.max_steps)
        protocol = fingerprint_protocol(
            suite_sha256=suite_sha, tokenizer_sha256=tokenizer_sha256(tokenizer), checkpoint_id=meta["checkpoint_id"],
            settings={"chat_protocol": chat_protocol_record(), "verifier_version": VERIFIER_VERSION,
                      "corpus_manifest_sha256": manifest_sha, "split": args.split, "mode_filter": args.mode,
                      "history": args.history, "max_steps": args.max_steps, "generation": generation.as_dict(),
                      "runtime_context": context_policy.runtime_max_len, "attention_backend": model.attention_backend,
                      "device_type": device.type, "compute_dtype": str(model.compute_dtype)},
        )
        report = {**summarize(items), "protocol": protocol,
                  "model": {"source": args.source, "tag": args.model_tag, "step": args.step,
                            "checkpoint_id": meta["checkpoint_id"]}}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(args.output, report)
        print(f"Reasoning evaluation {len(items)} cases, complete success {report['summary']['complete_success_rate']:.2%}")
        return 0
    finally:
        compute_cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
