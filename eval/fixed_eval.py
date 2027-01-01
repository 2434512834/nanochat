"""Run a pinned, locally supplied domain and unseen-sample evaluation suite.

Example:
    python -m eval.fixed_eval --source sft --suite eval/domain.jsonl \
        --suite-sha256 <sha256sum> --train-dataset-dir /data/converted/corpus \
        --output eval/report.json
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist

from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, build_model, load_model, tokenizer_sha256
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.context_policy import render_completion_prompt, resolve_context_policy
from nanochat import chat_protocol
from eval.eval_protocol import renderer_record, context_band, summarize_bands, tool_outcomes
from nanochat.engine import Engine
from eval.eval_buckets import DEFAULT_LENGTH_EDGES_BYTES
from eval.fixed_scoring import (
    GSM8K_FINAL_RULE,
    NUMERIC_LAST_RULE,
    SCORING_RULES_VERSION,
    case_groups,
    collect_generation,
    compare_reports,
    fingerprint_protocol,
    load_suite,
    scan_unseen_train_hashes,
    score_case,
    sha256_file,
    summarize_results,
    validate_split_audit,
)
from eval.numeric_answers import last_decimal
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.generation_config import (
    FIXED_EVAL_GENERATION_DEFAULTS, add_generation_arguments, resolve_generation_config,
)
from nanochat.offline import preflight_offline
from nanochat.run_identity import source_fingerprint


def _gather_failure(local_error, *, world_size, context):
    errors = [None] * world_size
    if dist.is_available() and dist.is_initialized():
        dist.all_gather_object(errors, local_error)
    else:
        errors[0] = local_error
    if any(errors):
        details = "; ".join(f"rank {rank}: {error}" for rank, error in enumerate(errors) if error)
        raise RuntimeError(f"{context}: {details}")


def _episode_prompt(tokenizer, messages, history, policy, model, budget, case_id):
    if history is None:
        return render_completion_prompt(
            tokenizer, {"messages": [*messages, {"role": "assistant", "content": ""}]},
            policy, model=model, max_new_tokens=budget, label=f"Case {case_id!r}",
        )
    prompt = chat_protocol.render_next_turn(tokenizer, messages[-1]["content"], history_tokens=history)
    policy.check_request(len(prompt), budget, model=model)
    return prompt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_attention_backend_argument(parser)
    add_generation_arguments(parser)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--source", choices=tuple(CHECKPOINT_FAMILIES))
    origin.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--suite-sha256", required=True,
                        help="Lowercase SHA256 from sha256sum; changes require a new protocol")
    parser.add_argument("--train-hashes", type=Path,
                        help="File with one raw/normalized training document SHA256 per line")
    parser.add_argument("--train-dataset-dir", type=Path, action="append", default=[],
                        help="Converted dataset root with train Parquet hash columns; repeatable")
    parser.add_argument("--split-audit-report", type=Path, action="append", default=[],
                        help="Passing split audit JSON; repeat once per --train-dataset-dir")
    parser.add_argument("--near-overlap-jsonl", type=Path, action="append", default=[],
                        help="Optional training JSONL for character-shingle overlap with evaluation prompts")
    parser.add_argument("--near-overlap-threshold", type=float, default=.8)
    parser.add_argument("--near-overlap-width", type=int, default=4)
    parser.add_argument("--near-overlap-min-contained-chars", type=int,
                        help="Also match complete prompts embedded in longer texts, at this normalized length or above")
    parser.add_argument("--near-overlap-action", choices=("report", "error"), default="report")
    parser.add_argument("--model-tag")
    parser.add_argument("--step", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true",
                        help="Explicitly replace an existing evaluation report")
    parser.add_argument("--device-type", choices=("cuda", "cpu", "mps"), default=None)
    parser.add_argument("--history", choices=("self", "gold"), default="self")
    parser.add_argument("--compare-with", type=Path,
                        help="Earlier item-level report under the identical protocol")
    parser.add_argument("--max-accuracy-drop", type=float, default=0.0,
                        help="Predeclared paired accuracy regression threshold, as a fraction")
    parser.add_argument("--max-domain-drop", type=float,
                        help="Maximum accuracy drop per domain under --compare-with, as a fraction")
    args = parser.parse_args(argv)
    if args.near_overlap_min_contained_chars is not None and not args.near_overlap_jsonl:
        parser.error("--near-overlap-min-contained-chars requires --near-overlap-jsonl")
    if args.checkpoint_dir and (args.model_tag or args.step is None):
        parser.error("--checkpoint-dir requires --step and excludes --model-tag")
    try:
        generation_config = resolve_generation_config(args, defaults=FIXED_EVAL_GENERATION_DEFAULTS)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not 0 <= args.max_accuracy_drop <= 1:
        parser.error("--max-accuracy-drop must be between 0 and 1")
    if args.max_domain_drop is not None and (not args.compare_with or not 0 <= args.max_domain_drop <= 1):
        parser.error("--max-domain-drop requires --compare-with and a fraction in [0, 1]")
    if args.split_audit_report and len(args.split_audit_report) != len(args.train_dataset_dir):
        parser.error("--split-audit-report must appear once per --train-dataset-dir")
    offline_issues = preflight_offline(
        dataset_paths=args.train_dataset_dir, dataset_splits=("train",),
        attention_backend=args.attention_backend,
    )
    if args.suite.is_file() is False:
        offline_issues.append(f"evaluation suite: missing {args.suite}")
    if args.train_hashes is not None and not args.train_hashes.is_file():
        offline_issues.append(f"train hash list: missing {args.train_hashes}")
    if args.compare_with is not None and not args.compare_with.is_file():
        offline_issues.append(f"comparison report: missing {args.compare_with}")
    for audit_path in args.split_audit_report:
        if not audit_path.is_file():
            offline_issues.append(f"split audit report: missing {audit_path}")
    if offline_issues:
        parser.error("Required local inputs are unavailable:\n  " + "\n  ".join(offline_issues))

    device_type = args.device_type or autodetect_device_type()
    distributed, rank, _, world_size, device = compute_init(device_type)
    try:
        cases = suite_hash = overlap = near_overlap = None
        split_audits = []
        local_error = None
        try:
            cases, suite_hash = load_suite(args.suite, expected_sha256=args.suite_sha256)
            for directory, audit_path in zip(args.train_dataset_dir, args.split_audit_report):
                split_audits.append({"dataset_dir": str(directory),
                                     **validate_split_audit(directory, audit_path)})
            overlap = scan_unseen_train_hashes(
                cases, hash_file=args.train_hashes,
                dataset_dirs=args.train_dataset_dir,
            )
            if args.near_overlap_jsonl:
                from eval.near_overlap import scan_near_overlap
                near_overlap = scan_near_overlap(cases, args.near_overlap_jsonl,
                                                 threshold=args.near_overlap_threshold,
                                                 width=args.near_overlap_width,
                                                 min_contained_chars=args.near_overlap_min_contained_chars)
                if args.near_overlap_action == "error" and near_overlap["matches"]:
                    raise ValueError(f"Near-overlap audit matched {len(near_overlap['matches'])} cases")
            if rank == 0:
                if args.output.resolve() == args.suite.resolve():
                    raise ValueError("Evaluation report cannot replace the input suite")
                if args.output.resolve() in {source.resolve() for source in args.near_overlap_jsonl}:
                    raise ValueError("Evaluation report cannot replace a near-overlap input")
                if args.output.exists() and not args.overwrite:
                    raise FileExistsError(f"Report already exists: {args.output}; use --overwrite")
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Suite validation failed")

        model = tokenizer = meta = context_policy = None
        local_error = None
        try:
            options = dict(attention_backend=args.attention_backend)
            if args.checkpoint_dir:
                model, tokenizer, meta = build_model(args.checkpoint_dir, args.step, device, "eval", **options)
            else:
                model, tokenizer, meta = load_model(
                    args.source, device, phase="eval", model_tag=args.model_tag, step=args.step, **options)
            if not isinstance(meta.get("checkpoint_id"), str) or not meta["checkpoint_id"]:
                raise ValueError("Fixed evaluation requires a checkpoint with checkpoint_id")
            context_policy = resolve_context_policy(model.config, meta)
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Model load failed")

        protocol = None
        local_error = None
        try:
            settings = {
                **renderer_record(tokenizer=tokenizer),
                "history_encoding": "original_tokens_v1" if args.history == "self" else "reference_text_v1",
                "scorer_sha256": sha256_file(inspect.getfile(score_case)),
                "numeric_answer_parser_sha256": sha256_file(inspect.getfile(last_decimal)),
                "generation": {"temperature": generation_config.temperature, "top_k": generation_config.top_k,
                               "num_samples": generation_config.num_samples, "seed": generation_config.seed,
                               "max_new_tokens": generation_config.max_new_tokens,
                               "stop": "assistant_end_or_bos_or_length",
                               "tools": generation_config.tools, "history": args.history},
                "context": {"one_conversation_per_request": True, "packing": False,
                            "episode_end_reserve_tokens": 1,
                            "truncation": "error", "position_reset": "request_start",
                            "train_context_len": context_policy.train_context_len,
                            "validated_context_len": context_policy.validated_context_len,
                            "runtime_max_len": context_policy.runtime_max_len},
                "scoring": {
                    "rules_version": SCORING_RULES_VERSION,
                    "answer_projection": "assistant_text",
                    "legacy_exact_v1": "Unicode NFC and outer whitespace trim",
                    NUMERIC_LAST_RULE: "last signed decimal, including valid grouping and fullwidth digits",
                    "numeric_last_v2": "historical last signed decimal without digit grouping",
                    GSM8K_FINAL_RULE: "one marked final decimal; acceptance also requires an EOS stop",
                    "literal_v2": "raw string equality",
                    "nfc_trim_v2": "Unicode NFC and outer whitespace trim",
                    "zh_short_v2": "NFC, outer trim, at most one final Chinese sentence mark",
                    "decimal_literal_v2": "whole numeric literal with limited fullwidth translation",
                },
                "length_grouping": {
                    "source": "last user message raw UTF-8 bytes",
                    "edges_bytes": list(DEFAULT_LENGTH_EDGES_BYTES),
                    "truncation": "error before generation",
                },
                "attention_backend": model.attention_backend,
                "compute_dtype": str(model.cos.dtype),
                "train_hash_stream_sha256": overlap.get("train_hash_stream_sha256"),
            }
            if near_overlap is not None:
                settings["near_overlap"] = {key: near_overlap[key] for key in
                                            ("method", "width", "threshold", "min_contained_chars")}
                settings["near_overlap"]["source_sha256"] = [item["sha256"] for item in near_overlap["sources"]]
            protocol = fingerprint_protocol(
                suite_sha256=suite_hash, tokenizer_sha256=tokenizer_sha256(tokenizer),
                checkpoint_id=meta["checkpoint_id"], settings=settings,
            )
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Protocol setup failed")
        local_identity = (protocol["protocol_sha256"], protocol["run_sha256"])
        identities = [None] * world_size
        if distributed:
            dist.all_gather_object(identities, local_identity)
        else:
            identities[0] = local_identity
        if len(set(identities)) != 1:
            raise ValueError(f"Evaluation ranks disagree on protocol/model identity: {identities}")

        engine = Engine(model, tokenizer, context_policy)
        local_predictions = {}
        prompt_info = {}
        generation_info = {}
        local_error = None
        try:
            groups = case_groups(cases, self_history=args.history == "self")
            for group_index in range(rank, len(groups), world_size):
                group = groups[group_index]
                history = None
                for case in group:
                    messages = [dict(message) for message in case["messages"]]
                    if sum(m["role"] == "assistant" for m in messages) != case.get("turn_index", 0):
                        raise ValueError("unbound assistant history in evaluation prompt")
                    if args.history == "self" and "episode_id" in case:
                        for earlier in group[:case["turn_index"]]:
                            messages[len(earlier["messages"])] = {
                                "role": "assistant", "content": local_predictions[earlier["id"]],
                            }
                    budget = chat_protocol.request_budget(generation_config.max_new_tokens,
                                                          multi_turn="episode_id" in case)
                    prompt = _episode_prompt(tokenizer, messages, history, context_policy, model, budget, case["id"])
                    prompt_info[case["id"]] = {
                        "sha256": hashlib.sha256(
                            json.dumps(prompt, separators=(",", ":")).encode("ascii")
                        ).hexdigest(),
                        "tokens": len(prompt), "truncated": False,
                        "context_band": context_band(context_policy, len(prompt) + budget),
                        "reserved_request_tokens": len(prompt) + budget,
                        "messages": messages,
                    }
                    generation = collect_generation(
                        engine, prompt, tokenizer, max_tokens=generation_config.max_new_tokens,
                        enable_tools=generation_config.enable_tools, temperature=generation_config.temperature,
                        top_k=generation_config.top_k, seed=generation_config.seed,
                    )
                    local_predictions[case["id"]] = generation["completion"]
                    if args.history == "self" and case is not group[-1]:
                        history = chat_protocol.append_assistant_turn(tokenizer, prompt, generation["history_token_ids"])
                    generation_info[case["id"]] = generation
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Fixed evaluation failed")

        per_rank = [None] * world_size
        if distributed:
            dist.all_gather_object(per_rank, (local_predictions, prompt_info, generation_info))
        else:
            per_rank[0] = (local_predictions, prompt_info, generation_info)
        if rank == 0:
            predictions = {}
            all_prompt_info = {}
            all_generation_info = {}
            for rank_predictions, rank_prompt_info, rank_generation_info in per_rank:
                if set(predictions) & set(rank_predictions):
                    raise ValueError("Evaluation ranks produced duplicate case IDs")
                predictions.update(rank_predictions)
                all_prompt_info.update(rank_prompt_info)
                all_generation_info.update(rank_generation_info)
            report = summarize_results(
                cases, predictions, prompt_info=all_prompt_info,
                generation_info=all_generation_info,
            )
            for item in report["items"]:
                item["prompt_token_sha256"] = all_prompt_info[item["id"]]["sha256"]
                item["context_band"] = all_prompt_info[item["id"]]["context_band"]
                item["reserved_request_tokens"] = all_prompt_info[item["id"]]["reserved_request_tokens"]
            report["by_context_band"] = summarize_bands(report["items"])
            report["sample_answers_by_tool"] = tool_outcomes(
                (item["generation"]["tool_events"], item["correct"]) for item in report["items"]
            )
            checkpoint_records = meta.get("checkpoint_manifest", {}).get("files", [])
            model_hashes = [entry["sha256"] for entry in checkpoint_records
                            if entry.get("path", "").startswith("model_")]
            report.update({"protocol": protocol, "exact_overlap": overlap,
                           "generation_config": generation_config.as_dict(),
                           "split_audits": split_audits,
                           "split_isolation": {
                               "audits_supplied": len(split_audits),
                               "datasets": len(args.train_dataset_dir),
                               "all_audits_passed": bool(split_audits) and len(split_audits) == len(args.train_dataset_dir),
                               "group_audit_complete": bool(split_audits) and all(
                                   entry["group_audit_available"] for entry in split_audits),
                           },
                           "evaluation_run_id": uuid4().hex,
                           "environment": {
                               "python": platform.python_version(),
                               "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                               "device": str(device), "device_name": (
                                   torch.cuda.get_device_name(device) if device.type == "cuda" else None),
                               "compute_dtype": str(model.cos.dtype),
                               "attention_backend": model.attention_backend,
                               "source_sha256": source_fingerprint(Path(__file__).resolve().parents[1])["sha256"],
                           },
                           "model": {"source": args.source or str(args.checkpoint_dir.resolve()), "step": meta.get("step"),
                                     "checkpoint_id": meta["checkpoint_id"],
                                     "checkpoint_chat_protocol": chat_protocol.checkpoint_chat_protocol(meta),
                                     "model_config_sha256": meta.get("model_config_sha256"),
                                     "model_config_verified": meta.get("model_config_verified", False),
                                     "checkpoint_file_sha256": model_hashes[0] if len(model_hashes) == 1 else None,
                                     "run_identity": meta.get("run_identity")}})
            if near_overlap is not None:
                report["near_overlap"] = near_overlap
            if args.compare_with is not None:
                with args.compare_with.open("r", encoding="utf-8") as stream:
                    earlier = json.load(stream)
                report["paired_comparison"] = compare_reports(
                    earlier, report, max_accuracy_drop=args.max_accuracy_drop,
                    max_domain_drop=args.max_domain_drop,
                )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            staged = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
            try:
                with staged.open("w", encoding="utf-8") as stream:
                    json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(staged, args.output)
            finally:
                staged.unlink(missing_ok=True)
            strict = report["scoring"]["strict"]["overall"]
            normalized = report["scoring"]["normalized"]["overall"]
            print(f"Fixed evaluation: strict {strict['correct']}/{strict['total']} "
                  f"({strict['accuracy']:.2%}), normalized {normalized['correct']}/{normalized['total']} "
                  f"({normalized['accuracy']:.2%}); report: {args.output}")
        return 0
    finally:
        compute_cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
