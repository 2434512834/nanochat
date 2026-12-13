"""Run a pinned, locally supplied domain and unseen-sample evaluation suite.

Example:
    python -m scripts.fixed_eval --source sft --suite eval/domain.jsonl \
        --suite-sha256 <sha256sum> --train-dataset-dir /data/converted/corpus \
        --output eval/report.json
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import torch.distributed as dist

from nanochat.checkpoint_manager import load_model, tokenizer_sha256
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.context_policy import resolve_context_policy
from nanochat.engine import Engine
from nanochat.eval_buckets import DEFAULT_LENGTH_EDGES_BYTES
from nanochat.fixed_eval import (
    SCORING_RULES_VERSION,
    check_unseen_exact_overlap,
    fingerprint_protocol,
    load_suite,
    load_train_hashes_file,
    load_train_hashes_from_dataset,
    summarize_results,
)
from nanochat.flash_attention import add_attention_backend_argument


def _gather_failure(local_error, *, world_size, context):
    errors = [None] * world_size
    if dist.is_available() and dist.is_initialized():
        dist.all_gather_object(errors, local_error)
    else:
        errors[0] = local_error
    if any(errors):
        details = "; ".join(f"rank {rank}: {error}" for rank, error in enumerate(errors) if error)
        raise RuntimeError(f"{context}: {details}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_attention_backend_argument(parser)
    parser.add_argument("--source", choices=("sft", "rl"), required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--suite-sha256", required=True,
                        help="Lowercase SHA256 from sha256sum; changes require a new protocol")
    parser.add_argument("--train-hashes", type=Path,
                        help="File with one raw/normalized training document SHA256 per line")
    parser.add_argument("--train-dataset-dir", type=Path, action="append", default=[],
                        help="Converted dataset root with train Parquet hash columns; repeatable")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--model-tag")
    parser.add_argument("--step", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true",
                        help="Explicitly replace an existing evaluation report")
    parser.add_argument("--device-type", choices=("cuda", "cpu", "mps"), default=None)
    parser.add_argument("--allow-unverified-tokenizer", action="store_true")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    device_type = args.device_type or autodetect_device_type()
    distributed, rank, _, world_size, device = compute_init(device_type)
    try:
        cases = suite_hash = overlap = train_hashes = None
        local_error = None
        try:
            cases, suite_hash = load_suite(args.suite, expected_sha256=args.suite_sha256)
            if args.train_hashes is not None:
                train_hashes = load_train_hashes_file(args.train_hashes)
            for directory in args.train_dataset_dir:
                values = load_train_hashes_from_dataset(directory)
                train_hashes = values if train_hashes is None else train_hashes | values
            overlap = check_unseen_exact_overlap(cases, train_hashes)
            if rank == 0:
                if args.output.resolve() == args.suite.resolve():
                    raise ValueError("Evaluation report cannot replace the input suite")
                if args.output.exists() and not args.overwrite:
                    raise FileExistsError(f"Report already exists: {args.output}; use --overwrite")
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Suite validation failed")

        model = tokenizer = meta = context_policy = None
        local_error = None
        try:
            model, tokenizer, meta = load_model(
                args.source, device, phase="eval", model_tag=args.model_tag, step=args.step,
                attention_backend=args.attention_backend,
                allow_unverified_tokenizer=args.allow_unverified_tokenizer,
            )
            if not isinstance(meta.get("checkpoint_id"), str) or not meta["checkpoint_id"]:
                raise ValueError("Fixed evaluation requires a checkpoint with checkpoint_id")
            context_policy = resolve_context_policy(model.config, meta)
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Model load failed")

        protocol = None
        local_error = None
        try:
            renderer_source = (
                inspect.getsource(type(tokenizer).render_conversation)
                + inspect.getsource(type(tokenizer).render_for_completion)
            )
            settings = {
                "prompt_template": "nanochat.render_for_completion",
                "prompt_renderer_sha256": hashlib.sha256(renderer_source.encode("utf-8")).hexdigest(),
                "generation": {"temperature": 0.0, "top_k": None, "num_samples": 1,
                               "seed": 42, "max_new_tokens": args.max_new_tokens,
                               "stop": "assistant_end_or_bos"},
                "context": {"one_conversation_per_request": True, "packing": False,
                            "truncation": "error", "position_reset": "request_start",
                            "train_context_len": context_policy.train_context_len,
                            "validated_context_len": context_policy.validated_context_len,
                            "runtime_max_len": context_policy.runtime_max_len},
                "scoring": {
                    "rules_version": SCORING_RULES_VERSION,
                    "legacy_exact_v1": "Unicode NFC and outer whitespace trim",
                    "legacy_numeric_last_v1": "last decimal number in completion",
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
                "train_source_hashes_sha256": (
                    hashlib.sha256("\n".join(sorted(train_hashes)).encode("ascii")).hexdigest()
                    if train_hashes is not None else None
                ),
            }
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
        local_error = None
        try:
            for index in range(rank, len(cases), world_size):
                case = cases[index]
                prompt = tokenizer.render_for_completion({
                    "messages": [*case["messages"], {"role": "assistant", "content": case["answer"]}],
                }, max_tokens=None)
                try:
                    context_policy.check_request(len(prompt), args.max_new_tokens, model=model)
                except ValueError as error:
                    raise ValueError(f"Case {case['id']!r}: {error}") from error
                prompt_info[case["id"]] = {
                    "sha256": hashlib.sha256(
                        json.dumps(prompt, separators=(",", ":")).encode("ascii")
                    ).hexdigest(),
                    "tokens": len(prompt), "truncated": False,
                }
                results, _ = engine.generate_batch(
                    prompt, num_samples=1, max_tokens=args.max_new_tokens,
                    temperature=0.0, top_k=None, seed=42,
                )
                local_predictions[case["id"]] = tokenizer.decode(results[0][len(prompt):])
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Fixed evaluation failed")

        per_rank = [None] * world_size
        if distributed:
            dist.all_gather_object(per_rank, (local_predictions, prompt_info))
        else:
            per_rank[0] = (local_predictions, prompt_info)
        if rank == 0:
            predictions = {}
            all_prompt_info = {}
            for rank_predictions, rank_prompt_info in per_rank:
                if set(predictions) & set(rank_predictions):
                    raise ValueError("Evaluation ranks produced duplicate case IDs")
                predictions.update(rank_predictions)
                all_prompt_info.update(rank_prompt_info)
            report = summarize_results(cases, predictions, prompt_info=all_prompt_info)
            for item in report["items"]:
                item["prompt_token_sha256"] = all_prompt_info[item["id"]]["sha256"]
            report.update({"protocol": protocol, "exact_overlap": overlap,
                           "model": {"source": args.source, "step": meta.get("step"),
                                     "checkpoint_id": meta["checkpoint_id"],
                                     "run_identity": meta.get("run_identity")}})
            args.output.parent.mkdir(parents=True, exist_ok=True)
            staged = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
            try:
                staged.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                )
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
