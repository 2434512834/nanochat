"""Measure a checkpoint's retrieval accuracy at actual, recorded input lengths.

Example:
    python -m scripts.context_eval --source sft --model-tag d12 \
        --target-lengths 256,512,1024 --output eval/context_d12.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch.distributed as dist

from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES, load_model, tokenizer_sha256
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from eval.context_probes import (
    KINDS, POSITIONS, PROBE_VERSION, build_probe, probe_suite_sha256,
    score_probe, summarize_probes,
)
from nanochat.context_policy import resolve_context_policy
from eval.eval_protocol import renderer_record, context_band, summarize_bands
from nanochat.engine import Engine
from eval.fixed_scoring import SCORING_RULES_VERSION
from nanochat.flash_attention import add_attention_backend_argument
from nanochat.run_identity import RunRecorder, local_device_topology
from eval.fixed_eval import _gather_failure


def _target_lengths(raw: str | None, max_input: int) -> list[int]:
    if raw is None:
        return sorted({max(1, max_input * fraction // 4) for fraction in (1, 2, 3, 4)})
    try:
        values = [int(value.strip()) for value in raw.split(",")]
    except ValueError as error:
        raise ValueError("--target-lengths must be comma-separated positive integers") from error
    if not values or any(value < 1 for value in values):
        raise ValueError("--target-lengths must be comma-separated positive integers")
    return sorted(set(values))


def _render_prompt(tokenizer, source: str, prompt: str) -> list[int]:
    if source in ("base", "cpt"):
        return tokenizer(prompt, prepend=tokenizer.get_bos_token_id())
    conversation = {"messages": [{"role": "user", "content": prompt},
                                 {"role": "assistant", "content": ""}]}
    return tokenizer.render_for_completion(conversation, max_tokens=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_attention_backend_argument(parser)
    parser.add_argument("--source", choices=tuple(CHECKPOINT_FAMILIES), default="sft")
    parser.add_argument("--model-tag")
    parser.add_argument("--step", type=int)
    parser.add_argument("--target-lengths", help="Comma-separated input Token targets; default: 25/50/75/100%% of available context")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--candidate-max-len", type=int,
                        help="Test a larger total context in this evaluation process only")
    parser.add_argument("--probe-suite", choices=("retrieval", "join"), default="retrieval")
    parser.add_argument("--repeats", type=int, help="Default covers min-cases-per-position for the selected suite")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--accept-accuracy", type=float, default=0.8)
    parser.add_argument("--min-cases-per-position", type=int, default=8)
    parser.add_argument("--device-type", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--allow-unverified-tokenizer", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats is None:
        kinds = len(KINDS) if args.probe_suite == "retrieval" else 1
        args.repeats = (args.min_cases_per_position + kinds - 1) // kinds
    if args.step is not None and args.step < 0:
        parser.error("--step must be nonnegative")
    if args.max_new_tokens < 1 or args.repeats < 1 or args.min_cases_per_position < 1:
        parser.error("--max-new-tokens, --repeats, and --min-cases-per-position must be positive")
    if not 0 <= args.accept_accuracy <= 1:
        parser.error("--accept-accuracy must be between 0 and 1")

    device_type = args.device_type or autodetect_device_type()
    distributed, rank, local_rank, world_size, device = compute_init(device_type)
    recorder = None
    try:
        local_error = None
        if rank == 0:
            try:
                if args.output.exists() and not args.overwrite:
                    raise FileExistsError(f"Report already exists: {args.output}; use --overwrite")
            except Exception as error:
                local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Output validation failed")

        model = tokenizer = meta = policy = None
        local_error = None
        try:
            model, tokenizer, meta = load_model(
                args.source, device, phase="eval", model_tag=args.model_tag, step=args.step,
                attention_backend=args.attention_backend,
                allow_unverified_tokenizer=args.allow_unverified_tokenizer,
            )
            policy = resolve_context_policy(model.config, meta)
            if args.candidate_max_len is not None:
                if not meta.get("tokenizer_verified"):
                    raise ValueError("Candidate evaluation requires a verified tokenizer")
                if args.candidate_max_len <= max(policy.train_context_len, policy.runtime_max_len):
                    raise ValueError("Candidate must exceed training and runtime lengths")
                policy = resolve_context_policy(model.config, meta, validation_mode=True,
                                                candidate_max_len=args.candidate_max_len)
            if not isinstance(meta.get("checkpoint_id"), str) or not meta["checkpoint_id"]:
                raise ValueError("Context evaluation requires a checkpoint_id")
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Model load failed")

        try:
            max_input = policy.runtime_max_len - args.max_new_tokens
            if max_input < 1:
                raise ValueError("checkpoint context has no room for the requested output tokens")
            lengths = _target_lengths(args.target_lengths, max_input)
            if args.candidate_max_len is not None:
                policy.check_request(max_input, args.max_new_tokens, model=model)
                if lengths[-1] != max_input:
                    raise ValueError("Largest target plus output budget must equal candidate length")
            probes = []
            tokens_by_index = {}
            for target in lengths:
                for position in POSITIONS:
                    for kind in (KINDS if args.probe_suite == "retrieval" else ("join",)):
                        for repeat in range(args.repeats):
                            index = len(probes)
                            seed = args.seed + index * 1_000_003
                            probe, tokens = build_probe(
                                kind=kind, position=position, target_input_tokens=target,
                                seed=seed, context_limit=policy.runtime_max_len,
                                max_new_tokens=args.max_new_tokens,
                                encode_prompt=lambda text: _render_prompt(tokenizer, args.source, text),
                            )
                            probe["id"] = f"L{target}-{position}-{kind}-{repeat}"
                            if probe["status"] == "ready":
                                try:
                                    policy.check_request(len(tokens), args.max_new_tokens, model=model)
                                except ValueError as error:
                                    probe.update(status="unsupported", reason=str(error))
                            probes.append(probe)
                            if probe["status"] == "ready":
                                tokens_by_index[index] = tokens
            suite_digest = probe_suite_sha256(probes)
            local_error = None
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Probe construction failed")
        digests = [None] * world_size
        if distributed and world_size > 1:
            dist.all_gather_object(digests, suite_digest)
        else:
            digests[0] = suite_digest
        if len(set(digests)) != 1:
            raise ValueError(f"Ranks disagree on context probe suite: {digests}")

        local_topology = local_device_topology(rank, local_rank, device)
        topology = [None] * world_size
        if distributed and world_size > 1:
            dist.all_gather_object(topology, local_topology)
        else:
            topology[0] = local_topology
        start_status = [None]
        if rank == 0:
            try:
                recorder = RunRecorder(
                    args.output.parent, "eval", source_root=Path(__file__).resolve().parents[1],
                    effective_config={
                        "device_type": device_type, "world_size": world_size,
                        "max_seq_len": policy.runtime_max_len,
                        "compute_dtype": str(model.cos.dtype),
                        "attention_backend": model.attention_backend,
                        "train_context_len": policy.train_context_len,
                        "model_tag": args.model_tag,
                    },
                    data_fingerprints={"probe_suite_sha256": suite_digest},
                    tokenizer_sha256=tokenizer_sha256(tokenizer),
                    source_checkpoint={"checkpoint_id": meta["checkpoint_id"],
                                       "step": meta.get("step"),
                                       "run_identity": meta.get("run_identity")},
                    topology=topology,
                )
                start_status[0] = ({"run_id": recorder.run_id,
                                    "attempt_id": recorder.attempt_id}, None)
            except Exception as error:
                start_status[0] = (None, f"{type(error).__name__}: {error}")
        if distributed and world_size > 1:
            dist.broadcast_object_list(start_status, src=0)
        evaluation_identity, start_error = start_status[0]
        if start_error:
            raise RuntimeError(f"Cannot initialize context evaluation record: {start_error}")

        engine = Engine(model, tokenizer, policy)
        local_predictions = {}
        local_error = None
        try:
            for index in range(rank, len(probes), world_size):
                if index not in tokens_by_index:
                    continue
                tokens = tokens_by_index[index]
                output, _, metadata = engine.generate_batch(
                    tokens, num_samples=1, max_tokens=args.max_new_tokens,
                    enable_tools=False, temperature=0.0, top_k=None, seed=probes[index]["seed"],
                    return_metadata=True,
                )
                local_predictions[index] = (
                    tokenizer.decode(output[0][len(tokens):]), len(output[0]) - len(tokens),
                    metadata[0]["finish_reason"],
                )
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _gather_failure(local_error, world_size=world_size, context="Context probe generation failed")

        all_predictions = [None] * world_size
        if distributed and world_size > 1:
            dist.all_gather_object(all_predictions, local_predictions)
        else:
            all_predictions[0] = local_predictions
        report_error = [None]
        if rank == 0:
            try:
                predictions = {}
                for part in all_predictions:
                    if set(predictions) & set(part):
                        raise ValueError("Ranks produced duplicate context probe IDs")
                    predictions.update(part)
                if set(predictions) != set(tokens_by_index):
                    raise ValueError("Context probe predictions are incomplete")
                rows = []
                for index, probe in enumerate(probes):
                    if probe["status"] == "ready":
                        completion, generated_tokens, finish_reason = predictions[index]
                        rows.append({**score_probe(probe, completion),
                                     "finish_reason": finish_reason,
                                     "context_band": context_band(policy, len(tokens_by_index[index]) + args.max_new_tokens),
                                     "generated_tokens": generated_tokens})
                    else:
                        rows.append(probe)
                summary = summarize_probes(
                    rows, accuracy_threshold=args.accept_accuracy,
                    min_cases_per_position=args.min_cases_per_position,
                )
                report = {
                    "run_identity": {"evaluation": evaluation_identity,
                                     "training": meta.get("run_identity")},
                    "protocol": {
                        "version": PROBE_VERSION, "probe_suite_sha256": suite_digest,
                        "checkpoint_id": meta["checkpoint_id"],
                        "probe_suite": args.probe_suite, "source": args.source, "step": meta.get("step"),
                        "training_run_identity": meta.get("run_identity"),
                        "evaluation_run_identity": evaluation_identity,
                        "tokenizer_sha256": tokenizer_sha256(tokenizer),
                        **renderer_record(tokenizer=tokenizer,
                                          plain_renderer=_render_prompt if args.source in ("base", "cpt") else None),
                        "validated_context_len": policy.validated_context_len,
                        "attention_backend": model.attention_backend,
                        "train_context_len": policy.train_context_len,
                        "runtime_max_len": policy.runtime_max_len,
                        "compute_dtype": str(model.cos.dtype),
                        "candidate_max_len": args.candidate_max_len,
                        "target_input_lengths": lengths,
                        "max_new_tokens": args.max_new_tokens, "repeats": args.repeats,
                        "seed": args.seed, "scoring_rules_version": SCORING_RULES_VERSION,
                        "generation": {"temperature": 0.0, "top_k": None,
                                       "tools": "off", "stop": "assistant_end_or_bos_or_length"},
                    },
                    "summary": summary,
                    "by_context_band": summarize_bands(rows, "normalized_correct"),
                    "items": rows,
                    "compression": {"mode": "none", "fidelity": None},
                }
                if args.candidate_max_len is not None:
                    from eval.context_validation import validation_record
                    report["validation_record"] = validation_record(model, tokenizer, meta, report)
                    print("Approved runtime limit:", (report["validation_record"] or {}).get("validated_context_len"))
                args.output.parent.mkdir(parents=True, exist_ok=True)
                staged = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
                try:
                    staged.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
                    os.replace(staged, args.output)
                finally:
                    staged.unlink(missing_ok=True)
                recorder.log("context_evaluation", scored=sum(row["status"] == "scored" for row in rows),
                             unsupported=sum(row["status"] == "unsupported" for row in rows),
                             largest_passing_actual_input_tokens=summary["largest_passing_actual_input_tokens"])
                recorder.log("finished", status="complete", report=str(args.output))
                print(f"Context probe report: {args.output} | largest passing tested input: "
                      f"{summary['largest_passing_actual_input_tokens']}")
            except Exception as error:
                report_error[0] = f"{type(error).__name__}: {error}"
        if distributed and world_size > 1:
            dist.broadcast_object_list(report_error, src=0)
        if report_error[0]:
            raise RuntimeError(f"Context probe report failed: {report_error[0]}")
        return 0
    finally:
        if recorder is not None:
            recorder.close()
        compute_cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
