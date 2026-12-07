"""Generate verified teacher or student SFT data from a local task split."""

import argparse

import torch

from nanochat.fingerprints import canonical_json_sha256
from nanochat.post_training.rejection_distillation import build_distilled_sft_dataset
from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step
from scripts.prm.freeze_rollouts import capture
from tasks.eval_artifacts import (
    atomic_write_json, atomic_write_text, ensure_distinct_paths, resolved_checkpoint_from_meta,
    validate_output_target,
)
from nanochat.report_artifacts import records_to_jsonl
from tasks.multidomain import MultiDomainTask


def prompt_keys(task):
    return [canonical_json_sha256(row["messages"][:-1]) for row in task]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--heldout-tasks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--kind", required=True, choices=("teacher", "student"))
    parser.add_argument("--model-source", default="sft")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--model-step", required=True, type=parse_checkpoint_step)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--examples", type=int, default=32)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--process-steps", action="store_true")
    args = parser.parse_args()
    if min(args.examples, args.samples, args.max_new_tokens) < 1:
        parser.error("examples, samples and max-new-tokens must be positive")
    ensure_distinct_paths({"tasks": args.tasks, "heldout": args.heldout_tasks,
                           "output": args.output, "report": args.report})
    for output in (args.output, args.report):
        validate_output_target(output)
    tasks = MultiDomainTask(args.tasks)
    heldout = MultiDomainTask(args.heldout_tasks)
    ids = prompt_keys(tasks)
    if not ids or not heldout.num_examples() or set(ids).intersection(prompt_keys(heldout)):
        raise ValueError("task splits must be nonempty and prompt-disjoint")
    model, tokenizer, meta = load_model(
        args.model_source, torch.device(args.device), phase="eval",
        model_tag=args.model_tag, step=args.model_step,
    )
    source = {
        "kind": args.kind,
        "checkpoint": resolved_checkpoint_from_meta(meta),
        "tasks": tasks.data_identity,
        "generation": {key: getattr(args, key) for key in
                       ("seed", "samples", "max_new_tokens", "process_steps")},
    }
    groups = []
    for prompt_id, group in zip(ids[:args.examples], capture(
        tasks, model, tokenizer, args, process_steps=args.process_steps,
        add_reasoning_instruction=args.process_steps,
    ), strict=True):
        candidates = {}
        for candidate in group["candidates"]:
            completion = candidate["completion"].strip()
            if completion and not candidate["generation_truncated"] and candidate["correct"]:
                candidates.setdefault(completion, candidate)
        groups.append({**group, "id": prompt_id, "candidates": list(candidates.values())})
    records, report = build_distilled_sft_dataset(
        groups, selector="verifier", require_verifier=True, generation_source=source,
    )
    for row in records:
        row["metadata"]["sample_fingerprint"] = canonical_json_sha256(row["messages"])
    report["dataset_fingerprint"] = canonical_json_sha256(records, ensure_ascii=False)
    atomic_write_json(args.report, {**report, "heldout_tasks": heldout.data_identity}, pretty=True)
    if not records:
        raise SystemExit("no verified candidates survived; see the report")
    atomic_write_text(args.output, records_to_jsonl(records))


if __name__ == "__main__":
    main()
