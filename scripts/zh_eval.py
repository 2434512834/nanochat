"""Evaluate one checkpoint, split, decoding mode and history policy per immutable report."""
import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from eval.eval_protocol import renderer_record
from eval.fixed_scoring import fingerprint_protocol
from eval.zh_factuality import factuality_report
from eval.zh_generation import (
    VERIFIER_VERSION,
    TextOnlyModel,
    evaluate_episode,
    validate_demonstration,
)
from eval.zh_scoring import compare_reports, load_rows, summarize
from nanochat.training_routes.admission import parse_training_row, required_text

ROOT = Path(__file__).resolve().parents[1]


def options(argv):
    from nanochat.flash_attention import add_attention_backend_argument
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_attention_backend_argument(p)
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--suite-sha256", help="Default: files[basename] in adjacent manifest.json")
    p.add_argument("--tasks", nargs="+", help="Optional list of whole task families")
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--device-type", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--mode", choices=("free", "constrained", "rerank", "verified", "tool"), default="free")
    p.add_argument("--history", choices=("self", "gold"), default="self")
    p.add_argument("--control", choices=("off", "auto"), default="off")
    p.add_argument("--sandbox-code", action="store_true", help="Run tagged functions in the Linux sandbox")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=256, help="Per model call including EOS")
    p.add_argument("--direct-limit", type=int, help="Optional shorter budget for model-selected direct answers")
    p.add_argument("--max-tool-calls", type=int, default=8, help="Includes invalid actions and finish")
    p.add_argument("--candidates", type=int, default=3)
    p.add_argument("--refinements", type=int, default=1)
    p.add_argument("--fixed-search-budget", action="store_true",
                   help="Disable early exit on verification success for matched candidate experiments")
    p.add_argument("--compare-with", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        p.error("Run one process per report")
    if args.output.exists():
        p.error(f"Output already exists: {args.output}")
    if args.step < 0 or args.max_new_tokens < 2 or not 0 <= args.seed < 2**63:
        p.error("Invalid checkpoint step, generation limit or seed")
    if args.direct_limit is not None and (args.mode != "free" or not 17 <= args.direct_limit < args.max_new_tokens):
        p.error("--direct-limit needs free mode and a smaller budget of at least 17 tokens")
    if not 1 <= args.candidates <= 64 or not 0 <= args.refinements <= 64 or not 1 <= args.max_tool_calls <= 256:
        p.error("Use 1..64 candidates, 0..64 refinements and 1..256 tool calls")
    if args.mode == "tool" and (args.history != "self" or args.control != "off" or args.sandbox_code):
        p.error("Tool sessions require self history with control and code execution off")
    if args.fixed_search_budget and args.mode not in ("rerank", "verified"):
        p.error("--fixed-search-budget requires rerank or verified")
    return args


def suite_for(args):
    digest = args.suite_sha256
    manifest_sha256 = None
    if digest is None:
        from data.zh_skills.publish import manifest_kind
        path = args.suite.with_name("manifest.json")
        if args.suite.is_symlink() or path.is_symlink():
            raise ValueError("Expected regular suite and manifest files")
        raw = path.read_bytes()
        manifest = parse_training_row(raw)
        manifest_kind(manifest)
        manifest_sha256 = hashlib.sha256(raw).hexdigest()
        digest = manifest["files"][args.suite.name]
    suite = load_rows(args.suite, digest)
    split = suite[0]["split"]
    if args.suite_sha256 is None and (args.suite.name != f"{split}.jsonl" or
                                     manifest["counts"][args.suite.name] != len(suite)):
        raise ValueError("Split or size does not match the manifest")
    selected = [r for r in suite if args.tasks is None or r["task"] in args.tasks]
    rows = [r for r in selected if (r["scoring"] in ("tool", "calculator")) == (args.mode == "tool")]
    if not rows or (args.tasks and {r["task"] for r in rows} != set(args.tasks)):
        raise ValueError("Missing task or incompatible mode. Use tool mode for interactive rows only")
    if getattr(args, "direct_limit", None) is not None and any(r["task"] != "adaptive" for r in rows):
        raise ValueError("Use --tasks adaptive with --direct-limit")
    for row in rows:
        if row["scoring"] == "tool":
            validate_demonstration(row)
    if args.sandbox_code:
        from nanochat.agent.sandbox import check_runtime, passes
        check_runtime()
        for row in rows:
            if "code_suite" in row and not passes(row["messages"][-1]["content"], row["code_suite"]):
                raise ValueError(f"Invalid reference code or tests in {row['id']}")
    return rows, {
        "split": split,
        "manifest_sha256": manifest_sha256,
        "suite_rows": len(suite),
        "selected_rows": len(rows),
        "excluded_by_mode": len(selected) - len(rows),
        "sha256": digest,
    }


def publish(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent) as stage:
        json.dump(report, stage, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stage.write("\n")
        stage.flush()
        os.fsync(stage.fileno())
        path.hardlink_to(stage.name)


@dataclass(frozen=True)
class Runtime:
    model: object
    tokenizer: object
    checkpoint: str
    tokenizer_digest: str
    source: str


def load_runtime(args):
    import torch

    from nanochat.checkpoint_manager import build_model, tokenizer_sha256
    from nanochat.run_identity import source_fingerprint

    source = source_fingerprint(ROOT)["sha256"]
    model, tok, meta = build_model(args.checkpoint_dir, args.step, torch.device(args.device_type),
                                    "eval", attention_backend=args.attention_backend)
    checkpoint = required_text(meta.get("checkpoint_id"), "checkpoint ID")
    return Runtime(model, tok, checkpoint, tokenizer_sha256(tok), source)


def generation_cost(items):
    """Count actual invocations including discarded drafts, hidden history and tool turns."""
    generated = prefill = calls = 0
    for item in items:
        attempts = item.get("tool_trace") or item.get("search", {}).get("attempts") or [item]
        calls += len(attempts) + item.get("context_calls", 0)
        prefill += sum(g["prompt_tokens"] for g in attempts) + item.get("context_prefill_tokens", 0)
        generated += sum(g["generated_tokens"] for g in attempts) + item.get("context_generated_tokens", 0)
    return {"calls": calls, "generated_tokens": generated, "prefill_tokens": prefill}


def run_job(args, runtime, rows, suite):
    from nanochat.engine import Engine
    from nanochat.run_identity import source_fingerprint

    model, tok, checkpoint = runtime.model, runtime.tokenizer, runtime.checkpoint
    if args.control == "auto" and not getattr(model.config, "conditional_embedding", False):
        raise ValueError("Conditional embedding requires a checkpoint trained with it enabled")
    settings = dict(**renderer_record(tokenizer=tok), source_sha256=runtime.source, mode=args.mode,
                    history=args.history, control=args.control, seed=args.seed,
                    tasks=sorted({r["task"] for r in rows}), split=suite["split"],
                    max_new_tokens=args.max_new_tokens, sandbox_code=args.sandbox_code,
                    device=args.device_type, compute_dtype=str(model.compute_dtype),
                    attention_backend=model.attention_backend,
                    runtime_max_len=model.context_policy.runtime_max_len)
    if args.mode in ("verified", "rerank"):
        settings.update(candidates=args.candidates, refinements=args.refinements)
        if getattr(args, "fixed_search_budget", False):
            settings["fixed_search_budget"] = True
    if args.mode == "verified":
        settings["public_verifier"] = VERIFIER_VERSION
    if args.mode == "tool":
        settings["max_tool_calls"] = args.max_tool_calls
    if getattr(args, "direct_limit", None) is not None:
        settings["direct_limit"] = args.direct_limit
    protocol = fingerprint_protocol(suite_sha256=suite["sha256"], tokenizer_sha256=runtime.tokenizer_digest,
                                    checkpoint_id=checkpoint, settings=settings)
    baseline = None
    if args.compare_with:
        snapshot = args.compare_with.read_bytes()
        baseline = parse_training_row(snapshot)
        if baseline["protocol"]["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("Cannot compare reports under different protocols")
    engine = Engine(TextOnlyModel(model, tok) if args.mode == "constrained" else model, tok)
    started = perf_counter()
    items = [item for row in rows for item in evaluate_episode(row, engine, args)]
    cost = dict(generation_cost(items), wall_seconds=perf_counter() - started)
    report = {
        "model": {"checkpoint_id": checkpoint, "step": args.step},
        "protocol": protocol,
        "suite": suite,
        "summary": summarize(items),
        "items": items,
        "cost": cost,
    }
    facts = factuality_report(rows, items)
    if facts["n"]:
        report["factuality"] = facts
    if baseline is not None:
        report["comparison"] = compare_reports(baseline, report)
        report["comparison"]["baseline_sha256"] = hashlib.sha256(snapshot).hexdigest()
    if suite["manifest_sha256"] is not None:
        raw = args.suite.with_name("manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != suite["manifest_sha256"]:
            raise ValueError("Evaluation manifest changed during generation")
    if (source_fingerprint(ROOT)["sha256"] != runtime.source
            or hashlib.sha256(args.suite.read_bytes()).hexdigest() != suite["sha256"]):
        raise ValueError("Evaluation source or input changed during generation")
    publish(args.output, report)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "protocol": protocol["protocol_sha256"],
                "suite": suite,
                "summary": report["summary"],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return {
        "file": args.output.name,
        "protocol_sha256": protocol["protocol_sha256"],
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }


def main(argv=None):
    args = options(argv)
    rows, suite = suite_for(args)
    run_job(args, load_runtime(args), rows, suite)


if __name__ == "__main__":
    main()
