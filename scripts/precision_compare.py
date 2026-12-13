"""Compare full-vocabulary logits from one checkpoint on pinned prompt prefixes.

This is a numerical measurement, not a quality or training acceptance gate.
Run the ordinary fixed evaluation separately for generated-answer quality.

Example (WSL):
    .venv/bin/python -m scripts.precision_compare --source sft \
      --model-tag my-run --step 200 --suite eval/zh_capability_dev_v1.jsonl \
      --suite-sha256 SHA256 --candidate bfloat16 --candidate fp8_tensorwise \
      --output paired_precision.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from uuid import uuid4

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.checkpoint_manager import load_model, tokenizer_sha256
from nanochat.common import autodetect_device_type, resolve_precision_policy
from nanochat.fixed_eval import load_suite
from nanochat.flash_attention import add_attention_backend_argument


VARIANTS = ("float32", "bfloat16", "float16", "fp8_tensorwise")


def compare_logits(reference: torch.Tensor, candidate: torch.Tensor, *,
                   top_k: int = 5, small_margin: float = 0.1) -> dict:
    """Compare one shared prefix and its next-token distribution."""
    if (reference.ndim != 1 or candidate.shape != reference.shape or
            reference.numel() < 2 or top_k < 1 or top_k > reference.numel() or
            not math.isfinite(small_margin) or small_margin < 0):
        raise ValueError("incompatible logits or comparison policy")
    ref = reference.detach().to(device="cpu", dtype=torch.float64)
    actual = candidate.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(ref).all() or not torch.isfinite(actual).all():
        raise ValueError("paired logits contain a nonfinite value")
    # Stable descending sort resolves tied logits by ascending token ID.
    ref_order = torch.argsort(ref, descending=True, stable=True)
    actual_order = torch.argsort(actual, descending=True, stable=True)
    ref_top = ref_order[:top_k].tolist()
    actual_top = actual_order[:top_k].tolist()
    ref_margin = float((ref[ref_order[0]] - ref[ref_order[1]]).item())
    actual_margin = float((actual[actual_order[0]] - actual[actual_order[1]]).item())
    logp_ref = F.log_softmax(ref, dim=-1)
    logp_actual = F.log_softmax(actual, dim=-1)
    kl = float((logp_ref.exp() * (logp_ref - logp_actual)).sum().item())
    if not math.isfinite(kl):
        raise ValueError("paired full-vocabulary KL is nonfinite")
    return {
        "kl_reference_to_candidate": max(0.0, kl),
        "reference_top1": ref_top[0], "candidate_top1": actual_top[0],
        "top1_flip": ref_top[0] != actual_top[0],
        "reference_top2_logit_margin": ref_margin,
        "candidate_top2_logit_margin": actual_margin,
        "small_reference_margin": ref_margin <= small_margin,
        "reference_top_k": ref_top, "candidate_top_k": actual_top,
        "top_k_overlap_count": len(set(ref_top) & set(actual_top)),
        "top_k_same_order": ref_top == actual_top,
    }


def summarize_pairs(rows: list[dict], *, top_k: int) -> dict:
    if not rows:
        raise ValueError("paired comparison has no rows")
    near = [row for row in rows if row["small_reference_margin"]]
    return {
        "paired_prefixes": len(rows),
        "mean_full_vocab_kl": sum(row["kl_reference_to_candidate"] for row in rows) / len(rows),
        "max_full_vocab_kl": max(row["kl_reference_to_candidate"] for row in rows),
        "top1_flips": sum(row["top1_flip"] for row in rows),
        "top1_flip_rate": sum(row["top1_flip"] for row in rows) / len(rows),
        "mean_top_k_overlap_fraction": sum(row["top_k_overlap_count"] / top_k for row in rows) / len(rows),
        "top_k_order_changes": sum(not row["top_k_same_order"] for row in rows),
        "small_margin_prefixes": len(near),
        "small_margin_top1_flips": sum(row["top1_flip"] for row in near),
    }


def _fp8_tensorwise_compute(model) -> int:
    """Apply the existing Base FP8 tensorwise Linear filter to loaded weights."""
    from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training

    def eligible(module: nn.Module, _name: str) -> bool:
        return (isinstance(module, nn.Linear) and module.in_features % 16 == 0
                and module.out_features % 16 == 0
                and min(module.in_features, module.out_features) >= 128)

    convert_to_float8_training(
        model, config=Float8LinearConfig.from_recipe_name("tensorwise"),
        module_filter_fn=eligible,
    )
    from nanochat.fp8 import Float8Linear
    count = sum(isinstance(module, Float8Linear) for module in model.modules())
    if count == 0:
        raise ValueError("checkpoint model has no eligible FP8 Linear layers")
    return count


def _evaluate_prefixes(model, prompts: list[list[int]], device: torch.device) -> list[torch.Tensor]:
    model.eval()
    outputs = []
    with torch.inference_mode():
        for tokens in prompts:
            model.context_policy.check_request(len(tokens), 1, model=model)
            ids = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
            outputs.append(model(ids, logits_mode="last")[0, -1].float().cpu())
    return outputs


def _write_report(path: Path, report: dict, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"report already exists: {path}; pass --overwrite to replace it")
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> dict:
    if (args.step < 0 or args.top_k < 1 or args.max_cases < 1 or
            not math.isfinite(args.small_margin) or args.small_margin < 0):
        raise ValueError("step, top-k, max-cases and small-margin must be valid")
    if len(set(args.candidate)) != len(args.candidate) or any(
            candidate not in VARIANTS for candidate in args.candidate):
        raise ValueError(f"candidates must be distinct members of {VARIANTS}")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("precision comparison uses one device; do not launch with torchrun")
    device = torch.device(args.device or autodetect_device_type())
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    all_cases, suite_hash = load_suite(args.suite, expected_sha256=args.suite_sha256)
    cases = all_cases[:args.max_cases]
    backend = args.attention_backend or "sdpa"
    reference_policy = resolve_precision_policy(device, "float32", strict_fp32=True)
    reference_model, tokenizer, reference_meta = load_model(
        args.source, device, phase="eval", model_tag=args.model_tag, step=args.step,
        attention_backend=backend, precision_policy=reference_policy,
    )
    reference_id = reference_meta["checkpoint_id"]
    tokenizer_hash = tokenizer_sha256(tokenizer)
    prompts = [tokenizer.render_for_completion({
        "messages": [*case["messages"], {"role": "assistant", "content": case["answer"]}],
    }, max_tokens=None) for case in cases]
    prompt_hashes = [hashlib.sha256(json.dumps(
        prompt, separators=(",", ":"),
    ).encode("ascii")).hexdigest() for prompt in prompts]
    reference_logits = _evaluate_prefixes(reference_model, prompts, device)
    reference_backend = reference_model.attention_backend
    vocabulary_size = reference_logits[0].numel()
    if args.top_k > vocabulary_size:
        raise ValueError(f"--top-k exceeds checkpoint vocabulary size {vocabulary_size}")
    del reference_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    candidates = args.candidate or (["bfloat16"] if device.type == "cuda" else ["float32"])
    report = {
        "schema_version": 1, "status": "measurement_only",
        "source": args.source, "model_tag": args.model_tag, "step": args.step,
        "checkpoint_id": reference_id, "tokenizer_sha256": tokenizer_hash,
        "run_id": (reference_meta.get("run_identity") or {}).get("run_id"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
        "suite_sha256": suite_hash, "suite_case_count": len(all_cases),
        "selected_case_ids": [case["id"] for case in cases],
        "reference": {"compute_dtype": "float32", "strict_fp32": True,
                      "device": str(device), "attention_backend": reference_backend},
        "protocol": {"prefix": "fixed_eval gold-history assistant prefix; one next-token position per case",
                     "top_k": args.top_k, "small_reference_margin_logit": args.small_margin,
                     "kl_direction": "KL(reference FP32 || candidate) over full vocabulary",
                     "tie_break": "ascending token ID", "generation_scoring": False,
                     "requested_attention_backend": backend,
                     "fp8_tensorwise": "existing tensorwise FP8 Linear compute; weights remain in checkpoint precision"},
        "candidates": {},
    }
    for variant in candidates:
        candidate_dtype = "bfloat16" if variant == "fp8_tensorwise" else variant
        try:
            policy = resolve_precision_policy(device, candidate_dtype)
        except (ValueError, RuntimeError) as error:
            report["candidates"][variant] = {"status": "unsupported", "reason": str(error)}
            continue
        if variant == "fp8_tensorwise" and device.type != "cuda":
            report["candidates"][variant] = {"status": "unsupported", "reason": "FP8 tensorwise compute requires CUDA"}
            continue
        model = None
        try:
            model, candidate_tokenizer, metadata = load_model(
                args.source, device, phase="eval", model_tag=args.model_tag, step=args.step,
                attention_backend=backend, precision_policy=policy,
            )
            if metadata["checkpoint_id"] != reference_id or tokenizer_sha256(candidate_tokenizer) != tokenizer_hash:
                raise ValueError("candidate checkpoint or tokenizer identity differs from reference")
            fp8_layers = _fp8_tensorwise_compute(model) if variant == "fp8_tensorwise" else 0
            actual_logits = _evaluate_prefixes(model, prompts, device)
            rows = []
            for case, prompt, digest, ref, actual in zip(
                    cases, prompts, prompt_hashes, reference_logits, actual_logits, strict=True):
                rows.append({"case_id": case["id"], "prompt_sha256": digest,
                             "prompt_tokens": len(prompt),
                             **compare_logits(ref, actual, top_k=args.top_k,
                                              small_margin=args.small_margin)})
            report["candidates"][variant] = {
                "status": "measured", "precision_policy": policy.as_dict(),
                "attention_backend": model.attention_backend,
                "backend_matches_reference": model.attention_backend == reference_backend,
                "fp8_tensorwise_linear_count": fp8_layers,
                "summary": summarize_pairs(rows, top_k=args.top_k), "rows": rows,
            }
        except Exception as error:
            report["candidates"][variant] = {
                "status": "failed", "reason": f"{type(error).__name__}: {error}",
            }
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if not any(item["status"] == "measured" for item in report["candidates"].values()):
        report["status"] = "no_measured_candidate"
    elif any(item["status"] == "failed" for item in report["candidates"].values()):
        report["status"] = "partial_technical_failure"
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_attention_backend_argument(parser)
    parser.add_argument("--source", choices=("base", "sft", "rl"), required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--suite-sha256", required=True)
    parser.add_argument("--candidate", action="append", choices=VARIANTS, default=[])
    parser.add_argument("--device", help="CPU, MPS or a CUDA device such as cuda:0; default auto")
    parser.add_argument("--max-cases", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--small-margin", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    report = run(args)
    _write_report(args.output, report, overwrite=args.overwrite)
    print(args.output)
    return 0 if report["status"] == "measurement_only" else 2


if __name__ == "__main__":
    sys.exit(main())
