"""Offline geometry and memory planning, or explicit evaluation of trained lengths."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from eval import context_curriculum as probes
from eval.zh_context import summaries
from nanochat.training_routes.admission import parse_training_row
from scripts.zh_curriculum import publish_file


def resources(config, length, settings, profile):
    """Single-device planning estimates, not measured memory or an admission pass."""
    import torch
    from nanochat.engine import KVCache
    from nanochat.gpt import GPT
    from nanochat.training_routes.context_extension import extension_config

    budget = int(settings["devices_gib"][profile] * 2**30 * (1 - settings["reserve_fraction"]))
    extended = length > config.sequence_len
    row = dict(length=length, available_bytes=budget, checkpoint_length=config.sequence_len,
               runtime="NOT VERIFIED", training="NOT VERIFIED", inference="NOT VERIFIED",
               understanding="NOT VERIFIED", requires_extension=extended)
    try:
        candidate = (extension_config(config, length, settings["extension_rope"])
                     if extended else replace(config))
        with torch.device("meta"):
            model = GPT(candidate)
            kv = KVCache(1, candidate.n_kv_head, length, candidate.attention_head_dim,
                         candidate.n_layer, "meta", model.compute_dtype, **model.kv_cache_options())
    except (ValueError, NotImplementedError) as exc:
        return dict(row, configuration="BLOCKED", reason=str(exc))
    params = sum(p.numel() for p in model.parameters())
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    buffers = sum(t.numel() * t.element_size() for t in model.buffers())
    cache = sum(t.numel() * t.element_size() for t in (kv.k_cache, kv.v_cache))
    # Estimate replicated FP32 AdamW with two moments and gradient. Does not
    # predict Muon, ZeRO, recomputation, kernel workspace or activation peaks.
    training = 16 * params + buffers
    inference = weights + buffers + cache
    row.update(configuration="IMPLEMENTED", rope_mode=candidate.rope_mode,
               parameter_bytes=weights, buffer_bytes=buffers, kv_bytes=cache,
               adamw_static_bytes=training, inference_static_bytes=inference,
               training_estimate_over_budget=training > budget,
               inference_estimate_over_budget=inference > budget)
    if extended:
        row["inference"] = "BLOCKED"
        row["reason"] = "Requires an extended checkpoint. No runtime length override."
    return row


def extension_args(length, cfg, data):
    """Arguments consumed by scripts.cpt_train after --source-dir, --source-step and --output-dir."""
    folder = data / f"long{length}"
    short = data / "short"
    args = [f"--extend-context-to={length}", f"--extension-rope={cfg['extension_rope']}",
            f"--steps={cfg['extension_steps']}", f"--seed={cfg['checks']['seed']}",
            f"--train={folder / 'train.jsonl'}", f"--validation={folder / 'val.jsonl'}",
            f"--replay={short / 'train.jsonl'}", f"--replay-validation={short / 'val.jsonl'}",
            f"--replay-fraction={cfg['replay_fraction']}", "--require-full-length",
            "--example-storage=disk", "--cuda-graph=off"]
    for split in ("train", "validation", "replay", "replay_validation"):
        window, overlap = (2048, 0) if split.startswith("replay") else (length, 256)
        args.extend(["--corpus-context", split, str(window), str(overlap)])
    return args


def evaluate(a, cfg, planned):
    import torch
    from nanochat.checkpoint_manager import build_model, tokenizer_sha256
    from nanochat.engine import Engine
    from nanochat.model_config import bind_model_config, parse_model_config

    checks = cfg["checks"]
    lengths = sorted({2048, a.length})
    for length in lengths:
        info = planned[length]
        if (info["configuration"] == "BLOCKED" or info["requires_extension"]
                or info["inference_estimate_over_budget"]):
            raise ValueError(f"Preflight blocked this checkpoint at {length}: {info}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the configured hardware profiles")
    free, total = torch.cuda.mem_get_info()
    reserve = int(total * cfg["reserve_fraction"])
    if free - reserve < max(planned[n]["inference_static_bytes"] for n in lengths):
        raise ValueError("Insufficient currently free VRAM for model and KV estimate")
    model, tok, meta = build_model(a.checkpoint_dir, a.step, torch.device("cuda"), "eval",
                                   attention_backend=a.attention_backend)
    if bind_model_config(parse_model_config(meta, require_digest=True)) != bind_model_config(a.model_config):
        raise ValueError("Checkpoint differs from preflight geometry")
    digest = tokenizer_sha256(tok)
    baseline = {}
    if a.baseline:
        previous = parse_training_row(a.baseline.read_bytes())
        if previous["tokenizer"] != digest or previous["checks"] != checks:
            raise ValueError("Context baseline has a different tokenizer or probe protocol")
        baseline = previous["levels"]
        if not baseline or max(map(int, baseline)) > a.length:
            raise ValueError("Baseline contains a longer or missing level")
        lengths = sorted(set(lengths) | set(map(int, baseline)))
    engine = Engine(model, tok)
    with torch.inference_mode():
        levels = {str(n): probes.measure(engine, tok, n, checks) for n in lengths}
        reviews = list(summaries(engine, tok, a.length, cfg["summary_budget"], checks))
    failures = probes.judge(levels, baseline, checks)
    training = meta.get("stage_training", {})
    if training.get("objective") == "cpt":
        probes.check_exposure(training.get("exposure"), checks["min_full_fraction"], failures)
    return dict(checkpoint_id=meta["checkpoint_id"], tokenizer=digest, levels=levels, checks=checks,
                baseline_checkpoint_id=previous["checkpoint_id"] if a.baseline else None,
                failures=failures, summary_review=reviews, summary_quality="NOT VERIFIED",
                device=torch.cuda.get_device_name(), backend=model.attention_backend, mode="free")


def main(argv=None):
    from nanochat.model_config import load_model_config_json

    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=("plan", "evaluate"))
    p.add_argument("--config", type=Path, default=Path("runs/zh_context.json"))
    p.add_argument("--profile", choices=("4060ti", "3090", "a800"), required=True)
    p.add_argument("--model-config", type=Path, help="Exported model config or checkpoint metadata")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--length", type=int)
    p.add_argument("--attention-backend", help="Default: FA2 on supported dense CUDA checkpoints")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    cfg = parse_training_row(a.config.read_bytes())
    probes.validate_checks(cfg["checks"])
    lengths = cfg["lengths"]
    if (any(type(n) is not int or n < 2048 for n in lengths) or sorted(set(lengths)) != lengths
            or not lengths or lengths[0] != 2048 or not 0 <= cfg["reserve_fraction"] < 1
            or not 0 < cfg["replay_fraction"] < 1 or cfg["extension_steps"] < 1
            or not 1 <= cfg["summary_budget"] < 2048):
        p.error("Expected increasing lengths starting at 2048 and valid resource and training settings")
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.action == "evaluate":
        if (not a.checkpoint_dir or a.step is None or a.step < 0 or a.length not in lengths
                or a.model_config):
            p.error("evaluate requires --checkpoint-dir, --step and one configured --length")
        a.model_config = a.checkpoint_dir / f"meta_{a.step:06d}.json"
    elif not a.model_config:
        p.error("plan requires --model-config")
    a.model_config = load_model_config_json(a.model_config)
    planned = {n: resources(a.model_config, n, cfg, a.profile) for n in lengths}
    if a.action == "plan":
        for n, row in planned.items():
            if (row["configuration"] != "BLOCKED" and row["requires_extension"]
                    and not row["training_estimate_over_budget"]):
                row["cpt_args"] = extension_args(n, cfg, a.data)
        report = dict(profile=a.profile, levels=planned, checks=cfg["checks"],
                      estimate_only=True, excludes=["activations", "workspaces", "hybrid state", "allocator"])
    else:
        report = evaluate(a, cfg, planned)
    publish_file(a.output, report)
    print(json.dumps(dict(output=str(a.output), failures=report.get("failures")), ensure_ascii=False))
    if report.get("failures"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
