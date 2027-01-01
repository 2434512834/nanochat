"""Offline native GPT conversion, reload, validation and quick experiments.

Use compare --with-benchmark --source CHECKPOINT_DIR --step STEP --artifact DIR
to report held-out quality, peak memory and throughput for the same checkpoint.
Pass --split final for release evaluation and --device cuda for GPU measurements.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import torch
from nanochat.agent.inference import offline
from nanochat.common import resolve_precision_policy
from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint
from nanochat.quantization import (
    QuantizationConfig,
    capabilities,
    artifact,
    ptq,
    validation,
)
from nanochat.quantization.linear import convert, selection, Packed
from nanochat.quantization.cache import make_cache

ROOT = Path(__file__).resolve().parents[1] / "eval/fixtures/quantization"


def source(args, c):
    dev = torch.device(args.device)
    return build_model(
        args.source,
        args.step,
        dev,
        "eval",
        attention_backend="sdpa",
        precision_policy=resolve_precision_policy(dev, c.compute_dtype),
    )


def backends(model):
    return {
        k: dict(execution=m.actual, reason=m.reason)
        for k, m in model.named_modules()
        if isinstance(m, Packed)
    }


def evaluation_partitions():
    development = ptq.corpus_identities(ROOT / "development.jsonl", "development")
    final = ptq.corpus_identities(ROOT / "final.jsonl", "final")
    ptq.require_disjoint(development, final, description="development vs final")
    return {"development": development, "final": final}


def check_calibration_partitions(calibration):
    partitions = evaluation_partitions()
    for split, evidence in partitions.items():
        ptq.require_disjoint(calibration, evidence, description=f"calibration vs {split}")
    return ptq.evaluation_binding(partitions)


def require_evaluation_binding(saved, current):
    if saved is None:
        raise ValueError("Missing historical evaluation binding; re-export from the source checkpoint")
    artifact.validate_evaluation_binding(saved)
    for key, value in current.items():
        if saved[key] != value:
            raise ValueError(f"Evaluation binding mismatch: {key}")


@torch.inference_mode()
def signature(model, tok, c, prompt, steps):
    device = model.get_device()
    policy = model.context_policy
    bos = tok.get_bos_token_id()
    if prompt is None:
        ids = tok.encode("你好，请介绍一下自己。", prepend=bos)
        if len(ids) >= policy.runtime_max_len:
            ids = [bos]
    else:
        ids = tok.encode(prompt, prepend=bos)
    policy.check_sequence_len(len(ids), model=model, purpose="deployment probe")
    decode_steps = min(steps, policy.runtime_max_len - len(ids))
    policy.check_request(len(ids), decode_steps, model=model)
    cache = make_cache(model, 1, len(ids) + max(0, decode_steps - 1), c.kv_cache_dtype)
    x = torch.tensor([ids], device=device)
    out = []
    h = hashlib.sha256()
    for _ in range(max(1, decode_steps)):
        logits = model(x, kv_cache=cache, logits_mode="last")[:, -1]
        if not logits.isfinite().all():
            raise ValueError("Nonfinite inference")
        h.update(logits.float().cpu().contiguous().numpy().tobytes())
        if decode_steps:
            x = logits.argmax(-1, keepdim=True)
            out.append(x.item())
    return dict(
        probe_mode="generation" if decode_steps else "prefill",
        prompt_tokens=len(ids),
        requested_steps=steps,
        tokens=out,
        text=tok.decode(out),
        logits_sha256=h.hexdigest(),
        backends=backends(model),
    )


def prepare(args, c, model, tok, meta):
    frozen = {}
    if c.qat_enabled:
        if c.weight_dtype == "e4m3":
            raise ValueError("FP8 training scales are not weight-only export scales")
        state = load_optimizer_checkpoint(
            args.source, args.step, torch.device(args.device)
        )["quantization"]
        if (
            state["config"] != json.loads(artifact.dump(c.document()))
            or state["completed"] != args.step
            or args.step < c.fake_from
        ):
            raise ValueError("QAT export configuration or stage mismatch")
        if c.freeze_from and args.step >= c.freeze_from:
            frozen = {k: (v["scale"], v["zero"]) for k, v in state["observers"].items()}
            if set(frozen) != set(selection(model, c)):
                raise ValueError("Incomplete frozen observers")
        c = replace(c, method="rtn", qat_enabled=False)
    if not c.enabled:
        return c, {}, None, None
    calibration = None
    binding = None
    inputs = None
    if c.method != "rtn" or args.calibration:
        tokens, calibration = ptq.samples(
            args.calibration or ROOT / "calibration.jsonl",
            tok,
            c,
            length=min(model.config.sequence_len, model.context_policy.runtime_max_len, 256),
        )
        binding = check_calibration_partitions(calibration)
        inputs = ptq.capture(model, tokens)
    return c, convert(model, c, inputs, frozen), calibration, binding


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "inspect",
            "calibrate",
            "convert",
            "verify",
            "benchmark",
            "compare",
            "search",
            "sensitivity",
            "gate",
        ),
    )
    for key in (
        "source",
        "artifact",
        "config",
        "calibration",
        "output",
        "report",
        "thresholds",
        "before",
        "after",
    ):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--expected")
    p.add_argument("--prompt", help="Explicit prompt for the deployment probe")
    p.add_argument("--split", choices=("development", "final"), default="development")
    p.add_argument("--reference-dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--lengths", type=int, nargs="+", default=[128])
    p.add_argument("--batches", type=int, nargs="+", default=[1])
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--candidates", type=Path, nargs="+")
    p.add_argument("--with-benchmark", action="store_true",
                   help="Include isolated before/after benchmarks in an artifact comparison")
    return p.parse_args()


@torch.no_grad()
def run(a):
    c = QuantizationConfig.read(a.config) if a.config else QuantizationConfig()
    device = torch.device(a.device)
    if a.action == "inspect":
        return dict(config=c.document(), **capabilities(a.device))
    if a.action == "gate":
        from eval.strict import read

        return validation.gates(*(read(p) for p in (a.before, a.after, a.thresholds)))
    if a.steps < 1:
        raise ValueError("Require generation tokens")
    if a.action in ("search", "sensitivity"):
        if a.split != "development":
            raise ValueError("Never search on final")
        return search(a, c)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    if a.artifact:
        if a.action not in ("verify", "benchmark", "compare") or a.config:
            raise ValueError("Conflicting artifact flags")
        model, tok, c, meta = artifact.load(a.artifact, device, a.expected, return_manifest=True)
        identity = meta["source_checkpoint_id"]
    else:
        model, tok, meta = source(a, c)
        identity = meta["checkpoint_id"]
        if a.action == "calibrate":
            tokens, data = ptq.samples(
                a.calibration or ROOT / "calibration.jsonl",
                tok,
                c,
                length=min(256, model.config.sequence_len, model.context_policy.runtime_max_len),
            )
            binding = check_calibration_partitions(data)
            get = ptq.capture(model, tokens)
            return dict(
                data=data,
                evaluation_binding=binding,
                layers={
                    k: ptq.statistics(get(k))
                    for k in selection(model, c)
                    if k != "transformer.wte"
                },
            )
        c, layers, calibration, binding = prepare(a, c, model, tok, meta)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    report = dict(
        load_seconds=time.monotonic() - start,
        source=identity,
        config=c.document(),
        size=validation.size(model),
        memory=validation.memory(device),
    )
    if a.action == "convert":
        if not c.enabled or a.output is None:
            raise ValueError("Enable PTQ and specify a new output directory")
        report.update(signature(model, tok, c, a.prompt, a.steps))
        report.update(
            manifest=artifact.publish(
                a.output, model, tok, meta, c, layers, calibration, evaluation_binding=binding,
            ),
            layers=layers,
        )
    elif a.action == "verify":
        if not a.artifact:
            raise ValueError("Provide --artifact without any source")
        report.update(signature(model, tok, c, a.prompt, a.steps))
    elif a.action == "benchmark":
        report["trials"] = [
            validation.benchmark(model, c, b, n, a.steps, a.repeats, a.warmup)
            for b in a.batches
            for n in a.lengths
        ]
    elif a.action == "compare":
        tokens, split = ptq.samples(ROOT / (a.split + ".jsonl"), tok, c, a.split)
        other = "final" if a.split == "development" else "development"
        other_evidence = ptq.corpus_identities(ROOT / (other + ".jsonl"), other)
        ptq.require_disjoint(split, other_evidence, description=f"{a.split} vs {other}")
        current_binding = ptq.evaluation_binding({a.split: split, other: other_evidence})
        if a.artifact:
            raw_report = (a.artifact / "report.json").read_bytes()
            if hashlib.sha256(raw_report).hexdigest() != meta["files"]["report.json"]:
                raise ValueError("Artifact report differs from its manifest")
            quant_report = json.loads(raw_report)
            calibration = quant_report["calibration"]
            if calibration is not None and not isinstance(calibration, dict):
                raise ValueError("Invalid artifact calibration provenance")
            if (calibration.get("sha256") if isinstance(calibration, dict) else None) != meta["calibration_sha256"]:
                raise ValueError("Artifact calibration identity differs from its manifest")
            if c.method in ("gptq", "awq", "smoothquant") and calibration is None:
                raise ValueError("Artifact is missing calibration provenance")
            binding = meta.get("evaluation_binding")
        if calibration is not None:
            require_evaluation_binding(binding, current_binding)
            if calibration.get("tokenizer") != split["tokenizer"]:
                raise ValueError("Calibration tokenizer differs from evaluation tokenizer")
            ptq.require_disjoint(calibration, split, description=f"calibration vs {a.split}")
            ptq.require_disjoint(calibration, other_evidence, description=f"calibration vs {other}")
        reference_config = QuantizationConfig(compute_dtype=a.reference_dtype)
        ref, rtok, rm = source(a, reference_config)
        if (
            rm["checkpoint_id"] != identity
            or rtok.to_snapshot_bytes() != tok.to_snapshot_bytes()
        ):
            raise ValueError("Unpaired comparison")
        baseline, logits = validation.measure(ref, rtok, tokens)
        if a.split == "final":
            report["reference_tasks"] = validation.tasks(ref, rtok)
        del ref
        from nanochat.common import apply_precision_policy

        apply_precision_policy(resolve_precision_policy(device, c.compute_dtype))
        quality, _ = validation.measure(model, tok, tokens, logits, c.kv_cache_dtype)
        report.update(reference=baseline, reference_dtype=reference_config.compute_dtype,
                      quality=quality, split=split, evaluation_binding=current_binding)
        if a.split == "final":
            report["tasks"] = validation.tasks(model, tok)
    report["backends"] = backends(model)
    if a.artifact or a.action == "convert":
        report["file_bytes"] = sum(
            f.stat().st_size for f in (a.artifact or a.output).iterdir()
        )
    return report


def search(a, c):
    ref, tok, _ = source(a, QuantizationConfig())
    tokens, split = ptq.samples(ROOT / "development.jsonl", tok, c, "development")
    final = ptq.corpus_identities(ROOT / "final.jsonl", "final")
    ptq.require_disjoint(split, final, description="development vs final")
    search_binding = ptq.evaluation_binding({"development": split, "final": final})
    baseline, logits = validation.measure(ref, tok, tokens)
    configs = (
        [replace(c, target_modules=(name,), overrides={}) for name in selection(ref, c)]
        if a.action == "sensitivity"
        else [QuantizationConfig.read(p) for p in a.candidates]
    )
    del ref
    rows = []
    dev = torch.device(a.device)
    for cfg in configs:
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        start = time.monotonic()
        model, tok, meta = source(a, cfg)
        effective, layers, calibration, binding = prepare(a, cfg, model, tok, meta)
        if calibration is not None:
            require_evaluation_binding(binding, search_binding)
        quality, _ = validation.measure(
            model, tok, tokens, logits, effective.kv_cache_dtype
        )
        perf = validation.benchmark(
            model, effective, 1, a.lengths[0], a.steps, a.repeats, a.warmup
        )
        rows.append(
            dict(
                split="development",
                config=cfg.document(),
                bpb=quality["bpb"],
                quality=quality,
                layers=layers,
                bytes=validation.size(model)["persistent"],
                peak=perf.get("peak", perf["rss_peak"]),
                decode=perf["decode"],
                elapsed=time.monotonic() - start,
            )
        )
        del model
    return dict(
        data=split, reference=baseline, rows=rows, pareto=validation.pareto(rows)
    )


def comparison_benchmarks(args):
    common = [sys.executable, "-m", "scripts.quantize", "benchmark",
              "--device", args.device, "--steps", str(args.steps),
              "--warmup", str(args.warmup), "--repeats", str(args.repeats),
              "--lengths", *map(str, args.lengths), "--batches", *map(str, args.batches)]
    baseline = ["--source", str(args.source), "--step", str(args.step)]
    candidate = ["--artifact", str(args.artifact)]
    if args.expected:
        candidate.extend(["--expected", args.expected])
    results = {}
    with tempfile.TemporaryDirectory() as directory:
        for name, flags in (("reference", baseline), ("candidate", candidate)):
            report = Path(directory) / (name + ".json")
            if name == "reference" and args.reference_dtype != "float32":
                config = Path(directory) / "reference.yaml"
                config.write_bytes(artifact.dump(QuantizationConfig(compute_dtype=args.reference_dtype).document()))
                flags.extend(["--config", str(config)])
            subprocess.run(common + flags + ["--report", str(report)], check=True)
            results[name] = json.loads(report.read_bytes())
    return results


def main():
    offline()
    a = cli()
    benchmarks = None
    if a.with_benchmark:
        if a.action != "compare" or not a.source or not a.artifact or a.config:
            raise ValueError("--with-benchmark requires compare with --source and --artifact")
        if a.expected is None:
            a.expected = artifact.sha(a.artifact / "manifest.json")
    report = run(a)
    if a.with_benchmark:
        benchmarks = comparison_benchmarks(a)
    if benchmarks is not None:
        if any(result["source"] != report["source"] for result in benchmarks.values()):
            raise ValueError("Benchmark checkpoint differs from the quality comparison")
        if any(trial.get("status") == "UNSUPPORTED"
               for result in benchmarks.values() for trial in result["trials"]):
            raise ValueError("Benchmark dimensions exceed the model context policy")
        report["benchmarks"] = benchmarks
    raw = artifact.dump(report).decode()
    if a.report:
        with a.report.open("x", encoding="utf8") as f:
            print(raw, file=f)
    else:
        print(raw)
    if a.action == "gate" and not all(report.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
