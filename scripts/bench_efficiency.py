"""Matched single-GPU comparisons on nanochat's native GPT paths.

Run in WSL with CUDA_VISIBLE_DEVICES=0. Small seeded token batches exercise
kernels and optimizer behavior. These measurements do not estimate model quality.
"""

import argparse
import gc
import json
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import cosine_similarity

from nanochat.gpt import GPT, GPTConfig
from nanochat.mx_quant import pack_inference_weights
from scripts.bench_dense_zh import difference, digest, flat, gpu_samples
from scripts.bench_moe_speed import _configure_mode

CASES = {
    "attention": ("sdpa-math", "fa2-torch"),
    "ffn": ("standard", "plain"),
    "moe": ("local", "grouped"),
    "mx": ("fake-mx", "packed-mx"),
}
BATCH = 2
SEQUENCE = 128
VOCAB = 512
SEED = 20261226


def configuration(case, dtype="bfloat16"):
    if case not in CASES:
        raise ValueError("Unknown benchmark case")
    return GPTConfig(
        sequence_len=SEQUENCE,
        vocab_size=VOCAB,
        n_layer=1,
        n_head=4,
        n_kv_head=2,
        n_embd=128,
        ffn_hidden_dim=256,
        embedding_precision="C",
        compute_dtype=dtype,
        experts=4 if case == "moe" else 0,
        expert_top_k=2 if case == "moe" else 1,
        expert_hidden_dim=128 if case == "moe" else None,
        mx_qat=case == "mx",
    )


def initial_state(case):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = GPT(configuration(case))
        model.init_weights()
        for name, p in model.named_parameters():
            if name.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, std=0.02)
        return model.state_dict()


def build(case, candidate, state, device, *, dtype="bfloat16"):
    model = GPT(configuration(case, dtype))
    model.init_weights()
    model.load_state_dict(state)
    model.to(device)
    backend = "fa2-torch" if candidate and case == "attention" else "sdpa"
    if model.configure_attention_backend(device, backend) != backend:
        raise RuntimeError("Unexpected attention backend")
    _configure_mode(model, "grouped" if case == "moe" and candidate else "local", BATCH, device)
    if case == "mx":
        model.eval()
        if candidate and not pack_inference_weights(model):
            raise RuntimeError("Expected packed FFN projections")
        return model, None
    return model.train(), mixed_optimizer(model, lr=1e-4, weight_decay=0.0)


def step(model, optimizer, batch):
    if optimizer is None:
        with torch.inference_mode():
            return model(batch[:, :-1])
    optimizer.zero_grad(set_to_none=True)
    loss = model(batch[:, :-1], batch[:, 1:])
    loss.backward()
    optimizer.step()
    return loss.detach()


def checked_vector(tensors):
    x = flat(tensors).cpu()
    if not x.isfinite().all() or not 0 < x.double().norm().item() < float("inf"):
        raise FloatingPointError("Nonfinite or zero diagnostic vector")
    return x


def audit(model, optimizer, batch):
    """Outside the timer, compare forward, all gradients, actual updates and optimizer moments."""
    if optimizer is None:
        return {"logits": checked_vector([step(model, optimizer, batch)])}
    parameters = [p for p in model.parameters() if p.requires_grad]
    before = flat(parameters)
    loss = step(model, optimizer, batch)
    if any(p.grad is None for p in parameters):
        raise RuntimeError("Missing trainable parameter gradient")
    result = {
        "loss": checked_vector([loss]),
        "gradient": checked_vector(p.grad for p in parameters),
        "update": checked_vector([flat(parameters) - before]),
    }
    for section in ("attn", "mlp"):
        result[section] = checked_vector(
            p.grad for p in getattr(model.transformer.h[0], section).parameters()
        )
    # AdamW has one moment pair per parameter. Muon stores a whole matrix
    # group's stacked moments on its first parameter.
    adamw = [p for group in optimizer.param_groups if group["kind"] == "adamw" for p in group["params"]]
    muon = [group["params"][0] for group in optimizer.param_groups if group["kind"] == "muon"]
    for keys, owners in ((("exp_avg", "exp_avg_sq"), adamw),
                         (("momentum_buffer", "second_momentum_buffer"), muon)):
        for key in keys:
            result[key] = checked_vector(optimizer.state[p][key] for p in owners)
    return result


def compare(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("Incompatible captures")
    result = {}
    for k, x in reference.items():
        y = candidate[k]
        if not x.isfinite().all() or not y.isfinite().all():
            raise FloatingPointError("Nonfinite comparison")
        stats = difference(y, x)
        if k == "loss":
            stats.update(reference=x.item(), candidate=y.item())
        else:
            stats.update(
                cosine=cosine_similarity(x.double(), y.double(), dim=0).item(),
                reference_norm=x.double().norm().item(),
                candidate_norm=y.double().norm().item(),
            )
        result[k] = stats
    return result


def numeric(case, state, batches, device):
    traces = []
    for candidate in (False, True):
        model, optimizer = build(case, candidate, state, device)
        with kernel(case, candidate):
            traces.append([audit(model, optimizer, batch) for batch in batches[:2]])
    # For MX the oracle uses regular FP32 FFN weights to separate quantization
    # error from the exact fake-MX / packed-MX equivalence check.
    ref_case = "ffn" if case == "mx" else case
    oracle, optimizer = build(ref_case, False, state, device, dtype="float32")
    if case == "mx":
        oracle.eval()
        optimizer = None
    with sdpa_kernel(SDPBackend.MATH):
        fp32 = audit(oracle, optimizer, batches[0])
    results = []
    for a, b in zip(*traces, strict=True):
        stats = compare(a, b)
        if case == "mx":
            torch.testing.assert_close(a["logits"], b["logits"], rtol=0, atol=0)
        else:
            # Keep the existing attention benchmark's loss and gradient gates.
            if stats["loss"]["max_abs"] >= 0.001 or stats["gradient"]["cosine"] <= 0.99:
                raise ArithmeticError(f"{case} failed matched accuracy check: {stats}")
        results.append(stats)
    return {"paired_steps": results, "first_step_vs_fp32": compare(fp32, traces[1][0])}


def kernel(case, candidate):
    # Native GQA inference deliberately promotes its inner attention to FP32.
    math_path = case == "mx" or (case == "attention" and not candidate)
    return sdpa_kernel(SDPBackend.MATH if math_path else SDPBackend.FLASH_ATTENTION)


def trial(case, candidate, state, batches, samples):
    gc.collect()
    device = batches.device
    model, optimizer = build(case, candidate, state, device)
    storage = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    with kernel(case, candidate):
        for batch in batches[:2]:
            step(model, optimizer, batch)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        start.record()
        for batch in batches[2:]:
            output = step(model, optimizer, batch)
        end.record()
        end.synchronize()
        wall_end, cpu_end = time.perf_counter(), time.process_time()
        peak = torch.cuda.max_memory_allocated(device)
        elapsed = start.elapsed_time(end)
        if not output.isfinite().all() or elapsed <= 0:
            raise FloatingPointError("Invalid timing or final output")
    utilization = [value for t, value, _ in samples if wall_start <= t <= wall_end]
    count = len(batches) - 2
    return {
        "step_ms": elapsed / count,
        "tokens_s": 1000 * BATCH * SEQUENCE * count / elapsed,
        "cpu_pct": 100 * (cpu_end - cpu_start) / (wall_end - wall_start),
        "gpu_pct": median(utilization) if utilization else None,
        "gpu_samples": len(utilization),
        "peak_bytes": peak,
        "state_bytes": storage,
        "wall_ms": (wall_end - wall_start) * 1000,
    }


def run(steps, rounds):
    if not 2 <= steps <= 128 or not 2 <= rounds <= 6:
        raise ValueError("Use 2–128 timed steps and 2–6 rounds for this short probe")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        raise RuntimeError("Select physical device 0 only for matched nvidia-smi samples")
    torch.manual_seed(SEED)
    batches = torch.randint(
        VOCAB, (steps + 2, BATCH, SEQUENCE + 1), generator=torch.Generator().manual_seed(SEED)
    )
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "steps": steps,
        "rounds": rounds,
        "warmup": 2,
        "batch": BATCH,
        "seed": SEED,
        "data_sha256": digest(batches.numpy().tobytes()),
        "cases": {},
    }
    batches = batches.cuda()
    with gpu_samples() as samples:
        for case, names in CASES.items():
            state = initial_state(case)
            row = {
                "config": asdict(configuration(case)),
                "audit": numeric(case, state, batches, batches.device),
                "trials": {name: [] for name in names},
            }
            for i in range(rounds):
                for candidate in [False, True] if i % 2 == 0 else [True, False]:
                    row["trials"][names[candidate]].append(trial(case, candidate, state, batches, samples))
            report["cases"][case] = row
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = run(args.steps, args.rounds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
