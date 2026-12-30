"""Compare QSA/DSA BF16 training paths on A100 or A800.

Each case starts from identical weights and tokens. Results contain raw repeat
measurements as well as medians; no candidate is promoted automatically.
Run with torchrun to exercise DDP on multiple SM80 GPUs.
"""

import argparse
import gc
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from nanochat.gpt import GPT, GPTConfig


CASES = {"qsa": ("reference", "compact", "triton", "triton_blocks"),
         "dsa": ("compact", "indexed")}


def shape(value):
    try:
        length, batch = (int(part) for part in value.split(":"))
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("shape must be LENGTH:BATCH") from error
    if length < 128 or batch < 1 or length % 4:
        raise argparse.ArgumentTypeError("length must be >=128 and divisible by 4; batch must be positive")
    return length, batch


def model_config(route, backend, length):
    common = dict(sequence_len=length, vocab_size=512, n_embd=256, n_head=4,
                  compute_dtype="bfloat16", window_pattern="L")
    if route == "qsa":
        # The architecture requires three recurrent layers before QSA readout.
        return GPTConfig(**common, n_layer=4, n_kv_head=2, qsa_budget=128,
                         qsa_attention_backend="triton" if backend == "triton_blocks" else backend)
    return GPTConfig(**common, n_layer=1, n_kv_head=4, dsa_top_k=32,
                     dsa_index_heads=4, dsa_index_dim=32)


def make_model(route, backend, length, batch, initial, device):
    model = GPT(model_config(route, backend, length)).to(device)
    model.load_state_dict(initial)
    model.configure_attention_backend("cuda", "sdpa")
    if route == "qsa" and backend == "triton_blocks":
        model.transformer.h[-1].attn.block_layout = True
    if route == "dsa" and backend == "indexed":
        from nanochat.attention.indexed_train import enable_indexed_training
        enable_indexed_training(model, batch, length)
    return model


def relative_l2(actual, reference):
    diff = actual.float() - reference.float()
    return float(diff.double().norm() / reference.float().double().norm().clamp_min(1e-12))


def snapshot(model, x, targets):
    model.train()
    logits = model(x)
    output = logits.detach().float().cpu()
    del logits
    loss = model(x, targets=targets)
    loss.backward()
    if not model.transformer.h[-1].attn.c_proj.weight.grad.count_nonzero():
        raise RuntimeError("Sparse attention probe has zero gradient")
    gradients = {name: p.grad.detach().float().cpu().clone()
                 for name, p in model.named_parameters() if p.grad is not None}
    return output, gradients, float(loss.detach())


def errors(actual, reference):
    a_out, a_grad, a_loss = actual
    r_out, r_grad, r_loss = reference
    if a_grad.keys() != r_grad.keys():
        raise ValueError("Gradient parameter sets differ between backends")
    squared, baseline, max_abs = 0., 0., 0.
    for name in r_grad:
        delta = (a_grad[name] - r_grad[name]).double()
        squared += float(delta.square().sum())
        baseline += float(r_grad[name].double().square().sum())
        max_abs = max(max_abs, float(delta.abs().max()))
    return dict(forward_relative_l2=relative_l2(a_out, r_out),
                forward_max_abs=float((a_out-r_out).abs().max()),
                gradient_relative_l2=(squared / max(baseline, 1e-24)) ** .5,
                gradient_max_abs=max_abs, loss_abs=abs(a_loss-r_loss))


def update(model, optimizer, x, targets):
    optimizer.zero_grad(set_to_none=True)
    loss = model(x, targets=targets)
    loss.backward()
    optimizer.step()
    return loss.detach()


def maximum_across_ranks(value, device):
    if dist.is_initialized():
        item = torch.tensor(value, device=device, dtype=torch.float64)
        dist.all_reduce(item, op=dist.ReduceOp.MAX)
        return float(item)
    return float(value)


def measure(route, backend, length, batch, initial, x, targets, args, device, world):
    repeats = []
    for _ in range(args.repeats):
        torch.cuda.empty_cache()
        model = make_model(route, backend, length, batch, initial, device)
        if world > 1:
            model = DistributedDataParallel(model, device_ids=[device.index])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        torch.cuda.reset_peak_memory_stats(device)
        times, losses = [], []
        for step in range(args.warmup + args.steps):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            loss = update(model, optimizer, x, targets)
            end.record()
            end.synchronize()
            elapsed = maximum_across_ranks(start.elapsed_time(end), device)
            if step >= args.warmup:
                times.append(elapsed)
                losses.append(float(loss))
        peak_allocated = maximum_across_ranks(torch.cuda.max_memory_allocated(device), device)
        peak_reserved = maximum_across_ranks(torch.cuda.max_memory_reserved(device), device)
        repeats.append(dict(step_ms=median(times), losses=losses,
                            tokens_per_second=world * batch * length * 1000 / median(times),
                            peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                            finite_loss=all(torch.isfinite(torch.tensor(losses)).tolist())))
        del optimizer, model
        gc.collect()
    return dict(repeats=repeats, median_step_ms=median(r["step_ms"] for r in repeats),
                median_tokens_per_second=median(r["tokens_per_second"] for r in repeats),
                median_peak_allocated_bytes=median(r["peak_allocated_bytes"] for r in repeats),
                median_peak_reserved_bytes=median(r["peak_reserved_bytes"] for r in repeats),
                finite_loss=all(r["finite_loss"] for r in repeats))


def run_case(route, backend, length, batch, initial, x, targets, reference, args, device, world):
    model = make_model(route, backend, length, batch, initial, device)
    observed = snapshot(model, x, targets)
    numeric = errors(observed, reference)
    del model, observed
    gc.collect()
    torch.cuda.empty_cache()
    performance = measure(route, backend, length, batch, initial, x, targets, args, device, world)
    numeric_ok = (numeric["forward_relative_l2"] <= args.max_relative_l2
                  and numeric["gradient_relative_l2"] <= args.max_relative_l2)
    return dict(status="ok" if numeric_ok and performance["finite_loss"] else "review",
                numerics=numeric, performance=performance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", action="append", type=shape,
                        help="Per-GPU LENGTH:BATCH; default 512:4, 2048:2, 8192:1")
    parser.add_argument("--route", action="append", choices=CASES,
                        help="Repeat to select QSA and/or DSA (default both)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-relative-l2", type=float, default=.03)
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-non-sm80-smoke", action="store_true",
                        help="Developer smoke only; results cannot qualify A100/A800")
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 1 or args.repeats < 3 or args.max_relative_l2 <= 0:
        parser.error("Need >=1 warmup and step, >=3 repeats, and a positive error bound")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("CUDA BF16 is required")
    local_rank, world = int(os.getenv("LOCAL_RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    name, capability = torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device)
    qualified = capability == (8, 0) and ("A100" in name or "A800" in name)
    if not qualified and not args.allow_non_sm80_smoke:
        parser.error(f"A100/A800 SM80 required; observed {name} SM{capability[0]}{capability[1]}")
    if world > 1:
        dist.init_process_group("nccl")
    shapes = args.shape or [(512, 4), (2048, 2), (8192, 1)]
    report = dict(hardware=name, capability=capability, qualified_sm80=qualified,
                  torch=torch.__version__, world_size=world, dtype="bfloat16",
                  warmup=args.warmup, steps=args.steps, repeats=args.repeats,
                  seed=args.seed, shapes=shapes, cases=[])
    for route in args.route or CASES:
        for length, batch in shapes:
            torch.manual_seed(args.seed)
            base = GPT(model_config(route, CASES[route][0], length)).to(device)
            base.init_weights()
            # Standard initialization starts sparse readout projections at zero.
            # Exercise the attention path from the first numerical update.
            torch.nn.init.normal_(base.transformer.h[-1].attn.c_proj.weight, std=.02)
            initial = {name: value.detach().cpu().clone() for name, value in base.state_dict().items()}
            del base
            generator = torch.Generator(device=device).manual_seed(args.seed + length + batch)
            tokens = torch.randint(512, (batch, length + 1), device=device, generator=generator)
            x, targets = tokens[:, :-1], tokens[:, 1:]
            baseline = make_model(route, CASES[route][0], length, batch, initial, device)
            reference = snapshot(baseline, x, targets)
            del baseline
            gc.collect()
            for backend in CASES[route]:
                case = dict(route=route, backend=backend, length=length, batch_per_gpu=batch)
                if route == "dsa" and backend == "indexed" and world > 1:
                    case.update(status="blocked_by_base_train_ddp_policy")
                elif route == "dsa" and backend == "indexed" and capability not in ((8, 0), (8, 9)):
                    case.update(status="unsupported_hardware")
                else:
                    try:
                        case.update(run_case(route, backend, length, batch, initial, x, targets,
                                             reference, args, device, world))
                    except (RuntimeError, ValueError, torch.cuda.OutOfMemoryError) as error:
                        case.update(status="error", error=str(error))
                if local_rank == 0:
                    print(json.dumps(case, ensure_ascii=False), flush=True)
                    report["cases"].append(case)
            del reference, initial, x, targets, tokens
            gc.collect()
    if local_rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(args.output)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
