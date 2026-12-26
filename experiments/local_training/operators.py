"""Isolated BF16 forward/backward screens. No production backend registration."""
import argparse
import json
import statistics
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.attention.fa2_train import packed_fa2
from nanochat.attention_common import apply_rotary_emb
from nanochat.gpt import norm


def relative(a, b):
    ref = b.detach().float()
    return ((a.detach().float() - ref).norm() / ref.norm().clamp_min(1e-20)).item()


def sample(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)


def benchmark(fn, inputs, ref, seed, args):
    def step():
        y = fn(*inputs)
        return (y, *torch.autograd.grad(y, inputs, seed))

    values = step()
    errors = [relative(a, b) for a, b in zip(values, ref, strict=True)]
    if not all(torch.isfinite(v).all() for v in values):
        raise ArithmeticError("nonfinite output or derivative")
    del values
    timings = []
    for _ in range(args.repeat):
        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps + 1)]
        events[0].record()
        for ev in events[1:]:
            step()
            ev.record()
        events[-1].synchronize()
        timings.append(dict(ms=[a.elapsed_time(b) for a, b in zip(events, events[1:])],
                            extra_bytes=torch.cuda.max_memory_allocated() - before))
    medians = [statistics.median(t["ms"]) for t in timings]
    return dict(status="MEASURED", relative_l2=errors, trials=timings, median_ms=statistics.median(medians))


def dense(kv, length):
    # Two 1-document rows. Varlen gets exactly the same causal sequences.
    tensors = (sample(2, length, 8, 64), *(sample(2, length, kv, 64) for _ in range(2)))
    offsets = torch.arange(3, device="cuda", dtype=torch.int32) * length

    def sdpa(q, k, v):
        k, v = (x.repeat_interleave(8 // kv, 2) if kv != 8 else x for x in (k, v))
        return F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v)),
                                              is_causal=True).transpose(1, 2)

    def forced(backend):
        def run(*xs):
            with sdpa_kernel(backend):
                return sdpa(*xs)
        return run

    def external(*xs):
        from flash_attn import flash_attn_func
        return flash_attn_func(*xs, causal=True)

    return tensors, dict(auto=sdpa, flash=forced(SDPBackend.FLASH_ATTENTION),
                         efficient=forced(SDPBackend.EFFICIENT_ATTENTION), math=forced(SDPBackend.MATH),
                         fa2=external, varlen=lambda *x: packed_fa2(*x, offsets, (-1, -1)))


def fused(length):
    x, w = sample(length, 512), sample(13000, 512)
    w = (w.detach() * 0.02).requires_grad_()
    labels = torch.arange(length, device="cuda") % w.shape[0]
    labels[::5] = -1
    total = (labels != -1).sum()
    weight = torch.ones(512, device="cuda", dtype=x.dtype)

    def rms(a):
        from liger_kernel.ops.rms_norm import LigerRMSNormFunction
        return LigerRMSNormFunction.apply(a, weight, torch.finfo(a.dtype).eps, 0., "llama", False)

    def swiglu(a, b):
        from liger_kernel.ops.swiglu import LigerSiLUMulFunction
        return LigerSiLUMulFunction.apply(a, b)

    def ce(z):
        return F.cross_entropy(15 * torch.tanh(z.float() / 15), labels,
                               ignore_index=-1, reduction="sum") / total

    def liger_ce(z):
        from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction
        # Liger stores derivatives in the logits. Preserve the caller's input.
        return LigerCrossEntropyFunction.apply(z.float(), labels, None, -1, 0., 0., "sum", 15.)[0] / total

    def linear(a, b):
        from liger_kernel.ops.fused_linear_cross_entropy import (
            LigerFusedLinearCrossEntropyFunction,
        )
        return LigerFusedLinearCrossEntropyFunction.apply(
            a, b, labels, None, None, -1, 0., 0., "sum", 15., False, torch.float32)[0] / total

    def apple(a, b):
        from cut_cross_entropy import linear_cross_entropy
        return linear_cross_entropy(a, b, labels, softcap=15., ignore_index=-1,
                                    reduction="sum", filter_eps=None) / total

    yield "rmsnorm", (x,), dict(native=norm, liger=rms)
    yield "swiglu", (sample(length, 1536), sample(length, 1536)), dict(
        native=lambda a, b: F.silu(a) * b, liger=swiglu)
    yield "ce", (sample(length, 13000),), dict(native=ce, liger=liger_ce)
    yield "linear_ce", (x, w), dict(native=lambda a, b: ce(a @ b.T), liger=linear, apple=apple)
    for width in (32, 64):
        angles = torch.randn(1, length, 1, width // 2, device="cuda")
        cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()

        def native(q, k):
            def rotate(a):
                rotated = apply_rotary_emb(a[..., :width], cos, sin)
                return torch.cat((rotated, a[..., width:]), -1) if width < 64 else rotated
            return torch.cat([rotate(q), rotate(k)], 2)

        def rope(q, k):
            from liger_kernel.ops.rope import LigerRopeFunction
            # nanochat rotates by minus theta. Liger expects BHSD.
            y = LigerRopeFunction.apply(q.transpose(1, 2).clone(), k.transpose(1, 2).clone(),
                                        cos.squeeze(2), -sin.squeeze(2), None, 1, width)
            return torch.cat([a.transpose(1, 2) for a in y], 2)

        yield f"rope{width}", (sample(1, length, 8, 64), sample(1, length, 4, 64)), dict(native=native, liger=rope)


def recurrence(length):
    from nanochat.attention.gdn import GatedDeltaNet
    from nanochat.attention.hybrids import GatedDeltaProduct, KimiDeltaAttention
    from nanochat.gpt import GPTConfig
    cfg = GPTConfig(n_head=4, n_kv_head=4, n_embd=256, compute_dtype="bfloat16")
    for cls in (GatedDeltaNet, KimiDeltaAttention, GatedDeltaProduct):
        layer = cls(cfg, 0).cuda()
        torch.nn.init.normal_(layer.taps, std=.1)

        def run(mode):
            def call(x, *params):
                layer.full_sequence_backend = mode
                return layer(x, None, (-1, -1), None)
            return call

        yield cls.__name__, (sample(1, length, 256), *layer.parameters()), dict(
            chunked=run(None), torch=run("torch"), fla=run("fla"))


def run(args):
    torch.manual_seed(42)
    if args.group == "dense":
        cases = ((f"kv{n}", *dense(n, args.length)) for n in (8, 2, 1))
    elif args.group == "fused":
        cases = fused(args.length)
    else:
        cases = recurrence(args.length)
    with args.out.open("x") as f:
        for name, inputs, methods in cases:
            first = next(iter(methods.values()))
            y = first(*inputs)
            seed = torch.randn_like(y) if y.ndim else torch.ones_like(y)
            ref = (y.detach(), *torch.autograd.grad(y, inputs, seed))
            snapshots = [x._version for x in inputs]
            for key, fn in methods.items():
                row = dict(case=name, method=key, length=args.length, gpu=torch.cuda.get_device_name(),
                           torch=torch.__version__, warmup=args.warmup)
                try:
                    row.update(benchmark(fn, inputs, ref, seed, args))
                    if any(x._version != v for x, v in zip(inputs, snapshots)):
                        raise RuntimeError("operator mutated input")
                except (ImportError, RuntimeError, ValueError, TypeError, ArithmeticError, AssertionError) as exc:
                    traceback.print_exc()
                    row.update(status="BLOCKED", error=str(exc))
                print(name, key, row.get("median_ms"), row.get("relative_l2"), row["status"])
                print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("dense", "fused", "recurrent"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=3)
    run(parser.parse_args())
