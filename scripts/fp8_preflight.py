"""Run real nanochat FP8 GEMMs in an isolated process per local CUDA device."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from nanochat.common import resolve_precision_policy
from nanochat.fp8 import Float8Linear
from nanochat.gpu_profiles.fp8 import eligible_linear
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser


def inventory(model, batch, chunk=0):
    rows = batch * model.config.sequence_len
    if rows <= 0 or chunk < 0:
        raise ValueError("Invalid batch or loss chunk size")
    shapes = {}
    for name, layer in model.named_modules():
        if not eligible_linear(layer, name):
            continue
        sizes = {rows}
        if name == "lm_head" and 0 < chunk < rows:
            sizes = {chunk, rows % chunk} - {0}
        for m in sorted(sizes):
            if m % 16:
                raise ValueError(f"{name}: dWeight reduction dimension M={m} must be divisible by 16")
            shapes.setdefault((m, layer.in_features, layer.out_features), []).append(name)
    if not shapes:
        raise ValueError("No FP8 eligible Linear layers")
    return shapes


def run_case(m, k, n, device, dtype, case, trace):
    # Use the production autograd function, including its layout transforms and scaling.
    layer = Float8Linear(k, n, bias=False, device=device, dtype=torch.float32)
    x = torch.randn(m, k, device=device, dtype=dtype, requires_grad=True)
    if case == "zero":
        x.detach().zero_()
    if case == "strided":
        grad = torch.randn(m, 2 * n, device=device, dtype=dtype)[:, ::2]
    else:
        grad = torch.randn(m, n, device=device, dtype=dtype)
    e4, e5 = torch.float8_e4m3fn, torch.float8_e5m2
    expected = [("forward", m, k, n, e4, e4), ("grad_input", m, n, k, e5, e4),
                ("grad_weight", n, m, k, e5, e4)]
    scaled_mm = torch._scaled_mm

    def checked(a, b, **kwargs):
        op, rows, inner, cols, left, right = expected[len(trace)]
        record = dict(op=op, a=list(a.shape), b=list(b.shape), stride_a=list(a.stride()),
                      stride_b=list(b.stride()), dtype_a=str(a.dtype), dtype_b=str(b.dtype),
                      fast_accum=kwargs["use_fast_accum"])
        trace.append(record)
        if (a.shape != (rows, inner) or b.shape != (inner, cols)
                or a.stride() != (inner, 1) or b.stride() != (1, inner)
                or a.dtype != left or b.dtype != right or kwargs["use_fast_accum"] != (op == "forward")):
            raise RuntimeError(f"Unexpected FP8 layout or precision: {record}")
        out = scaled_mm(a, b, **kwargs)
        torch.cuda.synchronize(device)
        if out.shape != (rows, cols) or out.dtype != dtype:
            raise RuntimeError(f"{op}: wrong output shape or dtype")
        lo, hi = torch.aminmax(out)
        if not torch.isfinite(torch.stack((lo, hi))).all().item():
            raise RuntimeError(f"{op}: nonfinite result")
        if case == "zero" and op != "grad_input":
            if lo.item() != 0 or hi.item() != 0:
                raise RuntimeError(f"{op}: expected zero result")
        elif lo.item() == hi.item():
            raise RuntimeError(f"{op}: constant result for random operands")
        record["passed"] = True
        return out

    with patch.object(torch, "_scaled_mm", checked):
        output = layer(x)
        dx, dw = torch.autograd.grad(output, (x, layer.weight), grad)
    torch.cuda.synchronize(device)
    if len(trace) != 3 or dx.shape != x.shape or dw.shape != layer.weight.shape:
        raise RuntimeError("Incomplete FP8 forward/backward path")


def probe(args, report):
    rank = report["local_rank"]
    if rank >= torch.cuda.device_count():
        raise RuntimeError(f"No visible CUDA device for local rank {rank}")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    name = torch.cuda.get_device_name(device)
    sm = torch.cuda.get_device_capability(device)
    report.update(gpu=name, capability=sm)
    if args.require_h100 and ("H100" not in name.upper() or sm != (9, 0)):
        raise RuntimeError(f"Expected H100 SM90, found {name} SM{sm}")
    if sm < (8, 9) or not hasattr(torch, "_scaled_mm"):
        raise RuntimeError("FP8 requires SM89+ and torch._scaled_mm")
    policy = resolve_precision_policy(device, args.compute_dtype or "auto", strict_fp32=args.strict_fp32)
    if policy.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Expected BF16 or FP16 compute")
    vocab = args.probe_vocab_size
    if vocab is None:
        from nanochat.tokenizer import get_tokenizer
        vocab = get_tokenizer().get_vocab_size()
    model = preview_model(args, vocab, policy.dtype_name)
    shapes = inventory(model, args.device_batch_size, args.loss_chunk_size)
    report.update(vocab=vocab, compute_dtype=str(policy.dtype), batch=args.device_batch_size,
                  sequence_length=model.config.sequence_len, depth=args.depth)
    torch.manual_seed(1729)
    cases = [(16, 128, 128, "zero", []), (32, 128, 256, "strided", [])]
    cases.extend((*shape, "training", modules) for shape, modules in shapes.items())
    for m, k, n, case, modules in cases:
        item = dict(case=case, m=m, k=k, n=n, modules=modules, gemms=[])
        report["cases"].append(item)
        print(f"[FP8 rank {rank}] {name} {case} M={m} K={k} N={n}", flush=True)
        run_case(m, k, n, device, policy.dtype, case, item["gemms"])
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)


def main(argv=None):
    parser = base_parser()
    parser.add_argument("--require-h100", action="store_true")
    parser.add_argument("--probe-vocab-size", type=int, help="Standalone test only, bypass tokenizer loading")
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.fp8 or args.fp8_recipe != "tensorwise":
        parser.error("Expected --fp8 with tensorwise scaling")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    args.report_dir.mkdir(parents=True, exist_ok=True)
    path = args.report_dir / f"rank-{rank}.json"
    report = dict(local_rank=rank, torch_version=str(torch.__version__), cuda=torch.version.cuda,
                  passed=False, cases=[])
    try:
        probe(args, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[FP8 rank {rank}] passed={report['passed']} report={path}", flush=True)


if __name__ == "__main__":
    main()
