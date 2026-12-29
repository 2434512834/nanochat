"""Inspect detected CPU resources and record actual PyTorch forward/backward kernels."""

import argparse
import json
from pathlib import Path

import torch

from nanochat.cpu_profiles.hardware import detect, peak_rss_bytes
from nanochat.cpu_profiles.probes import attention_probe
from nanochat.cpu_profiles.runtime import admit_native_bf16, apply_strict_cpu_matmul, library_configuration, matmul_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--length", type=int, nargs="+", default=(8, 128, 1024))
    parser.add_argument("--output", type=Path, help="Write JSON separately from oneDNN verbose stdout")
    args = parser.parse_args()
    host = detect()
    if not 1 <= args.threads <= host.thread_budget or min(args.length) < 2:
        parser.error("Threads must fit the host budget and probe lengths must be at least 2")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    apply_strict_cpu_matmul()
    report = {"host": host.as_dict(), "software": library_configuration(),
              "threads": args.threads, "fp32_matmul": matmul_probe()}
    precision = [torch.float32]
    try:
        report["bf16_matmul"] = admit_native_bf16()
        precision.append(torch.bfloat16)
    except RuntimeError as error:
        report["bf16_matmul"] = {"status": "BLOCKED", "reason": str(error)}
    report["attention"] = [
        attention_probe(4, heads, 32, length, route=route, dtype=dtype, layout=layout)
        for dtype in precision for length in args.length for heads in (4, 2, 1)
        for route in ("reference", "grouped" if dtype == torch.float32 else "native-bf16")
        for layout in ("causal", "window", "packed")
    ]
    report["peak_rss_bytes"] = peak_rss_bytes()
    result = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output is None:
        print(result, end="")
    else:
        args.output.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
