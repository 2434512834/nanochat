"""Disposable process for one actual Attention backend kernel probe."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

import torch

from nanochat.flash_attention import resolve_preflighted_attention_backend


_DTYPES = {
    "torch.float32": torch.float32,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
}


def probe(spec: dict) -> dict:
    """Run exactly one explicit candidate and report before the process exits."""
    stage = "validate"
    try:
        dtype = _DTYPES[spec["dtype"]]
        device = torch.device(spec["device"])
        if device.type == "cuda":
            torch.cuda.set_device(device)
        name = spec["backend"]
        if name == "auto":
            raise ValueError("an isolated worker requires an explicit Attention backend")
        stage = "probe"
        windows = [tuple(window) for window in spec["window_sizes"]]
        backend, preflight = resolve_preflighted_attention_backend(
            device, dtype, spec["head_dim"], spec["n_head"],
            spec["n_kv_head"], windows, requested=name,
            sequence_len=spec.get("sequence_len"),
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return {"status": "ok", "pid": os.getpid(), "backend": backend.name,
                "checked_windows": preflight["windows"]}
    except Exception as error:
        if "failed load" in str(error):
            stage = "load"
        # Do not touch CUDA after any failed kernel call. The launcher collects
        # this CPU-only report, then discards the entire worker process.
        return {"status": "error", "pid": os.getpid(), "stage": stage,
                "type": type(error).__name__, "message": str(error),
                "traceback": traceback.format_exc(limit=8)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    report = probe(spec)
    staged = args.result.with_name(args.result.name + ".tmp")
    staged.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(staged, args.result)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
