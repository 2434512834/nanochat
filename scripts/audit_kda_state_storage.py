"""Change only the destination dtype of the saved chunk entrance state in a FLA pass."""

import argparse
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.overrides import TorchFunctionMode

from scripts.audit_kda_internals import case


class StateAllocation(TorchFunctionMode):
    def __init__(self, key, shape):
        self.key = key
        self.shape = shape
        self.hits = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func is torch.Tensor.new_empty and args[0] is self.key and args[1:] == self.shape:
            self.hits += 1
            kwargs["dtype"] = torch.float32
        return func(*args, **kwargs)


def run(length, chunk, dtype):
    kda = import_module("fla.ops.kda")
    fwd = import_module("fla.ops.kda.chunk_fwd")
    operation, store = kda.chunk_kda, fwd.chunk_gated_delta_rule_fwd_h
    allocations = []

    def saved(*args, **kwargs):
        return operation(*args, **kwargs, disable_recompute=True)

    def state_probe(**kwargs):
        k, v = kwargs["k"], kwargs["u"]
        b, t, heads, width = k.shape
        shape = (b, (t + chunk - 1) // chunk, heads, width, v.size(-1))
        if dtype == torch.float32:
            mode = StateAllocation(k, shape)
            with mode:
                h, innovation, final = store(**kwargs)
            assert mode.hits == 1
        else:
            h, innovation, final = store(**kwargs)
        assert h.dtype == dtype and h.shape == shape
        allocations.append(h.nbytes)
        return h, innovation, final

    with patch.object(kda, "chunk_kda", saved), patch.object(fwd, "chunk_gated_delta_rule_fwd_h", state_probe):
        with TemporaryDirectory() as tmp:
            result = case(length, chunk, torch.bfloat16, Path(tmp))
    assert allocations and len(set(allocations)) == 1
    return dict(length=length, chunk=chunk, saved_dtype=str(dtype), saved_bytes=allocations[0],
                forward=result["forward"], final=result["final"], gradients=result["gradients"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        for length in (65, 129):
            for chunk in (32, 64):
                for dtype in (torch.bfloat16, torch.float32):
                    print(json.dumps(run(length, chunk, dtype), allow_nan=False), file=stream, flush=True)
