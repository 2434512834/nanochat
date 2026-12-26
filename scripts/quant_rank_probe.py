"""Local rank replica smoke test. Does not enable distributed QAT."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import torch
from torch import distributed as dist
from nanochat.quantization import QuantizationConfig
from nanochat.quantization.linear import convert
from scripts.quantize import source


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if int(os.environ.get("WORLD_SIZE", 1)) < 2:
        p.error("Expected at least two torchrun workers")
    cuda = args.device == "cuda"
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl" if cuda else "gloo")
    try:
        c = QuantizationConfig(
            enabled=True,
            method="rtn",
            weight_dtype="int4",
            backend="fused" if cuda else "reference",
            compute_dtype="bfloat16" if cuda else "float32",
        )
        model, tok, meta = source(args, c)
        info = convert(model, c)
        state = hashlib.sha256()
        for key, t in model.state_dict().items():
            state.update(key.encode())
            state.update(
                t.detach()
                .reshape(-1)
                .cpu()
                .contiguous()
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
        with torch.no_grad():
            output = model(torch.arange(8, device=args.device)[None])
        if not torch.isfinite(output).all():
            raise ValueError("Nonfinite output")
        records = [None] * dist.get_world_size()
        dist.all_gather_object(
            records, (c.document(), meta["checkpoint_id"], len(info), state.hexdigest())
        )
        if any(v != records[0] for v in records):
            raise ValueError("Mismatched rank state")
        reference = output.clone()
        dist.broadcast(reference, src=0)
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        dist.barrier()
        if dist.get_rank() == 0:
            with args.output.open("x") as f:
                json.dump(
                    dict(
                        world_size=len(records),
                        backend=dist.get_backend(),
                        record=records[0],
                    ),
                    f,
                    indent=2,
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
