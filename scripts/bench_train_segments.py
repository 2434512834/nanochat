"""Compare training segmentation without resetting history or changing loss."""
import argparse
import gc
import json
from pathlib import Path

import torch

from nanochat.attention import RECURRENT, VENDORS
from nanochat.attention.gdn import GatedDeltaNet
from scripts.bench_attention import build_case, measure


def cases(name, length):
    yield "default"
    if name in RECURRENT or name == "gdn+qsa":
        yield from ("outer64", "whole", "whole_no_recompute")
        if name == "gdn+qsa" and length == 512:
            yield from ("serial64", "serial_whole")


def compare(name, length, repeats):
    model, tokens, train, base = build_case(name, length)
    ref = None
    for mode in cases(name, length):
        for block in model.transformer.h:
            attn = block.attn
            if isinstance(attn, GatedDeltaNet):
                attn.parallel_stride = {"default": 256, "outer64": 64}.get(mode, length)
                if mode.startswith("serial"):
                    attn.parallel_stride = None
                    attn.serial_stride = 64 if mode == "serial64" else length
        stats = measure(train, repeats)
        loss = train().item()
        grad = model.transformer.h[0].attn.c_proj.weight.grad.detach().float().flatten()
        if ref is None:
            ref = (loss, grad.clone())
        cosine = torch.nn.functional.cosine_similarity(grad, ref[1], dim=0).item()
        if abs(loss - ref[0]) > 0.005 or not cosine > 0.99:
            raise RuntimeError((name, mode, loss, ref[0], cosine))
        row = dict(**base, mode=mode, loss=loss, grad_cos=cosine,
                   tps=2000 * length / stats["ms"], **stats)
        print(length, name, mode, round(row["tps"]), round(row["peak_MiB"]), flush=True)
        yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 2048])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("train_segments.json"))
    args = parser.parse_args()
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  repeats=args.repeats, rows=[])
    for length in args.lengths:
        for name in ("mha", "gqa-2", "gqa-4", "mla", *VENDORS):
            gc.collect()
            torch.cuda.empty_cache()
            for row in compare(name, length, args.repeats):
                report["rows"].append(row)
                args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
