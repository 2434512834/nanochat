"""Characterize a trained model's full vs. cached decode without changing weights."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from advanced_llm.checkpoint import read, record, source_id
from advanced_llm.config import load
from advanced_llm.data import prepare
from advanced_llm.model import build


@torch.inference_mode()
def probe(folder, root):
    r = load(folder / "config.json")
    state, sha = read(folder / f"step-{r.training.steps:06}.json")
    _, _, val, source = prepare(root, r)
    if state["identity"]["source_code"] != source_id(r) or any(
        source[key] != value for key, value in state["identity"]["sources"].items()
    ):
        raise ValueError("Checkpoint or validation source mismatch")
    x = val[0][0, :1].cuda()
    samples = []
    for precision, math_only in (("float32", True), ("bfloat16", True), ("bfloat16", False)):
        model = build(replace(r, training=replace(r.training, precision=precision)), "cuda").eval()
        model.load_state_dict(state["model"])
        with sdpa_kernel(SDPBackend.MATH) if math_only else nullcontext():
            full = model(x)
            cache = model.new_cache()
            parts = [model(a, kv_cache=cache) for a in x[:, :-1].split(r.evaluation.chunk, 1)]
            cached = torch.cat(parts + [model(x[:, -1:], kv_cache=cache)], 1)
            single = model(x, logits_mode="last")
            if (
                cache.get_pos() != x.size(1)
                or not torch.isfinite(full).all()
                or not torch.isfinite(cached).all()
            ):
                raise ValueError("Invalid cache or logits")
            delta = (cached - full).abs()
            disagree = full.argmax(-1) != cached.argmax(-1)
            samples.append(
                dict(
                    dtype=precision,
                    backend="math" if math_only else "auto",
                    tokens=x.numel(),
                    chunk=r.evaluation.chunk,
                    mismatches=int(disagree.sum()),
                    max_abs=float(delta.max()),
                    mean_abs=float(delta.mean()),
                    last_abs=float((single - cached[:, -1:]).abs().max()),
                    last_agrees=bool(single.argmax() == cached[:, -1:].argmax()),
                )
            )
            del full, cached, cache, model, delta, parts
    return dict(
        checkpoint=sha, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), samples=samples
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = probe(args.folder, args.dataset)
    record(args.out, result)
    print(result)
