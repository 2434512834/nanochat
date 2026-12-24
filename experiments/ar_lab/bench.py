"""Serial reference vs. length-bucketed candidate scoring on one untouched native checkpoint."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.reasoning.phrases import rank
from .phrases import rank as serial


def compare(model, tok, batch, repetitions):
    prompt = "请照原文选择相符的一句。材料已寄出，尚未签收。" * repetitions
    prefix = tok.render_next_turn(prompt)
    end = tok.encode_special("<|assistant_end|>")
    choices = [tok.encode(f"材料{i}已寄出，尚未签收。")+[end] for i in range(8)]
    count = sum(map(len, choices))

    def measure(fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        ranked = fn(model, prefix, choices)
        torch.cuda.synchronize()
        return ranked, time.perf_counter()-start, torch.cuda.max_memory_allocated()/2**20

    methods = {"serial": serial, "batch": lambda m,p,a: rank(m,p,a,batch_size=batch),
               "shared": lambda m,p,a: rank(m,p,a,batch_size=batch,reuse_prefix=True)}
    outputs = {key: measure(fn)[0] for key,fn in methods.items()}
    original, optimized, shared = ({r["ids"]: r["logp"] for r in outputs[key]} for key in methods)
    if original.keys() != optimized.keys() or original.keys() != shared.keys():
        raise ValueError("Lost a candidate")
    runs = {name: [] for name in methods}
    for i in range(6):
        for name in (list(methods) if i%2 == 0 else list(reversed(methods))):
            runs[name].append(measure(methods[name])[1:])
    result = {}
    for name, times in runs.items():
        seconds, mib = map(median, zip(*times))
        result[name] = dict(seconds=seconds, peak_mib=mib, scored_tokens_s=count/seconds)
    return dict(prefix=len(prefix), lengths=list(map(len, choices)), batch_size=batch,
                max_abs_logp_delta=max(abs(v-optimized[k]) for k,v in original.items()),
                same_order=list(original)==list(optimized), same_top=next(iter(original))==next(iter(optimized)),
                shared_max_abs_logp_delta=max(abs(v-shared[k]) for k,v in original.items()),
                shared_same_order=list(original)==list(shared),
                shared_same_top=next(iter(original))==next(iter(shared)),
                timings=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--source-step", type=int, required=True)
    args = p.parse_args()
    model, tok, meta = build_model(args.source_dir,args.source_step,torch.device("cuda"),"eval",
                                  attention_backend="sdpa")
    for repetitions in (1, 10):
        for batch in (1, 4, 8):
            row = compare(model, tok, batch, repetitions)
            print(json.dumps(dict(checkpoint=meta["checkpoint_id"], **row), allow_nan=False), flush=True)
