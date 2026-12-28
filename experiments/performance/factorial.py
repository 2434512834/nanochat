"""Isolate FLA GDN and local QSA contributions to one full optimizer step."""
import json
import statistics
import time
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.attention.gdn import GatedDeltaNet
from nanochat.attention.qsa import QwenSparseAttention
from scripts.bench_attention import build_case


def run(fla_gdn, local_qsa):
    model,tokens,_,_=build_case("gdn+qsa",2048)
    for layer in model.transformer.h:
        attn=layer.attn
        if isinstance(attn,GatedDeltaNet):
            attn.full_sequence_backend="fla" if fla_gdn else None
        elif isinstance(attn,QwenSparseAttention):
            attn.full_sequence_backend="torch" if local_qsa else None
            attn.local_4060_kernels=local_qsa
    optimizer=mixed_optimizer(model, lr=3e-4)
    def step():
        optimizer.zero_grad(set_to_none=True)
        loss=model(tokens[:,:2048],targets=tokens[:,1:2049])
        loss.backward()
        optimizer.step()
        return loss.detach()
    first=float(step())
    for _ in range(4): step()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(20):
        start=time.perf_counter(); loss=step(); torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*1000)
    return dict(fla_gdn=fla_gdn,local_qsa=local_qsa,first_loss=first,
                last_loss=float(loss),median_ms=statistics.median(samples),
                tokens_s=4096000/statistics.median(samples),samples_ms=samples)


if __name__=="__main__":
    rows=[]
    path=Path("outputs/performance_audit/gdn_qsa_factorial.json")
    for fla_gdn,local_qsa in ((False,False),(True,False),(False,True),(True,True)):
        row=run(fla_gdn,local_qsa)
        rows.append(row)
        path.write_text(json.dumps(dict(rows=rows),indent=2))
        print(fla_gdn,local_qsa,round(row["tokens_s"]),flush=True)
