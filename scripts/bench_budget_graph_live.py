"""Compare ordinary dispatch and CUDA Graph with actual LCCC CPU production and H2D."""
import os
import random
import json
import time
from itertools import chain
from pathlib import Path

import torch

from scripts import bench_budget_factors as bench


def trial(data,mode):
    capture=mode.startswith("graph_")
    depth=mode.removeprefix("graph_")
    os.environ.pop("NANOCHAT_PREFETCH_BATCHES",None)
    if depth=="d8":
        os.environ["NANOCHAT_PREFETCH_BATCHES"]="8"
    model,opt=bench.model_opt(capturable=True)
    pack=bench.packer(data)
    source=bench.stream(pack)
    losses=[]
    waits=[]
    try:
        started = time.perf_counter()
        first = next(source)
        first_wait = time.perf_counter() - started
        x, y = (torch.empty_like(tensor) for tensor in first[:2])
        batches = chain((first,), source)
        for i in range(bench.WARM + bench.N):
            if i==bench.WARM:
                torch.cuda.synchronize()
                if capture:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        static_loss=bench.train(model,opt,x,y)
                torch.cuda.synchronize()
                before=type(pack).produced
                start=time.perf_counter()
            t=time.perf_counter()
            a,b,*_=next(batches)
            waits.append(time.perf_counter()-t if i else first_wait)
            x.copy_(a)
            y.copy_(b)
            if capture and i>=bench.WARM:
                graph.replay()
                loss=static_loss
            else:
                loss=bench.train(model,opt,x,y)
            losses.append(loss.clone())
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        produced=type(pack).produced-before
    finally:
        source.close()
    return dict(**bench.metrics(losses,elapsed),produced=produced,
                next_ms=sum(waits[bench.WARM:])*1000/bench.N)


def main():
    while bench.others():
        time.sleep(2)
    data=bench.corpus()
    bench.VOCAB=data[1].get_vocab_size()
    modes=["auto","d8","graph_auto","graph_d8"]
    rng=random.Random(44)
    output = Path("outputs/budget_graph_live.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as out:
        for r in range(4):
            if r%2==0:
                rng.shuffle(modes)
            for mode in (modes if r%2==0 else modes[::-1]):
                row=dict(round=r+1,mode=mode,**bench.exclusive(lambda m:trial(data,m),mode))
                print(json.dumps(row),file=out,flush=True)
                print(r+1,mode,round(row["tps"]),row["sha"][:8],flush=True)


if __name__=="__main__":
    main()
