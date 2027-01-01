"""Same bounded serialized channel with a thread or spawn process as producer."""
import json
import multiprocessing as mp
import os
import pickle
import threading
import time
from pathlib import Path

import torch
from nanochat.stage_prefetch import Transfer
from scripts import bench_budget_factors as bench
from scripts.chat_sft_core import training_batches


def worker(out,slots):
    p=bench.packer(bench.corpus())
    source=training_batches(p,"cpu",include_document_ids=False,track_regions=False)
    try:
        for _ in range(bench.WARM+bench.N):
            slots.acquire()
            x,y,*_=next(source)
            out.send_bytes(pickle.dumps((x.numpy(),y.numpy()),protocol=5))
    finally:
        source.close()
        out.close()


def trial(mode):
    ctx=mp.get_context("spawn")
    model,opt=bench.model_opt()
    os.environ.pop("NANOCHAT_PREFETCH_BATCHES",None)
    transfer=Transfer("cuda")
    os.environ["NANOCHAT_PREFETCH_BATCHES"]="0"
    reader,writer=ctx.Pipe(duplex=False)
    slots=ctx.Semaphore(8)
    agent=ctx.Process if mode=="process" else threading.Thread
    task=agent(target=worker,args=(writer,slots))
    losses=[]
    waits=[]
    torch.cuda.synchronize()
    begin=time.perf_counter()
    task.start()
    if mode=="process":
        writer.close()
    try:
        for i in range(bench.WARM+bench.N):
            if i==bench.WARM:
                torch.cuda.synchronize()
                start=time.perf_counter()
            tick=time.perf_counter()
            if not reader.poll(30):
                raise RuntimeError("producer timeout")
            arrays=pickle.loads(reader.recv_bytes())
            slots.release()
            x,y=transfer(tuple(torch.from_numpy(v) for v in arrays))
            waits.append(time.perf_counter()-tick)
            losses.append(bench.train(model,opt,x,y))
        torch.cuda.synchronize()
        end=time.perf_counter()
    finally:
        reader.close()
        task.join(10)
    assert not task.is_alive() and not getattr(task,"exitcode",0)
    return dict(**bench.metrics(losses,end-start),incl_s=end-begin,
                next_ms=sum(waits[bench.WARM:])*1000/bench.N)


def main():
    while bench.others():
        time.sleep(2)
    bench.VOCAB=bench.corpus()[1].get_vocab_size()
    output = Path("outputs/budget_transport.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as out:
        for r in range(4):
            for mode in (("thread","process") if r%2==0 else ("process","thread")):
                row=dict(round=r+1,mode=mode,**bench.exclusive(trial,mode))
                print(json.dumps(row),file=out,flush=True)
                print(r+1,mode,round(row["tps"]),row["sha"][:8],flush=True)


if __name__=="__main__":
    main()
