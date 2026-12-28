"""LCCC-BASE SFT one-factor trials. All changes are isolated to this benchmark."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import subprocess
import threading
import time
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat import stage_ring
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer
from scripts.chat_sft_core import ConversationPacker, training_batches

B,T,WARM,N,SEED=4,256,30,120,123
clock=time.perf_counter


def corpus():
    path=Path(os.environ["NANOCHAT_BASE_DIR"])/"converted/lccc/train"
    file=sorted(path.glob("*.parquet"))[0]
    texts=next(pq.ParquetFile(file).iter_batches(batch_size=32768,columns=["text"])).column(0).to_pylist()
    return texts,get_tokenizer()


def packer(data,rate=0,prepared=None):
    texts,tok=data
    bos=tok.get_bos_token_id()
    def render(item):
        ids=([bos]+tok.encode(item)[:T]) if prepared is None else prepared[item]
        return ids,[0]+[1]*(len(ids)-1)
    class Counted(ConversationPacker):
        produced=0
        last=0.
        def __next__(self):
            if rate:
                delay=self.last+1/rate-clock()
                if delay>0:
                    time.sleep(delay)
                self.last=clock()
            item=super().__next__()
            Counted.produced+=1
            return item
    return Counted(texts,render,bos,T+1,B,buffer_size=64,repeat=True,seed=SEED)


def stream(p):
    return training_batches(p,"cuda",include_document_ids=False,track_regions=False)


def model_opt(capturable=False):
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    cfg=GPTConfig(n_layer=4,n_head=4,n_kv_head=4,n_embd=256,sequence_len=T,
                  vocab_size=VOCAB,compute_dtype="bfloat16")
    with torch.device("cuda"):
        model=GPT(cfg)
    model.init_weights()
    model.configure_attention_backend(torch.device("cuda"),"sdpa")
    opt=mixed_optimizer(model, lr=1e-4)
    return model,opt


def train(model,opt,x,y):
    opt.zero_grad(set_to_none=True)
    loss=model(x,y)
    loss.backward()
    opt.step()
    return loss.detach()


def metrics(losses,elapsed):
    vals=torch.stack(losses).float().cpu().numpy()
    assert np.isfinite(vals).all()
    return dict(tps=B*T*N/elapsed,ms=elapsed*1000/N,loss=float(vals[-1]),
                sha=hashlib.sha256(vals.tobytes()).hexdigest())


def live(mode,data):
    depth,rate,low=0,0,None
    if mode.startswith("d"):
        depth=int(mode[1:])
    elif mode.startswith("r"):
        rate=int(mode[1:])
    elif mode.startswith("water"):
        depth,low=map(int,mode[5:].split("_"))
    os.environ.pop("NANOCHAT_PREFETCH_BATCHES",None)
    if depth or mode=="off":
        os.environ["NANOCHAT_PREFETCH_BATCHES"]=str(depth)
    p=packer(data,rate)
    model,opt=model_opt()
    losses,waits=[],[]
    policy=stage_ring.low_watermark
    if mode.startswith("d"):
        policy=lambda high: high-1
    elif low is not None:
        if not 0 <= low < depth:
            raise ValueError("invalid benchmark watermarks")
        policy=lambda high: low
    with patch.object(stage_ring,"low_watermark",policy):
        loader=stream(p)
        try:
            for i in range(WARM+N):
                if i==WARM:
                    torch.cuda.synchronize()
                    before=type(p).produced
                    start=clock()
                t=clock()
                x,y,*_=next(loader)
                waits.append(clock()-t)
                losses.append(train(model,opt,x,y))
            torch.cuda.synchronize()
            elapsed=clock()-start
            end=type(p).produced
        finally:
            loader.close()
    return dict(**metrics(losses,elapsed),produced=end-before,ahead=end-p.emitted_batches,
                next_ms=1000*np.mean(waits[WARM:]),p95_ms=1000*np.percentile(waits[WARM:],95))


def others():
    info=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    return {int(v.strip()) for v in info.splitlines() if v.strip().isdigit()} - {os.getpid()}


def exclusive(run,mode):
    while True:
        while others():
            time.sleep(3)
        stop=threading.Event()
        busy=set()
        def monitor():
            while not stop.wait(.5):
                busy.update(others())
        observer=threading.Thread(target=monitor)
        observer.start()
        try:
            result=run(mode)
        finally:
            stop.set()
            observer.join()
        busy.update(others())
        if not busy:
            return result
        print("retry",mode,sorted(busy),flush=True)


def experiment(kind,output,rounds):
    while others():
        time.sleep(3)
    global VOCAB
    data=corpus()
    VOCAB=data[1].get_vocab_size()
    if kind=="live":
        modes=["off","auto","d1","d2","d4","d8","d16","d32","r80","r120","r180","water8_2","water16_4"]
        run=lambda m:live(m,data)
    else:
        from scripts.bench_budget_isolation import setup
        modes,run=setup(kind,data,sys.modules[__name__])
    rng=random.Random(44)
    with open(output,"x") as f:
        for r in range(rounds):
            if r%2==0:
                rng.shuffle(modes)
            for mode in (modes if r%2==0 else modes[::-1]):
                row=dict(round=r+1,mode=mode,**exclusive(run,mode))
                print(json.dumps(row),file=f,flush=True)
                print(r+1,mode,round(row["tps"]),row["sha"][:8],flush=True)


if __name__=="__main__":
    experiment(sys.argv[1],sys.argv[2],int(sys.argv[3]))
