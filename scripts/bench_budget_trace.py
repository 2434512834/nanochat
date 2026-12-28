"""WSL/CUDA phase attribution for the LCCC budget benchmark."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from scripts.bench_budget_ab import B, T

PHASES = ['data', 'forward', 'backward', 'optimizer']
WARM, N, TRACE = 40, 100, 30


def analyze(events):
    launches = {e['args']['correlation']:e['ts'] for e in events
                if e.get('cat') in ('cuda_runtime', 'cuda_driver') and 'correlation' in e['args']}
    gpu = sorted((e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')),
                 key=lambda e:e['ts'])
    def mark(e):
        return '::spin_kernel(' in e['name']
    markers = [i for i,e in enumerate(gpu) if mark(e)]
    assert len(markers) == TRACE*4+1, len(markers)
    rows = {name:Counter() for name in PHASES}
    for j,(lo,hi) in enumerate(zip(markers,markers[1:])):
        row = rows[PHASES[j%4]]
        cursor = gpu[lo]['ts'] + gpu[lo]['dur']
        end = gpu[hi]['ts']
        row['span'] += end-cursor
        for e in gpu[lo+1:hi+1]:
            ts = e['ts']
            gap = max(0.,ts-cursor)
            row['gap'] += gap
            launch = launches.get(e['args'].get('correlation'))
            if launch is not None:
                row['pre_submit'] += min(gap,max(0.,launch-cursor))
            else:
                row['uncorrelated_gap'] += gap
            if mark(e):
                break
            finish = min(end,ts+e['dur'])
            row['active'] += max(0.,finish-max(cursor,ts))
            if e['cat']=='kernel':
                row['kernels'] += 1
                row['kernel_sum'] += e['dur']
            if 'Memcpy HtoD' in e['name']:
                row['h2d'] += e['dur']
            cursor = max(cursor,finish)
    for row in rows.values():
        assert abs(row['span']-row['gap']-row['active']) < 1
    return {k:{m:v/TRACE/(1 if m=='kernels' else 1000) for m,v in r.items()} for k,r in rows.items()}


def trial(stage, mode):
    import numpy as np
    import torch
    from nanochat.training_routes.mixed_optimizer import mixed_optimizer
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import get_tokenizer
    from nanochat.prefetch import memory_limits, ring_capacity
    from scripts.chat_sft_core import ConversationPacker,training_batches
    seed=123
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    root=Path(os.environ['NANOCHAT_BASE_DIR'])/'converted/lccc'
    tok=get_tokenizer()
    cfg=GPTConfig(n_layer=4,n_head=4,n_kv_head=4,n_embd=256,sequence_len=T,
                  vocab_size=tok.get_vocab_size(),compute_dtype='bfloat16')
    with torch.device('cuda'):
        model=GPT(cfg)
    model.init_weights()
    model.configure_attention_backend(torch.device('cuda'),'sdpa')
    opt=mixed_optimizer(model, lr=1e-4)
    os.environ.pop('NANOCHAT_PREFETCH_BATCHES',None)
    if stage=='sft':
        import pyarrow.parquet as pq
        file=sorted((root/'train').glob('*.parquet'))[0]
        texts=next(pq.ParquetFile(file).iter_batches(batch_size=32768,columns=['text'])).column(0).to_pylist()
        def render(text):
            ids=[tok.get_bos_token_id()]+tok.encode(text)[:T]
            return ids,[0]+[1]*(len(ids)-1)
        if mode=='cap8':
            os.environ['NANOCHAT_PREFETCH_BATCHES']='8'
        packer=ConversationPacker(texts,render,tok.get_bos_token_id(),T+1,B,buffer_size=64,repeat=True,seed=seed)
        loader=training_batches(packer,'cuda',include_document_ids=False,track_regions=False)
    else:
        from nanochat.prefetch import prefetch, DEFAULT_BATCHES
        loader=prefetch(tok,B,T,split='train',data_dir=root,device='cuda',buffer_size=128,shuffle_seed=seed,
                        capacity=ring_capacity(memory_limits()[0],1),batches=WARM+N+TRACE,
                        slots=8 if mode=="cap8" else DEFAULT_BATCHES)
    losses=[]
    def step(mark):
        x,y,*_=next(loader)
        opt.zero_grad(set_to_none=True)
        mark()
        loss=model(x,y)
        losses.append(loss.detach())
        mark()
        loss.backward()
        mark()
        opt.step()
        mark()
    for _ in range(WARM):
        step(lambda:None)
    ev=[torch.cuda.Event(enable_timing=True) for _ in range(N*4+1)]
    for e in ev:
        e.record()
    torch.cuda.synchronize()
    timings=[]
    events=iter(ev)
    def stamp():
        next(events).record()
        timings.append((time.perf_counter(),time.thread_time()))
    stamp()
    for _ in range(N):
        step(stamp)
    torch.cuda.synchronize()
    wall=(time.perf_counter()-timings[0][0])*1000/N
    host=np.diff(np.array(timings),axis=0).reshape(N,4,2).mean(axis=0)*1000
    elapsed=np.array([a.elapsed_time(b) for a,b in zip(ev,ev[1:])]).reshape(N,4).mean(axis=0)
    def marker():
        torch.cuda._sleep(1000)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        marker()
        for _ in range(TRACE):
            step(marker)
        torch.cuda.synchronize()
    loader.close()
    values=torch.stack(losses).float().cpu().numpy()
    assert np.isfinite(values).all()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'trace.json'
        prof.export_chrome_trace(str(path))
        trace=analyze(json.loads(path.read_bytes())['traceEvents'])
    for i,k in enumerate(PHASES):
        trace[k].update(event_ms=elapsed[i],host_ms=host[i,0],host_cpu_ms=host[i,1])
    return dict(stage=stage,mode=mode,wall_ms=wall,phases=trace,
                loss_sha=hashlib.sha256(values.tobytes()).hexdigest())


def driver(out):
    with Path(out).open('x') as stream:
        pairs=[('sft','auto'),('sft','cap8'),('base','cap8'),('base','auto')]
        for r in range(3):
            for stage,mode in (pairs if r%2==0 else pairs[::-1]):
                log=subprocess.check_output([sys.executable,'-m','scripts.bench_budget_trace',stage,mode],
                                            text=True)
                row=json.loads(log.splitlines()[-1])
                print(json.dumps(dict(round=r+1,**row)),file=stream,flush=True)
                print(r+1,stage,mode,round(row['wall_ms'],3),row['loss_sha'][:8],flush=True)


if __name__=='__main__':
    if len(sys.argv)==3:
        print(json.dumps(trial(*sys.argv[1:])))
    else:
        driver(sys.argv[1])
