"""Background load controls for scripts.bench_budget_factors; no production path changes."""
import contextlib
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import threading
import time
from unittest.mock import patch

import torch

from nanochat import stage_prefetch, stage_ring
from nanochat.prefetch import DEFAULT_BATCHES
from nanochat.prefetch_worker import arrays
from scripts.chat_sft_core import training_batches

CTX=mp.get_context("spawn")


def process_producer(ready,stop,count,kind):
    from scripts.bench_budget_factors import corpus, packer
    data=corpus()
    produce(kind,packer(data),ready,stop,count)


def produce(kind,p,ready,stop,count):
    if kind.startswith("sink"):
        # Same snapshots and tensor construction. No socket or queue in any sink mode.
        def drain(source,device,**kwargs):
            origin=time.perf_counter()
            for meta,plan in source:
                if kind!="sink_nopickle":
                    meta=pickle.dumps(meta,protocol=5)
                    meta,plan=pickle.loads(pickle.dumps((meta,plan),protocol=5))
                batch=arrays(plan)
                if kind!="sink_nopickle":
                    pickle.dumps((meta,batch),protocol=5)
                count.value+=1
                ready.set()
                if stop.wait(max(0.,origin+count.value/250-time.perf_counter())):
                    break
            source.close()
            yield from ()
        with patch.object(stage_prefetch,"batches",drain):
            next(training_batches(p,"cpu",include_document_ids=False,track_regions=False),None)
        return
    original=type(p).__next__
    def counted(self):
        if kind=="pin" and count.value==0:
            os.sched_setaffinity(0,{10,11})
        item=original(self)
        count.value+=1
        return item
    # Use the same background producer and shmem writer in both placements.
    with patch.object(type(p),"__next__",counted), patch.object(stage_prefetch,"depth",lambda _: DEFAULT_BATCHES):
        stream=training_batches(p,"cpu",include_document_ids=False,track_regions=False)
        try:
            next(stream)
            ready.set()
            stop.wait()
        finally:
            stream.close()


@contextlib.contextmanager
def background(kind,p):
    count=CTX.RawValue("q",0)
    if kind=="off":
        yield count
        return
    separate=kind in ("process","sink_process")
    ready,stop=(CTX.Event(),CTX.Event()) if separate else (threading.Event(),threading.Event())
    masks={}
    errors=[]
    def target():
        try:
            produce(kind,p,ready,stop,count)
        except BaseException as exc:
            errors.append(exc)
            ready.set()
    if kind=="pin":
        for path in Path("/proc/self/task").iterdir():
            tid=int(path.name)
            try:
                masks[tid]=os.sched_getaffinity(tid)
                os.sched_setaffinity(tid,set(range(10)))
            except ProcessLookupError:
                pass
    task=(CTX.Process(target=process_producer,args=(ready,stop,count,kind)) if separate
          else threading.Thread(target=target))
    task.start()
    try:
        if not ready.wait(30):
            raise RuntimeError("producer start timeout")
        if errors:
            raise errors[0]
        yield count
    finally:
        stop.set()
        task.join(15)
        if kind in ("auto", "pin"):
            stage_ring._shutdown()  # Avoid inherited affinity across trials.
        for tid,mask in masks.items():
            try:
                os.sched_setaffinity(tid,mask)
            except ProcessLookupError:
                pass
        if task.is_alive() or (separate and task.exitcode):
            raise RuntimeError("producer did not exit cleanly")
        if errors:
            raise errors[0]


def setup(kind,data,bench):
    os.environ["NANOCHAT_PREFETCH_BATCHES"]="0"
    stream=bench.stream(bench.packer(data))
    cached=[next(stream)[:2] for _ in range(bench.WARM+bench.N)]
    stream.close()
    torch.cuda.synchronize()
    os.environ.pop("NANOCHAT_PREFETCH_BATCHES")
    if kind=="isolate":
        texts,tok=data
        prepared={text:[tok.get_bos_token_id()]+tok.encode(text)[:bench.T] for text in set(texts)}
        modes=["off","auto","pin","process","sink","sink_process","sink_nopickle","sink_notok"]
    elif kind=="graph":
        modes=["off","auto","graph_off","graph_auto"]
    else:
        raise ValueError(kind)

    def trial(mode):
        graph=mode.startswith("graph_")
        bg=mode.removeprefix("graph_")
        model,opt=bench.model_opt(capturable=kind=="graph")
        p=bench.packer(data,prepared=prepared if bg=="sink_notok" else None)
        losses=[]
        x,y=(t.clone() for t in cached[0])
        for a,b in cached[:bench.WARM]:
            x.copy_(a)
            y.copy_(b)
            losses.append(bench.train(model,opt,x,y).clone())
        torch.cuda.synchronize()
        if graph:
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_loss=bench.train(model,opt,x,y)
        torch.cuda.synchronize()
        with background(bg,p) as counter:
            if bg!="off":
                time.sleep(.12)
            before=counter.value
            cpu=time.process_time()
            start=time.perf_counter()
            for a,b in cached[bench.WARM:]:
                x.copy_(a)
                y.copy_(b)
                if graph:
                    g.replay()
                    loss=static_loss
                else:
                    loss=bench.train(model,opt,x,y)
                losses.append(loss.clone())
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            cpu=time.process_time()-cpu
            produced=counter.value-before
        if bg!="off":
            assert produced>0 or before >= DEFAULT_BATCHES
        return dict(**bench.metrics(losses,elapsed),background=produced,rate=produced/elapsed,cpu_s=cpu)
    return modes,trial
