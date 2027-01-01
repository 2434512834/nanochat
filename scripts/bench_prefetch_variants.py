"""Run in WSL with python -m scripts.bench_prefetch_variants."""
import json, mmap, os, pickle, random, statistics, time
import numpy as np
from nanochat.prefetch import Ring, HEADER

modes = ['base','pin','gpu','view','raw','sync','event','all']
rounds = 10
depth = 8


def source(shape, i):
    x = np.arange(np.prod(shape), dtype=np.int64).reshape(shape) + i
    return x, x+1, {'step': i, 'offsets': list(range(32))}, [x.astype(np.int32)]


def produce(pipe, mapping, free, ready):
    for shape, mode, count in iter(pipe.recv, None):
        ring = Ring(mapping)
        batches = [source(shape, i) for i in range(16)]
        for i in range(count):
            x,y,state,docs = batches[i%16]
            if mode in ('raw','all'):
                data = pickle.dumps(state,5).ljust(256,bytes(1)) + b"".join((x.data,y.data,docs[0].data))
            else:
                data = pickle.dumps((x,y,state,docs),5)
            os.eventfd_read(free)
            ring.put(data)
            os.eventfd_write(ready,1)


def measure(shape, mode, n):
    pin = mode in ('pin','sync','event','all')
    gpu = mode in ('gpu','sync','event','all')
    raw = mode in ('raw','all')
    ring = Ring(mapping)
    host = [torch.empty((2,*shape),dtype=torch.long,pin_memory=True) for _ in range(2)]
    hd = [torch.empty(shape,dtype=torch.int32,pin_memory=True) for _ in host]
    dev = [t.to('cuda') for t in host]
    dd = [t.to('cuda') for t in hd]
    done = [torch.cuda.Event() for _ in host]
    sent = [torch.cuda.Event() for _ in host]
    out = torch.empty((n+64,3),dtype=torch.long,device='cuda')
    consumer = torch.cuda.current_stream()
    torch.cuda.synchronize()
    writer.send((shape, mode, n+64))
    k = int(np.prod(shape))
    for i in range(n+64):
        if i == 64:
            torch.cuda.synchronize()
            start = time.perf_counter()
        j = i%2
        os.eventfd_read(ready)
        if mode in ('view','all'):
            pos = ring.pos
            length, = HEADER.unpack(ring.read(8))
            size = ring.frame_size(length)
            assert ring.pos+length <= len(mapping)
            data = memoryview(mapping)[ring.pos:ring.pos+length]
            ring.pos = (pos+size)%len(mapping)
        else:
            data,_ = ring.pop()
            os.eventfd_write(free,1)
        if raw:
            state = pickle.loads(data[:256])
            x,y = np.frombuffer(data,np.int64,2*k,256).reshape(2,*shape)
            d = np.frombuffer(data,np.int32,k,256+16*k).reshape(shape)
        else:
            x,y,state,(d,) = pickle.loads(data)
        assert state == {'step': i%16,'offsets':list(range(32))}
        x,y,d = map(torch.from_numpy,(x,y,d))
        with torch.cuda.stream(stream):
            if pin:
                if i>=2:
                    if mode=='sync':
                        done[j].synchronize()
                    else:
                        sent[j].synchronize()
                h,b = host[j],hd[j]
                torch.stack((x,y),out=h)
                b.copy_(d)
            else:
                h,b = torch.stack((x,y)).pin_memory(),d.pin_memory()
            if gpu:
                if i>=2 and mode!='sync':
                    stream.wait_event(done[j])
                a,c = dev[j],dd[j]
                a.copy_(h,non_blocking=True)
                c.copy_(b,non_blocking=True)
            else:
                a,c = h.cuda(non_blocking=True),b.cuda(non_blocking=True)
            if pin and mode!='sync':
                sent[j].record()
        if mode in ('view','all'):
            ring.discard(pos,size)
            os.eventfd_write(free,1)
        consumer.wait_stream(stream)
        if not gpu:
            a.record_stream(consumer)
            c.record_stream(consumer)
        u,v = a.unbind()
        torch.stack((u.sum(),v.sum(),c.sum()),out=out[i])
        if gpu:
            done[j].record()
    torch.cuda.synchronize()
    ms = (time.perf_counter()-start)*1000/n
    expected = k*(k-1)//2 + np.arange(n+64)%16*k
    np.testing.assert_array_equal(out.cpu().numpy(),np.stack([expected,expected+k,expected],1))
    return ms


if __name__=='__main__':
    import multiprocessing as mp
    reader,writer = mp.Pipe(False)
    mapping = mmap.mmap(-1, 512*1024*1024)
    free,ready = [os.eventfd(i,os.EFD_SEMAPHORE) for i in (depth,0)]
    worker = mp.get_context('fork').Process(target=produce,args=(reader,mapping,free,ready),daemon=True)
    worker.start()
    import torch, warnings
    warnings.filterwarnings('ignore',message='The given NumPy array is not writable')
    torch.set_num_threads(1)
    stream = torch.cuda.Stream()
    results = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,ms={})
    rng = random.Random(42)
    for shape,n in [((4,256),800),((8,2048),400)]:
        rows = results['ms'][str(shape)] = {m:[] for m in modes}
        for m in modes:
            measure(shape,m,40)
        for r in range(rounds):
            for m in rng.sample(modes,len(modes)):
                rows[m].append(measure(shape,m,n))
            print(shape,r,[round(statistics.mean(v)*1000,1) for v in rows.values()],flush=True)
            os.makedirs('outputs', exist_ok=True)
            with open('outputs/prefetch_variants_4060ti.json','w') as f:
                json.dump(results,f,indent=2)
    writer.send(None)
    worker.join()
