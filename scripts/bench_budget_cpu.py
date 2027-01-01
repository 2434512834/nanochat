"""Fixed-work CPU cost of removing serialization or tokenization from the isolation sink."""
from pathlib import Path
import json
import time
import itertools
from types import SimpleNamespace
from scripts.bench_budget_factors import corpus, packer, T
from scripts.bench_budget_isolation import produce


def main():
    data=corpus()
    texts,tok=data
    prepared={text:[tok.get_bos_token_id()]+tok.encode(text)[:T] for text in set(texts)}
    def measure(mode):
        p=packer(data,prepared=prepared if mode=="sink_notok" else None)
        count=SimpleNamespace(value=0)
        ready=SimpleNamespace(set=lambda:None)
        stop=SimpleNamespace(wait=lambda timeout:count.value>=500)
        begin=time.thread_time()
        produce(mode,p,ready,stop,count)
        dt=time.thread_time()-begin
        assert count.value==500
        return dt*1000/count.value
    for mode in ("sink","sink_nopickle","sink_notok"):
        measure(mode)
    output = Path("outputs/budget_cpu_factors.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as out:
        for r,order in enumerate(itertools.permutations(("sink","sink_nopickle","sink_notok")),1):
            for mode in order:
                result=dict(round=r,mode=mode,batches=500,thread_ms=measure(mode))
                print(json.dumps(result),file=out,flush=True)
                print(r,mode,round(result["thread_ms"],4),flush=True)


if __name__=="__main__":
    main()
