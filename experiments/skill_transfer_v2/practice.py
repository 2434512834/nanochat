"""Exposure control. No new samples. Keep copy and arithmetic in one shared decoder."""
import lowmem as low
from score import *
for module in (low.engine_v2,low.driver,low.score):module.digest=low.chunked
root=Path(sys.argv[1])
ident=bind(root)
codec=Codec(root)
data=rows(root/"aux/A5both-train.jsonl")
probe=[r for r in rows(root/"data/held.jsonl") if r["t"] in (1,11)]
assert not {r['q'] for r in data}&{r['q'] for r in probe}
for seed in (73,127,211):
    for label,arm in (("practice","A5"),("fixedpair","Xfixed")):
        job=root/"aux"/f"{label}-s{seed}"
        train(job,codec,data,ident+":"+digest(Path(__file__))+":"+digest(root/"aux/A5both-train.jsonl"),3072,seed,arm,width=96)
        evaluate(job,codec,probe)
        gc.collect()
