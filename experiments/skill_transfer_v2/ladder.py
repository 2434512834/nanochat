"""Exploratory length-ordered curriculum versus a permutation of identical minibatch rows."""
from score import *
import engine_v2 as E
from supplement import write_once

def level(r):
    t=r['t']
    if t==1:return min(4,len(r["a"])//2)
    if t==11:return 0 if r.get("primitive") else 1 if len(re.search("[0-9]+",r["q"])[0])==1 else 3
    if 'op' in r:
        return 5 if r["op"]==9 else 4 if r['op'] in (2,3,4,7,8) else 1
    if t==8:return min(5,1+r["q"].count('；'))
    if t==22:return 5
    if t in (4,6,7,12,23):return 1
    if t in (2,3,5,9,14,15,16):return 2
    if t in (10,13,18):return 3
    return 4

def sequence(stages,f,steps,batch,seed,shuffle):
    gen=torch.Generator().manual_seed(seed+706)
    def draw(mask,n):
        pool=torch.nonzero(mask).flatten()
        return pool[torch.randint(len(pool),(n,),generator=gen)]
    chunks=[]
    for i in range(6):
        n=steps//6
        # Six levels. Old examples stay in the pool, final level mixes all with corrections.
        k=(0,8,12,16,18,21)[i]
        z=draw(stages==i,(batch-k)*n).reshape(n,batch-k)
        if k:z=torch.cat([z,draw(stages<i,k*n).reshape(n,k)],1)
        chunks.append(z)
    order=torch.cat(chunks)
    if shuffle:order=order.flatten()[torch.randperm(order.numel(),generator=gen)].view_as(order)
    return order

def run(root):
    codec=Codec(root)
    data=[{**r,"level":level(r)} for r in rows(root/'data/train.jsonl')]
    write_once(root/"aux/ladder-train.jsonl",data)
    probe=rows(root/"data/held.jsonl")
    ident=bind(root)+":"+digest(Path(__file__))
    for seed in (73,127,211):
        hist=[]
        for mode in ["ladder","mixed"]:
            def custom(*args):
                order=sequence(*args,shuffle=(mode=="mixed"))
                hist.append(torch.bincount(order.flatten(),minlength=len(data)))
                return order
            E.schedule=custom
            folder=root/"aux"/f"{mode}-s{seed}"
            train(folder,codec,data,ident+":"+mode,3072,seed,'Xfixed')
            evaluate(folder,codec,probe)
            if mode=="ladder":
                for path in sorted(folder.glob("resume-*.pt")):
                    evaluate(folder,codec,[r for r in probe if r['g']=='dev'],path.stem,'stage'+path.stem[-6:])
            gc.collect()
        if len(hist)==2:assert torch.equal(*hist)
        plans=[read for read in (json.loads((root/"aux"/f"{mode}-s{seed}"/"done.json").read_text()) for mode in ("ladder","mixed"))]
        for k in ('supervised','task_counts','seen'):assert plans[0][k]==plans[1][k]
        print(seed,"matched",plans[0]["supervised"])
if __name__=="__main__":run(Path(sys.argv[1]))
