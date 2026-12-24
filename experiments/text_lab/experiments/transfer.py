"""Extension probe. Add a third unqueried record in between or after two records.
For each seed use the exact training stream of evidence.py for another 240 steps.
"""
from evidence import train_step
from binding import (torch, random, math, json, SEEDS, Path, argparse, io, contextlib,
                     build, batch, measure)

def distract(xs, where):
    rng=random.Random(70301)
    extra=[]
    for x in xs.tolist()[::2]:
        a=rng.choice(sorted(set(range(4,12)) - {x[1],x[5]}))
        v=rng.choice(sorted(set(range(16,32)) - {x[3],x[7]}))
        extra.extend([[a,2,v,3]]*2)
    return torch.cat((xs[:,:where],torch.tensor(extra),xs[:,where:]),dim=1)

def run(mode,seed):
    m=build('base',seed)
    with contextlib.redirect_stdout(io.StringIO()):
        opt=m.setup_optimizer(matrix_lr=.012,embedding_lr=.035,unembedding_lr=.004,
                              scalar_lr=.02,weight_decay=0.)
    rng=random.Random(seed)
    xs,ys=batch(random.Random(314159),256,True)
    probes=dict(same=xs,insert=distract(xs,5),append=distract(xs,9))
    out=dict(arm=mode,seed=seed,curve={})
    for step in range(1,481):
        x,y=batch(rng,16,False)
        opt.zero_grad(set_to_none=True)
        loss=train_step(m,x,y,mode,.5)
        assert math.isfinite(loss.item())
        loss.backward()
        opt.step()
        if step in (240,480):
            out['curve'][str(step)]={k:measure(m,z,ys) for k,z in probes.items()}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open('x',encoding='utf-8') as fp:
        for seed in SEEDS:
            for mode in ('plain','links'):
                r=run(mode,seed)
                print(json.dumps(r),file=fp,flush=True)
                print(seed,mode,r['curve'],flush=True)
