"""Training-only auxiliary objectives for dense GQA, fixed-layout synthetic probe.
No hooks, span labels or changes to the GPT graph at inference. Eager mode only.
"""
from binding import (torch, random, math, json, SEEDS, Path, argparse, io, contextlib,
                     build, batch, measure)
from torch.nn import functional as F

def link_loss(attn, inputs, qpos, kpos):
    """Negative log probability on one annotated past position, using head zero.
    Requires a single document per sequence, full causal attention and no dropout.
    """
    x, rotary = inputs[:2]
    q,k,_ = attn.project(x, rotary)
    # Only the labelled query rows. First query head belongs to first KV group.
    selected = q[:,qpos,0].float()
    keys = k[:,:,0].float()
    scores = selected @ keys.transpose(1,2) * (keys.shape[-1] ** -.5)
    future = torch.arange(x.shape[1],device=x.device)[None,:] > qpos[:,None]
    scores=scores.masked_fill(future[None],float('-inf'))
    return F.cross_entropy(scores.flatten(0,1), kpos.flatten())

def train_step(m,x,y,mode,weight):
    labels=torch.full_like(x,-1)
    labels[:,-1]=y
    if mode=="plain":
        return m(x, labels)
    if mode=="paired":
        # An output-level hard negative. Paired rows share all evidence.
        z=m(x,logits_mode='last')[:,-1].float()
        correct=z.gather(1,y[:,None])
        other=z.gather(1,y.view(-1,2).flip(1).reshape(-1,1))
        return F.cross_entropy(z,y) + weight * F.softplus(other-correct).mean()
    losses,handles=[],[]
    # Annotations come from the synthetic schema at training time only.
    row=torch.arange(x.size(0))
    dest=torch.where(x[:,1]==x[:,-2],3,7).reshape(-1,1)
    assert torch.equal(x[row,dest[:,0]],y)
    def add(layer, qpos, kpos):
        def capture(attn, inputs):
            losses.append(link_loss(attn,inputs,qpos,kpos))
        handles.append(m.transformer.h[layer].attn.register_forward_pre_hook(capture))
    try:
        if mode=="links":
            # Representation of each value reads its key, final delimiter reads query key.
            add(0,torch.tensor([3,7,10]),torch.tensor([[1,5,9]]).expand(len(x),-1))
        elif mode!="target":
            raise ValueError(mode)
        add(-1,torch.tensor([10]),dest)
        main=m(x,labels)
    finally:
        for handle in handles:
            handle.remove()
    return main+weight*torch.stack(losses).mean()

def run(mode,seed,args):
    m=build('base',seed)
    with contextlib.redirect_stdout(io.StringIO()):
        opt=m.setup_optimizer(matrix_lr=.012,embedding_lr=.035,unembedding_lr=.004,
                              scalar_lr=.02,weight_decay=0.)
    rng=random.Random(seed)
    xs,ys=batch(random.Random(314159),256,True)
    # Add a previously unseen separator between the two records. Same records and query.
    shift=torch.cat((xs[:,:5],xs[:,4:5],xs[:,5:]),dim=1)
    out=dict(arm=mode,seed=seed,steps=args.steps,weight=args.weight,curve={})
    for step in range(1,args.steps+1):
        x,y=batch(rng,16,False)
        opt.zero_grad(set_to_none=True)
        loss=train_step(m,x,y,mode,args.weight)
        assert math.isfinite(loss.item())
        loss.backward()
        opt.step()
        if step in (40,80,120,160,200,240,args.steps):
            out['curve'][str(step)]=measure(m,xs,ys)
    out["extra_separator"]=measure(m,shift,ys)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=240)
    p.add_argument('--weight',type=float,default=.5)
    args=p.parse_args()
    if args.steps<1 or not 0<args.weight<math.inf: p.error('invalid steps or weight')
    torch.set_num_threads(1)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open('x',encoding='utf-8') as fp:
        for seed in SEEDS:
            for mode in ('links','target','paired','plain'):
                r=run(mode,seed,args)
                print(json.dumps(r),file=fp,flush=True)
                print(seed,mode,r['curve'][str(args.steps)],r['extra_separator'],flush=True)
