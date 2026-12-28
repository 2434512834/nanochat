"""Replay the plain GPT runs and score only the two fruits available in each prompt."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
if __package__:
    from .experiment import build,data,ABC,ids
    from .phrases import rank
else:
    from experiment import build,data,ABC,ids
    from phrases import rank
import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
import torch.nn.functional as F


def options(q):
    text="".join(ABC[i-1] for i in q)
    pair=text.split('。',1)[0].removeprefix('盘里有').split('、')
    if len(pair)!=2: raise ValueError("pair")
    return [ids(f)+[0] for f in pair]


def replay(seed):
    model=build(seed)
    train,test=data()
    opt=mixed_optimizer(model, lr=.003, weight_decay=.01)
    X=torch.tensor([q+y[:-1] for q,y in train])
    Y=torch.tensor([[-100]*(len(q)-1)+y for q,y in train])
    batch=torch.randint(len(train),(240,24),generator=torch.Generator().manual_seed(seed+7812))
    for n,k in enumerate(batch,1):
        opt.zero_grad(set_to_none=True)
        h=model(X[k],logits_mode="hidden")
        mask=Y[k]!=-100
        loss=F.cross_entropy(model._project_logits(h[mask]),Y[k][mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if n not in (60,120,240):continue
        model.eval()
        with torch.no_grad():
            prefix=torch.tensor([q for q,_ in test])
            seq=prefix
            for _ in range(3):
                seq=torch.cat([seq,model(seq,logits_mode='last')[:,0].argmax(-1,keepdim=True)],dim=1)
            greedy=seq[:,-3:].tolist()
            chosen=[list(rank(model,q,options(q))[0]['ids']) for q,_ in test]
            # All ten names have distinct first characters in this toy vocabulary.
            initial=model(prefix,logits_mode='last')[:,0]
            restricted=[]
            for row_id,(q,_) in enumerate(test):
                opts=options(q)
                assert len({c[0] for c in opts})==2
                restricted.append(max(opts,key=lambda c: float(initial[row_id,c[0]])))
            target=[y for _,y in test]
            a=[x==y for x,y in zip(greedy,target)]
            b=[x==y for x,y in zip(chosen,target)]
            yield dict(steps=n,seed=seed,n=len(test),greedy=sum(a),rescored=sum(b),
                       shortlist_first=sum(x==y for x,y in zip(restricted,target)),
                       reranked_vs_first=sum(x!=y for x,y in zip(chosen,restricted)),
                       fixed=sum(y and not x for x,y in zip(a,b)),broken=sum(x and not y for x,y in zip(a,b)))
        model.train()


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with Path(sys.argv[1]).open("x",encoding="utf8") as f:
        for seed in [11,22,33]:
            for row in replay(seed): print(json.dumps(row),file=f,flush=True)
