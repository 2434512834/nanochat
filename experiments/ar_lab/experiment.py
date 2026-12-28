"""Tiny character-level 2-choice task. Launch from pinned nanochat root."""
import argparse, itertools, json, sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
import torch.nn.functional as F
from nanochat.gpt import GPT, GPTConfig
FRUIT="苹果 葡萄 西瓜 香蕉 樱桃 草莓 芒果 梨子 蓝莓 橙子".split()
ABC=sorted(set("盘里有、。只能选第一二种我爱吃"+''.join(FRUIT)))
def ids(s):return [ABC.index(c)+1 for c in s]

def data():
    train=[];test=[]
    for i,j in itertools.combinations(range(len(FRUIT)),2):
        # Withhold entire unordered pairs, including both orders and both goals.
        rows=test if (j-i) in (1,9) else train
        for a,b in ((i,j),(j,i)):
            for n,label in enumerate("一二"):
                q=f"盘里有{FRUIT[a]}、{FRUIT[b]}。只能选第{label}种。我爱吃"
                rows.append((ids(q),ids(FRUIT[(a,b)[n]])+[0]))
    return train,test

def build(seed):
    torch.manual_seed(seed)
    m=GPT(GPTConfig(sequence_len=40,n_layer=2,n_head=4,n_kv_head=2,n_embd=64,
              ffn_activation="swiglu",ffn_hidden_dim=176,vocab_size=1+len(ABC),compute_dtype="float32"))
    m.init_weights()
    m.configure_attention_backend("cpu","sdpa")
    return m

@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    x = torch.tensor([q for q, _ in rows])
    y = torch.tensor([answer for _, answer in rows])
    out = []
    for _ in range(y.size(1)):
        token = model(x, logits_mode="last")[:, 0].argmax(-1, keepdim=True)
        out.append(token)
        x = torch.cat([x, token], 1)
    correct=torch.cat(out,1).eq(y).all(1)
    model.train()
    return dict(n=len(rows),exact=int(correct.sum()),groups_all4=int(correct.view(-1,4).all(1).sum()))


def run(seed,steps):
    train,test=data()
    model=build(seed)
    params=list(model.parameters())
    from nanochat.training_routes.mixed_optimizer import mixed_optimizer
    opt=mixed_optimizer(model,lr=.003,weight_decay=.01)
    X=torch.tensor([q+y[:-1] for q,y in train])
    Y=torch.tensor([[-100]*(len(q)-1)+y for q,y in train])
    batch=torch.randint(len(train),(max(steps),24),generator=torch.Generator().manual_seed(seed+7812))
    for n,k in enumerate(batch,1):
        opt.zero_grad(set_to_none=True)
        h=model(X[k],logits_mode="hidden")
        mask=Y[k]!=-100
        loss=F.cross_entropy(model._project_logits(h[mask]),Y[k][mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if n in steps:
            result=dict(mode="baseline",seed=seed,steps=n,params=sum(p.numel() for p in params),
                        train=len(train),**evaluate(model,test))
            yield result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",nargs='+',type=int,default=[11,22,33])
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with args.out.open("x",encoding="utf8") as f:
        for seed in args.seeds:
            for row in run(seed,[60,120,240]):
                print(json.dumps(row),file=f,flush=True)
                print(row['mode'],seed,row['steps'],row['exact'],flush=True)
if __name__=="__main__": main()
