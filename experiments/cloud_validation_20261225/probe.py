"""Small paired one-token predictions. This is not a LongBench score or a chat model."""
import argparse
from functools import lru_cache
import json
import random
import time
import zipfile
import pyarrow.parquet as pq
import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from torch.nn.functional import cross_entropy

from nanochat.gpt import GPT, GPTConfig
from data.parquet.quality import sha256_file
from nanochat.supervised_loss import coefficients_for_window, resolve_region_weights
from nanochat.reasoning.protocol import REGION_IDS, REGION_NAMES
from .diagnose import ARCHIVE, SHA, BPE, LCCC, RustBPETokenizer


@lru_cache(maxsize=None)
def enc(s):
    return tok.encode(s)


def one(s):
    i, = enc(s)
    return i


def filler():
    # Train on short LCCC passages. Only use the raw contexts from DuReader for transfer.
    train = pq.ParquetFile(LCCC/"train/part-00000.parquet")
    short = [i for s in next(train.iter_batches(batch_size=3000,columns=["text"]))["text"].to_pylist()
             for i in tok.encode(s+"\n")]
    if sha256_file(ARCHIVE) != SHA:
        raise ValueError("DuReader archive checksum differs")
    long = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for line in z.open("data/dureader.jsonl"):
            ids = tok.encode(json.loads(line)["context"])
            if len(ids)>=12288:
                long.append(ids)
            if len(long)==48:
                break
    assert len(long)==48 and len(short)>20000
    return short, long


def batch(seed, n, length, random_labels, mode, *, evaluation=None, position=None, local=False):
    # All modes see the same evidence and candidate values. Only queries/targets change.
    rng = random.Random(seed)
    rows, labels, regions = [], [], []
    pair = None
    for j in range(n):
        if evaluation and j%2:
            # Exact same question and background. Swap two values including the target.
            q, original_values = pair
            vals = original_values.copy()
            k = (q+1)%3
            vals[k], vals[q] = vals[q], vals[k]
        else:
            q = (j//2)%3 if evaluation else rng.randrange(3)
            vals = rng.sample("0123456789",3)
            pair = (q, vals)
            marks = rng.sample("UVZ",3)
            if not random_labels:
                marks = list("UVZ")
            a,b = rng.sample("ABCDEFGH",2)
            order = rng.sample(range(3),3)
            offsets = [rng.uniform(.02,.22),rng.uniform(.38,.58),rng.uniform(.73,.88)]
            if position is not None:
                # Fix target at head/middle/tail, randomize both distractors.
                idx = order.index(q)
                order[idx],order[position] = order[position],order[idx]
                offsets = [.01,.49,.92]
            if evaluation:
                background = long[(j//2)%len(long)][:length]
            else:
                start = rng.randrange(len(short)-length)
                background = short[start:start+length]
            candidate = vals[q if rng.randrange(2) else (q+1)%3]
        entities, states = (a,a,b), ("旧","新","新")
        ids = background.copy()
        for i, f in zip(order, offsets):
            fact = enc("[")+enc(entities[i])+enc(states[i])+enc(":")+enc(marks[i])+enc(vals[i])+enc("]")
            start = length-96+int(f*74) if local else int(f*(length-22))
            ids[start:start+len(fact)] = fact
        role = evaluation or ("answer" if mode == "direct" or j%4<2 else
                              "reasoning" if j%4==2 else "verification")
        item = enc(entities[q])+enc(states[q])
        query = enc("\n")+enc("查")+item
        if role in ("answer","rewrite"):
            prefix = query if role=="answer" else enc("\n")+enc("找")+item
            end, target = prefix+enc("数字")+enc(":"),vals[q]
            role = "answer"
        elif role == "reasoning":
            end, target = query+enc("字母")+enc(":"),marks[q]
        else:
            end, target = query+enc("=")+enc(candidate)+enc("?"),"Y" if vals[q]==candidate else "N"
        ids[-len(end):] = end
        assert len(ids)==length and start+len(fact)<=length-len(end)
        rows.append(ids)
        labels.append(one(target))
        regions.append(REGION_IDS[role])
    return (torch.tensor(rows, device="cuda"), torch.tensor(labels,device="cuda"), regions)


@torch.no_grad()
def test(model, role, length=96, position=None, shuffle=True, pairs=48):
    x,y,_ = batch(17291,2*pairs,length,shuffle,"direct",evaluation=role,position=position)
    pred = torch.cat([model(chunk,logits_mode="last")[:,0].argmax(-1) for chunk in x.split(
        2 if length>4096 else 8 if length>512 else 32)])
    right = (pred==y).view(-1,2)
    return dict(n=len(y),correct=int(right.sum()),both=int(right.all(1).sum()),
                changed=int((pred[::2]!=pred[1::2]).sum()),different_labels=int((y[::2]!=y[1::2]).sum()))


def measure(model):
    model.eval()
    scores = {role:test(model,role) for role in ("answer","rewrite")}
    for length in (2048,8192,12288):
        scores[str(length)]=[test(model,"answer",length,pos,pairs=12) for pos in range(3)]
    return scores


def distance_test(model,seed):
    # Both branches start at identical weights with fresh optimizer state.
    import copy
    parent=copy.deepcopy(model.state_dict())
    for local in (True,False):
        model.load_state_dict(parent)
        model.train()
        opt=mixed_optimizer(model, lr=.0003, weight_decay=.01)
        for i in range(100):
            x,y,_=batch(10_000_000+seed*1000+i,8,2048,True,"direct",local=local)
            opt.zero_grad(set_to_none=True)
            loss=cross_entropy(model(x,logits_mode="last")[:,0,:].float(),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        print(json.dumps(dict(seed=seed,condition="local" if local else "distant",
                              steps=100,targets=800,input_tokens=1638400,**measure(model))),flush=True)


def run(seed, condition, steps, distance=False):
    torch.manual_seed(seed)
    cfg = GPTConfig(sequence_len=12288,n_embd=128,n_head=4,n_kv_head=2,n_layer=2,window_pattern="L",
                    vocab_size=tok.get_vocab_size(),embedding_precision="C",compute_dtype="bfloat16",
                    ffn_activation="swiglu",position=dict(mode="hprope",base=1000000,partial_rotary_factor=.5))
    model = GPT(cfg).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda","sdpa")
    opt = mixed_optimizer(model, lr=.002, weight_decay=.01)
    mode = "direct" if condition in ("fixed","shuffled") else "mixed"
    weights = resolve_region_weights("token_weighted",1.,["reasoning=0.2","verification=0.1"]
                                     if condition=="weighted" else [])
    counts = [0]*len(REGION_NAMES)
    start=time.monotonic()
    losses=[]
    for i in range(steps):
        x,y,regions = batch(seed*100000+i,32,96,condition!="fixed",mode)
        c = [regions.count(k) for k in range(len(REGION_NAMES))]
        counts = [a+b for a,b in zip(c,counts)]
        coeff = coefficients_for_window(c,weights,1)
        scale = torch.tensor([coeff[k] for k in regions],device="cuda")
        opt.zero_grad(set_to_none=True)
        logits=model(x,logits_mode="last")[:,0,:].float()
        loss=(cross_entropy(logits,y,reduction="none")*scale).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i==0 or i==steps-1:
            losses.append(loss.item())
    model.eval()
    result=dict(seed=seed,condition=condition,steps=steps,loss=losses,seconds=round(time.monotonic()-start,2),
                counts=dict(zip(REGION_NAMES,counts)),mass=sum(a*b for a,b in zip(counts,weights)))
    result.update(measure(model))
    result["fixed"]=test(model,"answer",shuffle=False)
    for task in ("reasoning","verification"):
        result[task]=test(model,task)
    print(json.dumps(result),flush=True)
    if distance:
        distance_test(model,seed)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--distance",action="store_true")
    parser.add_argument("--seeds",nargs="+",type=int,default=[41,42,43])
    args=parser.parse_args()
    tok=RustBPETokenizer.from_directory(BPE)
    short,long=filler()
    for seed in args.seeds:
        for condition in (("shuffled",) if args.distance else ("fixed","shuffled","uniform","weighted")):
            run(seed,condition,args.steps,args.distance)
