"""CPU training experiment on disjoint entity pairs. Uses the patched nanochat GPT.
Run from the repo root. No tokenizer or external input."""
import os
os.environ.update(TORCH_COMPILE_DISABLE="1", TORCHDYNAMO_DISABLE="1")
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import argparse, random, math, json, contextlib, io
import torch
from nanochat.gpt import GPT, GPTConfig
from experiments.text_lab.experiments.refinement import RefinedGPT

BASE = dict(n_layer=3, n_embd=48, n_head=3, n_kv_head=1, sequence_len=16,
            vocab_size=64, ffn_hidden_dim=128, ffn_activation="swiglu", compute_dtype="float32")
ARMS = {
    "base": {},
    "wide": {"ffn_hidden_dim": 144},
    "write_gate": {"residual_mode":"learned"},
    "identity": {"ffn_refine_dim":24, "ffn_refine_activation":"identity"},
    "silu1": {"ffn_refine_dim":24},
    "silu2": {"ffn_refine_dim":24, "ffn_refine_steps":2},
    "silu4": {"ffn_refine_dim":24, "ffn_refine_steps":4},
}
SEEDS = (42,137,2026)

def pairs(test):
    return [(a,b) for a in range(4,12) for b in range(4,12)
            if a!=b and (((a-b)%8 in (1,7)) == test)]

def batch(rng, count, test):
    rows, labels = [], []
    keys = pairs(test)
    for _ in range(count):
        a,b = rng.choice(keys)
        u,v = rng.sample(range(16,32),2)
        for q,w in ((a,u),(b,v)):
            rows.append([1,a,2,u,3,b,2,v,3,q,2])
            labels.append(w)
    return torch.tensor(rows), torch.tensor(labels)

def build(arm,seed):
    options = ARMS[arm]
    experimental = "ffn_refine_dim" in options
    cfg = GPTConfig(**(BASE if experimental else BASE | options))
    with torch.device('meta'):
        m = RefinedGPT(cfg, **options) if experimental else GPT(cfg)
    m.to_empty(device="cpu")
    torch.manual_seed(seed)
    m.init_weights()
    m.configure_attention_backend('cpu','sdpa')
    return m

@torch.no_grad()
def measure(m, xs, ys):
    m.eval()
    scores=torch.cat([m(x,logits_mode='last')[:,-1] for x in xs.split(128)])
    pred=scores.argmax(-1)
    ok=pred.eq(ys)
    out=dict(correct=int(ok.sum()), pairs=int(ok.view(-1,2).all(1).sum()),
             other=int(pred.eq(ys.view(-1,2).flip(1).flatten()).sum()),
             ce=float(torch.nn.functional.cross_entropy(scores,ys)))
    m.train()
    return out

def run(arm,seed,steps,held):
    m=build(arm,seed)
    with contextlib.redirect_stdout(io.StringIO()):
        opt=m.setup_optimizer(matrix_lr=0.012, embedding_lr=0.035, unembedding_lr=0.004,
                              scalar_lr=0.02, weight_decay=0.)
    rng=random.Random(seed)
    out={"arm":arm,"seed":seed,"params":m.num_scaling_params()['total'],
         "flops_per_input_estimate":m.estimate_flops(sequence_len=11),"curve":{}}
    for i in range(1,steps+1):
        x,y=batch(rng,16,False)
        labels=torch.full_like(x,-1)
        labels[:,-1]=y
        opt.zero_grad(set_to_none=True)
        loss=m(x,labels)
        if not math.isfinite(loss.item()):
            raise ValueError((arm,seed,i))
        loss.backward()
        opt.step()
        if i in (40,80,120,160,200,240,steps):
            out['curve'][str(i)]=measure(m,*held)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=240)
    args=p.parse_args()
    if args.steps<1: p.error('steps must be positive')
    torch.set_num_threads(1)
    assert not set(pairs(True)) & set(pairs(False))
    held=batch(random.Random(314159),256,True)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding='utf-8') as fp:
        for seed in SEEDS:
            for arm in ARMS:
                result=run(arm,seed,args.steps,held)
                print(json.dumps(result),file=fp,flush=True)
                print(seed,arm,result["curve"][str(args.steps)],flush=True)

if __name__ == "__main__":
    main()
