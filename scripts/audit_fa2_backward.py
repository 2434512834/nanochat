"""Reconstruct causal softmax backward with one changed rounding site per arm."""
import argparse
import json
from pathlib import Path

import torch
from flash_attn import flash_attn_func
from scripts.audit_attention_consistency import errors


def run(length):
    torch.manual_seed(241)
    source=[torch.randn(1,length,2,64,device="cuda").bfloat16().requires_grad_() for _ in range(3)]
    dy=torch.randn_like(source[0])
    out=flash_attn_func(*source,causal=True)
    actual=[g.transpose(1,2) for g in torch.autograd.grad(out,source,dy)]
    q,k,v=[t.detach().double().transpose(1,2) for t in source]
    do=dy.double().transpose(1,2)
    causal=torch.ones(length,length,device=q.device,dtype=torch.bool).tril()
    p=((q@k.transpose(-1,-2))*.125).masked_fill(~causal,-torch.inf).softmax(-1)
    exact=p@v
    dp=do@v.transpose(-1,-2)
    for mode in ("fp64","leaf_round","use_fa2_saved_output","round_dscore","round_prob_for_dv"):
        o=out.detach().double().transpose(1,2) if mode=="use_fa2_saved_output" else exact
        ds=p*(dp-(o*do).sum(-1,keepdim=True))
        if mode=="round_dscore":
            ds=ds.bfloat16().double()
        pv=p.bfloat16().double() if mode=="round_prob_for_dv" else p
        grad=[ds@k*.125,ds.transpose(-1,-2)@q*.125,pv.transpose(-1,-2)@do]
        if mode!="fp64":
            grad=[g.bfloat16() for g in grad]
        yield dict(length=length,mode=mode,error_to_fa2={name:errors(a,g,.001,.05)
                   for name,a,g in zip(("dq","dk","dv"),actual,grad)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    with args.output.open("x") as f:
        for length in (65,513):
            for row in run(length):
                print(json.dumps(row),file=f,flush=True)
