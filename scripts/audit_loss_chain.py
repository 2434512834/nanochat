"""Trace the loss boundary, post-RoPE Q/K/V and all eager module VJPs on fixed microbatches."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from nanochat.attention.dense import CausalSelfAttention
from scripts.audit_attention_consistency import run_arm, paired, errors


def observe(arch,backend):
    points={}
    def save(label,t):
        points.setdefault(label,[]).append(t.detach().cpu())
        if t.requires_grad:
            def backward(grad):
                points.setdefault(label+".grad",[]).append(grad.detach().cpu())
            t.register_hook(backward)
    ce=F.cross_entropy
    proj=CausalSelfAttention.project
    def loss(x,y,*args,**kwargs):
        z=ce(x,y,*args,**kwargs)
        if torch.is_grad_enabled():
            save("ce_input",x)
            save("target",y)
            save("ce_result",z)
        return z
    def project(self,*args,**kw):
        result=proj(self,*args,**kw)
        if torch.is_grad_enabled():
            for n,t in zip(("q","k","v"),result):
                save(f"h{self.layer_idx}.{n}",t)
        return result
    with patch.object(F,"cross_entropy",loss),patch.object(CausalSelfAttention,"project",project):
        audit=run_arm(arch,backend,length=128,width=512,depth=6,stress=True)
    if "ce_input.grad" not in points:
        raise RuntimeError("Loss trace did not observe logits gradients")
    return points,audit


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    with args.output.open("x") as f:
        for arch,base,fast in (("mha","math","fa2"),("kda","scan","fla")):
            a,l=observe(arch,base)
            b,r=observe(arch,fast)
            if a.keys()!=b.keys():
                raise ValueError("Different functional trace points")
            obs={k:[errors(x,y,.001 if k.endswith(".grad") else .03,.05 if k.endswith(".grad") else .02)
                     for x,y in zip(a[k],b[k],strict=True)] for k in a}
            print(json.dumps(dict(arch=arch,functional=obs,layers=paired(l,r)[1]["layers"])),file=f,flush=True)
