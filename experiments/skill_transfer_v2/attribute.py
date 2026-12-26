"""Causal ablations only. Official numerical verdict is always from numeric.py."""
from pathlib import Path
import sys,json,torch
from types import SimpleNamespace
from scripts.ampere_numeric import measure
from nanochat.gpt import GPT

import torch.nn.functional as F

root=Path(sys.argv[1])
a=SimpleNamespace(gpu="4060",case="dsa-full",backbone="dsa",backend="sdpa",depth=4,batch=2,length=256,tokens=512,
                 deterministic=True,warmup=5,prefetch=False,muon_chunk=None,tokenizer=root/"tokenizer",data=root/"lccc")
original=F.scaled_dot_product_attention
setup=GPT.setup_optimizer
torch.use_deterministic_algorithms(True)
torch.set_float32_matmul_precision("highest")
def attention(q,k,v,*args,**kwargs):
    if q.dtype!=torch.bfloat16 or (q.ndim!=4 and 'both' not in experiment):
        return original(q,k,v,*args,**kwargs)
    if 'wide' in experiment:
        kwargs["attn_mask"]=kwargs["attn_mask"].float()
        return original(q.float(),k.float(),v.float(),*args,**kwargs).bfloat16()
    if 'math' in experiment:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            return original(q,k,v,*args,**kwargs)
    return original(q,k,v,*args,**kwargs)
def optimizer(model,*args,**kw):
    opt=setup(model,*args,**kw)
    if "muon" in experiment:
        for g in opt.param_groups:
            if g['kind']=='muon':g["use_bf16"]=False
    return opt
F.scaled_dot_product_attention=attention
GPT.setup_optimizer=optimizer
for experiment in sys.argv[2:]:
    folder=root/('ab-'+experiment)
    folder.mkdir()
    try:measure(a,folder)
    except RuntimeError as e:
        if "Numerical audit failed" not in str(e):raise
    result=json.loads((folder/'numerical_validation.json').read_text())
    print(experiment,result['passed'],{k:round(v["relative_l2"],6) for k,v in result["candidate"].items()},flush=True)
