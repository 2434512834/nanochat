"""Timed real D32 first attention layer; stop before executing the remaining model."""
import collections
import resource
import time
import json
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.tokenizer import get_tokenizer
from scripts.model_scale import preview_model
from scripts.training_cli import base_parser

class Captured(Exception):
    pass

def main():
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    base=Path(os.environ['W'])/'A'
    os.environ['NANOCHAT_BASE_DIR']=str(base)
    tok=get_tokenizer()
    args=base_parser().parse_args(json.loads((Path(os.environ['R'])/'raw/plan.json').read_bytes())['stages'][1]['args'])
    args.max_seq_len=12288
    model=preview_model(args,tok.get_vocab_size(),'bfloat16')
    assert model.num_scaling_params()['total']==1762000986
    model.to_empty(device='cuda')
    model.init_weights()
    ck=base/'base_checkpoints/d32'
    state=torch.load(ck/'model_000004.pt',map_location='cpu',mmap=True,weights_only=False)
    assert state['checkpoint_id']==json.loads((ck/'meta_000004.json').read_bytes())['checkpoint_id']
    model.load_state_dict(state['model_state_dict'],strict=True)
    model.configure_attention_backend('cuda','sdpa')
    model.train()
    layer=model.transformer.h[0].attn
    layer.full_sequence_backend='torch'
    assert layer.top_k==128 and layer.selector_heads==4
    calls=collections.Counter()
    def observe(fn,label):
        def wrapped(*a,**kw):
            calls[label]+=1
            return fn(*a,**kw)
        return wrapped
    for key in ('_select','_gather','_block_attention'):
        setattr(layer,key,observe(getattr(layer,key),key))
    F.scaled_dot_product_attention=observe(F.scaled_dot_product_attention,"sdpa")
    for b,t in [(1,4096),(1,4097),(2,2897),(1,8192),(1,12288)]:
        loader=tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tok,b,t,'train',data_dir=[os.environ['D']],device='cuda',independent_documents=True,fim_rate=.1,shuffle_seed=42)
        try:
            x, y, _, docs = next(loader)
            x, y, docs = (tensor.clone() for tensor in (x, y, docs))
        finally:
            loader.close()
        captured=[]
        def hook(module,args,kwargs):
            captured.append((args,kwargs))
            raise Captured()
        h=layer.register_forward_pre_hook(hook,with_kwargs=True)
        try:
            with torch.no_grad():
                model(x, y, document_ids=docs)
        except Captured:
            pass
        finally:
            h.remove()
        (inp,*other),kw=captured.pop()
        inp=inp.detach().requires_grad_()
        assert inp.dtype==torch.bfloat16
        vec=torch.randn_like(inp)
        reference = None
        for rep, backend in enumerate(("torch", "dsa-block", "dsa-block", "torch")):
            layer.full_sequence_backend = backend
            start = time.monotonic()
            layer.zero_grad(set_to_none=True)
            inp.grad=None
            calls.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            mem=torch.cuda.memory_allocated()
            ev=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            ev[0].record()
            out=layer(inp,*other,**kw)
            ev[1].record()
            forward=calls.copy()
            out.backward(vec)
            ev[2].record()
            torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()
            full=t<=4096 and b*t*t*4<=2**26
            assert bool(forward['_gather']) == (not full and backend=='torch')
            assert bool(forward['_block_attention']) == (not full and backend=='dsa-block')
            assert calls['_select']==forward['_select']*(1 if full else 2)
            wall = time.monotonic()-start
            tensors = dict(output=out.detach(), input_grad=inp.grad, **{n:p.grad for n,p in layer.named_parameters()})
            assert all(v is not None and torch.isfinite(v).all() for v in tensors.values())
            if reference is None:
                reference = {n:x.clone() for n,x in tensors.items()}
            def compare(v,r):
                err = (v.float()-r.float())
                den = r.float().norm().item()
                return dict(same=torch.equal(v,r), max_abs=err.abs().max().item(),
                            relative_l2=err.norm().item()/den if den else None,
                            reference_norm=den)
            diffs = {n:compare(v,reference[n]) for n,v in tensors.items()}
            if backend == 'torch':
                assert all(d['same'] for d in diffs.values())
            print(json.dumps(dict(b=b,t=t,rep=rep,backend=backend,checkpoint=state['checkpoint_id'],full=full,
                  fwd=forward,bwd=calls-forward,forward_ms=ev[0].elapsed_time(ev[1]),
                  backward_ms=ev[1].elapsed_time(ev[2]),increment_bytes=peak-mem,wall=wall,
                  cpu_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  allocated=peak,reserved=torch.cuda.max_memory_reserved(),diffs=diffs),
                  allow_nan=False),flush=True)
            del tensors,out

if __name__=='__main__':
    main()
