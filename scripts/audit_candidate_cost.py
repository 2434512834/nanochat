"""Time fixed-shape diagnostic candidates on one FLA operator, outside the profiler."""
import argparse
import json
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
import torch
from scripts.audit_wy_candidate import corrected
from scripts.audit_delta_frontend import fla_norm_saved_fp32
from scripts.audit_mha_step_tail import summarize


def measure_conv():
    import fla
    from fla.modules.causal_conv1d import causal_conv1d

    torch.manual_seed(217)
    x = torch.randn(1, 512, 1536, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(1536, 4, device="cuda").bfloat16().requires_grad_()
    upstream = torch.randn_like(x)

    def step():
        out, _ = causal_conv1d(x, weight=w, activation="silu")
        torch.autograd.grad(out, (x, w), upstream)

    times, extra = timed(step)
    return dict(fla_path=fla.__file__, shape=list(x.shape), ms=times, summary=summarize(times),
                peak_extra_bytes=extra)


def timed(step):
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    events = []
    for _ in range(20):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        step()
        end.record()
        events.append((begin, end))
    torch.cuda.synchronize()
    return [a.elapsed_time(b) for a, b in events], torch.cuda.max_memory_allocated() - start


def measure(mode):
    from fla.ops.kda import chunk_kda

    torch.manual_seed(217)
    q,k,v=[torch.randn(1,512,2,64,device="cuda").bfloat16().requires_grad_() for _ in range(3)]
    g=(-torch.rand_like(q,dtype=torch.float32)).requires_grad_()
    b=torch.rand(1,512,2,device="cuda",requires_grad=True)
    upstream=torch.randn_like(q)
    mod=import_module("fla.ops.kda.chunk_fwd")
    def step():
        x,y=(fla_norm_saved_fp32(t) for t in (q,k)) if mode=="norm" else (q,k)
        out,_=chunk_kda(x,y,v,g,b,chunk_size=64,disable_recompute=True,use_qk_l2norm_in_kernel=mode!="norm")
        torch.autograd.grad(out,(q,k,v,g,b),upstream)
    with ExitStack() as stack:
        if mode=="wy":
            for n in ("chunk_kda_fwd_intra","chunk_kda_fwd_intra_wy"):
                stack.enter_context(patch.object(mod,n,corrected(getattr(mod,n))))
        times, extra = timed(step)
        return dict(mode=mode,ms=times,summary=summarize(times),
                    peak_extra_bytes=extra)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--conv", action="store_true")
    args=p.parse_args()
    with args.output.open("x") as f:
        if args.conv:
            print(json.dumps(measure_conv()), file=f)
        else:
            for mode in ("baseline","norm","wy"):
                print(json.dumps(measure(mode)),file=f,flush=True)
