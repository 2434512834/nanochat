"""Record weight-cast and GEMM operator costs in a full GQA training update."""
import json
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from torch.profiler import ProfilerActivity, profile

from scripts.bench_attention import build_case


def main():
    model,tokens,_,_=build_case("gqa-2",2048)
    model.configure_attention_backend("cuda","fa2")
    optimizer=mixed_optimizer(model, lr=3e-4)
    def step():
        optimizer.zero_grad(set_to_none=True)
        loss=model(tokens[:,:2048],targets=tokens[:,1:2049])
        loss.backward();optimizer.step()
        return loss
    for _ in range(5): step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],profile_memory=True) as prof:
        loss=step();torch.cuda.synchronize()
    keys=("aten::to","aten::_to_copy","aten::copy_","aten::linear","aten::mm","aten::addmm")
    rows=[dict(name=e.key,count=e.count,cpu_self_us=e.self_cpu_time_total,
               cuda_self_us=e.self_device_time_total,cpu_memory_bytes=e.self_cpu_memory_usage,
               cuda_memory_bytes=e.self_device_memory_usage)
          for e in prof.key_averages() if e.key in keys]
    result=dict(loss=float(loss.detach()),rows=rows)
    Path("outputs/performance_audit/linear_profile.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":main()
