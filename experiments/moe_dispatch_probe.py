"""Two CPU ranks versus a replicated reference, with equal and skewed routes."""
import json
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist
from nanochat.training_routes.experts import dispatch_ranks


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    assert dist.get_world_size()==2
    results = {}
    for name, splits in (("balanced",[64,64]),("skewed",[0,128])):
        torch.manual_seed(157)
        layers = torch.nn.ModuleList([torch.nn.Linear(32,32,bias=False) for _ in splits])
        local = torch.nn.Linear(32,32,bias=False)
        local.load_state_dict(layers[rank].state_dict())
        torch.manual_seed(200+rank)
        x = torch.randn(128,32,requires_grad=True)
        values = x.detach().clone().requires_grad_()
        counts = torch.tensor(splits)
        ref = torch.cat([layer(batch) for layer,batch in zip(layers,values.split(splits))])
        observed = dispatch_ranks([local],x,counts)
        torch.testing.assert_close(observed,ref)
        ref.square().sum().backward()
        observed.square().sum().backward()
        torch.testing.assert_close(values.grad,x.grad)
        for layer in layers:
            dist.all_reduce(layer.weight.grad)
        torch.testing.assert_close(local.weight.grad,layers[rank].weight.grad,rtol=1e-5,atol=1e-4)
        timings = []
        reference_times = []
        with torch.no_grad():
            for i in range(36):
                dist.barrier()
                start = time.perf_counter()
                dispatch_ranks([local],x,counts)
                duration = torch.tensor(time.perf_counter()-start,dtype=torch.float64)
                dist.all_reduce(duration,op=dist.ReduceOp.MAX)
                start = time.perf_counter()
                torch.cat([layer(batch) for layer,batch in zip(layers,x.split(splits))])
                ref_duration = time.perf_counter()-start
                if i>=6:
                    timings.append(1000*duration.item())
                    reference_times.append(1000*ref_duration)
        results[name] = dict(max_rank_dispatch_ms=statistics.median(timings),
                             local_reference_ms=statistics.median(reference_times),
                             max_output_error=(observed-ref).abs().max().item(),
                             max_input_gradient_error=(values.grad-x.grad).abs().max().item(),
                             remote_forward_payload_bytes=128*32*4*2)
    if rank==0:
        Path("outputs/paired-posttrain/moe-dispatch.json").write_text(json.dumps(results,indent=2))
    dist.destroy_process_group()


if __name__=="__main__":
    main()
