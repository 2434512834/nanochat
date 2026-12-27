"""Use Inductor CUDA graph trees for post-training with external loss functions."""
import functools

import torch

from nanochat.gpt_compile import compile_isolated


def graph_enabled(args, device, world_size=1):
    return (getattr(args, "cuda_graph", "on") == "on" and torch.device(device).type == "cuda"
            and world_size == 1 and not getattr(args, "expert_parallel", False)
            and not getattr(args, "ffn_sharding", False))


def enable_training_graphs(model):
    if getattr(getattr(model, "config", None), "mx_qat", False):
        print("Using eager training for reference MX-QAT", flush=True)
        return
    # Preserve parameter names and keep sampling, reference scoring and evaluation eager.
    forward = model.forward
    compiled = compile_isolated(forward, mode="reduce-overhead", dynamic=False)

    @functools.wraps(forward)
    def dispatch(*args, **kwargs):
        cache = args[2] if len(args) > 2 else kwargs.get("kv_cache")
        if not model.training or not torch.is_grad_enabled() or cache is not None:
            return forward(*args, **kwargs)
        return compiled(*args, **kwargs)

    model.forward = dispatch
    print("CUDA Graphs requested for training via torch.compile (reduce-overhead)", flush=True)
