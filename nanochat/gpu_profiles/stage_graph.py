"""Use Inductor CUDA graph trees for post-training with external loss functions."""
import functools

import torch

from nanochat.gpt_compile import compile_isolated
from nanochat.gpu_profiles.execution_mode import COMPILE_OPTIONS


def graph_enabled(args, device, world_size=1):
    return (getattr(args, "cuda_graph", "on") == "on" and torch.device(device).type == "cuda"
            and world_size == 1 and not getattr(args, "expert_parallel", False)
            and not getattr(args, "ffn_sharding", False))


def enable_training_graphs(model, *, graphs=True):
    # Preserve parameter names and keep sampling, reference scoring and evaluation eager.
    forward = model.forward
    if getattr(forward, "_nanochat_training_dispatch", None) is graphs:
        return
    forward = getattr(forward, "_nanochat_training_forward", forward)
    options = {"mode": "reduce-overhead"} if graphs else {"options": COMPILE_OPTIONS}
    compiled = compile_isolated(forward, dynamic=False, **options)

    @functools.wraps(forward)
    def dispatch(*args, **kwargs):
        cache = args[2] if len(args) > 2 else kwargs.get("kv_cache")
        if not model.training or not torch.is_grad_enabled() or cache is not None:
            return forward(*args, **kwargs)
        return compiled(*args, **kwargs)

    dispatch._nanochat_training_dispatch = graphs
    dispatch._nanochat_training_forward = forward
    model.forward = dispatch
    print("Inductor CUDA Graph requested" if graphs else "Training forward Compile Only", flush=True)


def configure_stage_execution(model, args, device, world_size=1, *, compile_default=False, eager_required=False):
    """Apply the stage's training-forward strategy and return the resolved mode."""
    mode = getattr(args, "execution_mode", None)
    can_graph = graph_enabled(args, device, world_size) and not eager_required
    if mode == "inductor-graph" and not can_graph:
        raise ValueError("inductor-graph requires one CUDA rank without expert/FFN sharding or eager-only features")
    if mode == "compile" and (eager_required or getattr(args, "expert_parallel", False)
                              or getattr(args, "ffn_sharding", False)):
        raise ValueError("Compile Only is unavailable for this stage's eager-only or sharded model")
    if mode == "eager":
        return "eager"
    if can_graph:
        enable_training_graphs(model)
        return "inductor-graph"
    if mode == "compile" or compile_default:
        enable_training_graphs(model, graphs=False)
        return "compile"
    return "eager"
