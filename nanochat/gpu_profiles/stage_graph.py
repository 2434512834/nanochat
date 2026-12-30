"""Use Inductor CUDA graph trees for post-training with external loss functions."""
import functools
import os

import torch

from nanochat.gpt_compile import compile_isolated
from nanochat.gpu_profiles.execution_mode import COMPILE_OPTIONS


def graph_blocker(args, device, world_size=1, *, eager_required=False):
    if getattr(args, "cuda_graph", "on") != "on":
        return "disabled by execution policy"
    if torch.device(device).type != "cuda" or world_size != 1:
        return "requires one CUDA rank"
    if getattr(args, "expert_parallel", False) or getattr(args, "ffn_sharding", False):
        return "expert or FFN sharding is active"
    if eager_required:
        return "an eager-only training feature is active"
    return None


def graph_enabled(args, device, world_size=1):
    return graph_blocker(args, device, world_size) is None


def admit_training_graph(args, device, world_size=1, *, eager_required=False):
    required = getattr(args, "_graph_required", False) or getattr(args, "execution_mode", None) == "inductor-graph"
    reason = graph_blocker(args, device, world_size, eager_required=eager_required)
    if required and reason is None and os.environ.get("TORCH_COMPILE_DISABLE") == "1":
        reason = "Torch Compile is disabled by TORCH_COMPILE_DISABLE"
    if required and reason is not None:
        raise ValueError(f"Cannot enable Inductor CUDA Graph: {reason}")
    if reason is None:
        return True
    if getattr(args, "cuda_graph", "on") == "on":
        print(f"Inductor CUDA Graph skipped: {reason}", flush=True)
    return False


def enable_training_graphs(model, *, graphs=True, required=False):
    # Preserve parameter names and keep sampling, reference scoring and evaluation eager.
    forward = model.forward
    if (getattr(forward, "_nanochat_training_dispatch", None) is graphs
            and getattr(forward, "_nanochat_graph_required", False) == required):
        return
    forward = getattr(forward, "_nanochat_training_forward", forward)
    options = {"mode": "reduce-overhead"} if graphs else {"options": COMPILE_OPTIONS}
    compiled = compile_isolated(forward, dynamic=False, **options)
    if graphs and required:
        from torch._dynamo.utils import counters
        before = counters["inductor"]["cudagraph_skips"]

        def check_capture():
            if counters["inductor"]["cudagraph_skips"] > before:
                raise RuntimeError("Explicit Inductor CUDA Graph could not capture the training region")
    else:
        check_capture = None

    @functools.wraps(forward)
    def dispatch(*args, **kwargs):
        if check_capture is not None:
            check_capture()
        cache = args[2] if len(args) > 2 else kwargs.get("kv_cache")
        if not model.training or not torch.is_grad_enabled() or cache is not None:
            return forward(*args, **kwargs)
        result = compiled(*args, **kwargs)
        if check_capture is not None:
            check_capture()
        return result

    dispatch._nanochat_training_dispatch = graphs
    dispatch._nanochat_graph_required = required
    dispatch._nanochat_training_forward = forward
    model.forward = dispatch
    print("Inductor CUDA Graph requested" if graphs else "Training forward Compile Only", flush=True)


def configure_stage_execution(model, args, device, world_size=1, *, compile_default=False, eager_required=False):
    """Apply the stage's training-forward strategy and return the resolved mode."""
    mode = getattr(args, "execution_mode", None)
    can_graph = admit_training_graph(args, device, world_size, eager_required=eager_required)
    if mode == "compile" and (eager_required or getattr(args, "expert_parallel", False)
                              or getattr(args, "ffn_sharding", False)):
        raise ValueError("Compile Only is unavailable for this stage's eager-only or sharded model")
    if mode == "eager":
        return "eager"
    if can_graph:
        enable_training_graphs(model, required=getattr(args, "_graph_required", False) or mode == "inductor-graph")
        return "inductor-graph"
    if mode == "compile" or compile_default:
        enable_training_graphs(model, graphs=False)
        return "compile"
    return "eager"
