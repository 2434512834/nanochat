"""Single-layer CUDA diagnostics for an isolated QSA benchmark worker."""
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from nanochat.attention import qsa, qsa_index


def _annotate(stack, obj, name, scope):
    fn = getattr(obj, name)

    @wraps(fn)
    def wrapped(*args, **kwargs):
        with record_function(scope):
            return fn(*args, **kwargs)

    stack.enter_context(patch.object(obj, name, wrapped))


def _parents(event):
    while event is not None:
        yield event
        event = event.cpu_parent


_ATTENTION = {"qsa.attend", "aten::scaled_dot_product_attention"}


def _kernel_times(events, device):
    # The CUDA event ID matches the runtime/driver launch correlation ID.
    # Counting CPU operators or summing their inclusive times double-counts
    # many kernels. Kineto also emits GPU annotations spanning entire ranges.
    cpu = [e for e in events if e.device_type == torch.autograd.DeviceType.CPU]
    launches = {e.id: e for e in cpu if e.name.startswith(("cudaLaunchKernel", "cuLaunchKernel"))}
    kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA
               and e.device_index == device.index and not e.is_user_annotation
               and not e.name.startswith(("Memcpy", "Memset"))]
    if not kernels:
        raise RuntimeError("QSA profiling requires Kineto CUDA kernel events. Check CUPTI availability.")

    # The math SDPA backward can decompose into many autograd nodes, including
    # the gather scatter-adds. Follow forward sequence numbers across threads.
    attention_nodes = set()
    for e in cpu:
        if e.sequence_nr >= 0:
            scopes = {p.name for p in _parents(e)}
            if "qsa.forward" in scopes and scopes & _ATTENTION:
                attention_nodes.add(e.sequence_nr)

    times = Counter()
    counts = Counter()
    unmatched = 0
    for kernel in kernels:
        counts[kernel.name] += 1
        launch = launches.get(kernel.id)
        if launch is None:
            unmatched += 1
            continue
        path = list(_parents(launch))
        scopes = {p.name for p in path}
        forward = "qsa.forward" in scopes
        ms = kernel.device_time_total / 1000
        if "qsa.rank" in scopes:
            if not forward:
                times["index_replay"] += ms
            elif "_score_topk" in kernel.name:
                times["fused_score_topk"] += ms
            elif "qsa.topk" in scopes or "aten::topk" in scopes:
                times["topk"] += ms
            else:
                times["scoring"] += ms
        elif scopes & _ATTENTION:
            times["attention_forward" if forward else "attention_replay"] += ms
        elif not forward and any(p.name.startswith("autograd::engine::evaluate_function:")
                                 and p.sequence_nr in attention_nodes for p in path):
            times["attention_backward"] += ms
    fused = times["fused_score_topk"] > 0
    return dict(
        kernel_counts=dict(counts), kernel_launches=len(kernels),
        unmatched_kernel_launches=unmatched,
        index_total_ms=times["scoring"] + times["topk"] + times["fused_score_topk"],
        index_scoring_ms=None if fused else times["scoring"] or None,
        topk_ms=None if fused else times["topk"] or None,
        fused_score_topk_ms=times["fused_score_topk"] or None,
        index_replay_ms=times["index_replay"],
        attention_forward_ms=times["attention_forward"] or None,
        attention_backward_ms=(times["attention_backward"] + times["attention_replay"]
                               if times["attention_backward"] else None),
        attention_replay_ms=times["attention_replay"],
    )


def profile_qsa(layer, x, cos_sin):
    """Trace one training forward/backward outside the throughput measurements.

    Use an isolated process. Python scope annotations temporarily wrap the
    selector helpers shared by all layers. Parameter gradients are untouched.
    """
    if not x.is_cuda or torch.is_inference_mode_enabled():
        raise ValueError("Run profile_qsa on CUDA outside inference_mode")
    with torch.cuda.device(x.device), torch.enable_grad(), ExitStack() as stack:
        stack.enter_context(patch.object(layer, "training", True))
        stack.enter_context(patch.object(layer, "last_qsa_backend", None))
        for obj, fn, scope in (
            (layer, "_rank", "qsa.rank"), (qsa_index, "select_groups", "qsa.rank"),
            (qsa, "stable_indices", "qsa.topk"), (qsa_index, "_choose", "qsa.topk"),
            (qsa_index, "_merge", "qsa.topk"), (layer, "_attend_selected", "qsa.attend"),
            (layer, "_fused_attention", "qsa.attend"),
        ):
            _annotate(stack, obj, fn, scope)
        x = x.detach().requires_grad_()
        inputs = (x, *(p for p in layer.parameters() if p.requires_grad))
        dy = torch.full_like(x, x.numel() ** -.5)
        start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            start.record()
            with record_function("qsa.forward"):
                y = layer(x, cos_sin, (-1, 0), None)
            middle.record()
            grads = torch.autograd.grad(y, inputs, dy, allow_unused=True)
            end.record()
            end.synchronize()
        if not torch.stack([t.isfinite().all() for t in (y, *grads) if t is not None]).all():
            raise FloatingPointError("Nonfinite QSA output or gradient during profiling")
        result = _kernel_times(trace.events(), x.device)
        counts = result["kernel_counts"]
        if layer.last_qsa_backend in ("triton", "triton-block") and counts.get("_qsa_indexed", 0) < 2:
            raise RuntimeError("QSA trace did not observe indexed Triton forward and backward")
        if layer.index_backend == "triton" and not counts.get("_score_topk"):
            raise RuntimeError("QSA trace did not observe the requested Triton score + Top-K kernel")
        return dict(
            **result, layer_forward_ms=start.elapsed_time(middle), layer_backward_ms=middle.elapsed_time(end),
            attention_backend=layer.last_qsa_backend, index_backend=layer.index_backend,
            notes=("One QSA layer. CUDA events include tracing and dispatch delays. Component times sum "
                   "correlated Kineto GPU kernels, excluding copies and memsets. Index totals include "
                   "dot products, score reduction, routing and merges. Fused score + Top-K cannot be "
                   "split. Attention includes selected KV gather and backward includes attention replay."),
        )
