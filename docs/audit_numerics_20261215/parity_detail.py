"""Explain the size and location of dense/sparse gradient differences on real LCCC rows."""

from dataclasses import asdict
import json
import math
from time import perf_counter, process_time

import torch

from nanochat import checkpoint_manager
from nanochat.loss_eval import evaluate_bpb, evaluate_sft_metrics
from nanochat.tokenizer import get_token_bytes
from probe import DEVICE, ROOT, base_batches, new_model, sft_batch, tokenizer


def compare(x, y, dtype, warmed):
    model = new_model(compute_dtype=dtype)
    count = int((y >= 0).sum())
    if warmed:
        optimizer = model.setup_optimizer()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            model(x, y).backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    capacity = 2 ** (count - 1).bit_length()
    dense = model(x, y, loss_reduction="none")
    (dense.sum() / count).backward()
    dense_grad = {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}
    model.zero_grad(set_to_none=True)
    sparse = model(x, y, loss_reduction="none", sparse_lm_head_capacity=capacity)
    (sparse.sum() / count).backward()
    rows = []
    for name, param in model.named_parameters():
        if name not in dense_grad:
            continue
        baseline = dense_grad[name].double()
        difference = param.grad.double() - baseline
        norm = float(baseline.norm())
        delta = float(difference.norm())
        rows.append({"parameter": name, "dense_l2": norm, "difference_l2": delta,
                     "relative_l2": delta/max(norm, 1e-30), "max_abs": float(difference.abs().max())})
    return {"dtype": dtype, "warmed_updates": 3 if warmed else 0, "per_token_loss_max_abs": float((dense-sparse).abs().max()),
            "global_grad_relative_l2": math.sqrt(sum(row["difference_l2"] ** 2 for row in rows) /
                                                 sum(row["dense_l2"] ** 2 for row in rows)),
            "groups": sorted(rows, key=lambda row: row["relative_l2"], reverse=True)}


def profile_call(function):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
        start = perf_counter()
        cpu = process_time()
        result = function()
        cpu_ms = (process_time()-cpu)*1e3
        wall_ms = (perf_counter()-start)*1e3
        torch.cuda.synchronize()
    cuda_events = [event for event in profile.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    return result, {"cpu_process_ms": cpu_ms, "wall_ms": wall_ms, "cuda_event_count": len(cuda_events),
                    "cuda_activity_sum_ms": sum(event.time_range.elapsed_us() for event in cuda_events)/1e3}


def profiler_evidence():
    model = new_model()
    x, y = sft_batch("val", 2)
    base = base_batches("val", 1)[0]
    token_bytes = get_token_bytes(device=DEVICE, tokenizer=tokenizer)
    stop_id = tokenizer.encode_special("<|assistant_end|>")
    optimizer = model.setup_optimizer()
    model(*base_batches("train", 1)[0]).backward()
    optimizer.step()
    model.eval()
    def base_eval():
        return evaluate_bpb(model, iter([base]), 1, token_bytes)

    def sft_eval():
        return evaluate_sft_metrics(model, iter([(x, y, None)]), 1, token_bytes, stop_id)

    def save():
        checkpoint_manager.save_checkpoint(ROOT / "profiled-save", 1, model.state_dict(), optimizer.state_dict(),
                                           {"model_config": asdict(model.config)}, tokenizer=tokenizer)

    base_eval()
    sft_eval()
    bpb, base_metrics = profile_call(base_eval)
    sft, sft_metrics = profile_call(sft_eval)
    _, save_metrics = profile_call(save)
    return {"base_validation": {**base_metrics, "bpb": bpb}, "sft_validation": {**sft_metrics, "bpb": sft["bpb"]},
            "save": save_metrics}


x, y = sft_batch("train", 2)
rows = [compare(x, y, dtype, warmed) for dtype in ("float32", "bfloat16") for warmed in (False, True)]
(ROOT / "sparse-detail.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n", encoding="utf-8")
(ROOT / "validation-save-profile.json").write_text(json.dumps(profiler_evidence(), indent=2, allow_nan=False)+"\n",
                                                   encoding="utf-8")
