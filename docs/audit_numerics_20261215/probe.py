"""Single-CUDA audit probe. Use an isolated output directory and the prior LCCC smoke artifacts."""

from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, process_time

import pyarrow.parquet as pq
import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint
from nanochat.dataset import get_parquet_paths
from nanochat.gpt import GPT
from nanochat.model_config import load_model_config_json
from nanochat.optim import MuonAdamW
from nanochat.tokenizer import RustBPETokenizer, get_token_bytes
from tasks.lccc import LCCC, render_lccc_conversation


SEED = 20261215
DEVICE = torch.device("cuda:0")
ROOT = Path(sys.argv[1])
DATASET = Path("/hy-tmp/nanochat-audit-20261215-b7ceb47/smoke-parquet/lccc_base")
TOKENIZER_DIR = Path("/hy-tmp/nanochat-validation-audit-20261215/fixed1-preset/run/tokenizer")
torch.set_float32_matmul_precision("highest")
tokenizer = RustBPETokenizer.from_directory(TOKENIZER_DIR)
config = load_model_config_json(ROOT / "model-config.json")
T = config.sequence_len


def new_model(embedding="C", compute_dtype="bfloat16"):
    torch.manual_seed(SEED)
    model_config = replace(config, embedding_precision=embedding, compute_dtype=compute_dtype)
    with torch.device(DEVICE):
        model = GPT(model_config)
    model.init_weights()
    model.configure_attention_backend(DEVICE, "sdpa")
    return model


def base_batches(split, count):
    ids = []
    for path in get_parquet_paths(split, DATASET):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["text"]):
            for row in batch.column(0).to_pylist():
                ids.extend(tokenizer.encode(row, prepend=tokenizer.get_bos_token_id()))
            if len(ids) >= count * (T + 1):
                rows = torch.tensor(ids[:count * (T + 1)], device=DEVICE).view(count, T + 1)
                return [(row[:, :-1].contiguous(), row[:, 1:].contiguous()) for row in rows.split(1)]
    raise ValueError(f"Too few tokens in {split}")


def sft_batch(split, count):
    task = LCCC(DATASET, split)
    pairs = []
    bos = tokenizer.get_bos_token_id()
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    for index in range(task.num_examples()):
        rendered = render_lccc_conversation(tokenizer, task.get_example(index), T + 1, assistant_end)
        if rendered is None:
            continue
        ids, mask = rendered
        targets = [token if selected else -1 for token, selected in zip(ids[1:], mask[1:])]
        pairs.append((ids[:-1] + [bos] * (T + 1 - len(ids)), targets + [-1] * (T - len(targets))))
        if len(pairs) == count:
            break
    if len(pairs) != count:
        raise ValueError(f"Too few dialogues in {split}")
    x, y = zip(*pairs)
    return torch.tensor(x, device=DEVICE), torch.tensor(y, device=DEVICE)


def relative(candidate, reference):
    candidate, reference = candidate.double(), reference.double()
    return ((candidate - reference).norm() / reference.norm().clamp_min(1e-30)).item()


def time_step(model, optimizer, batches, capacity=None, measure=True):
    torch.cuda.synchronize()
    wall_start = perf_counter()
    cpu_start = process_time()
    stats = {}

    def phase(name, fn):
        if not measure:
            return fn()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        before = perf_counter()
        cpu_before = process_time()
        result = fn()
        process_ms = (process_time() - cpu_before) * 1e3
        cpu_ms = (perf_counter() - before) * 1e3
        stop.record()
        stats.setdefault(name, []).append((start, stop, cpu_ms, process_ms))
        return result

    optimizer.zero_grad(set_to_none=True)
    total_targets = sum(batch[2] for batch in batches)
    losses = []
    for x, y, _ in batches:
        loss = phase("forward", lambda: model(x, y, loss_reduction="sum", sparse_lm_head_capacity=capacity,
                                              sparse_lm_head_targets_verified=capacity is not None))
        losses.append(loss.detach())
        phase("backward", lambda: (loss / total_targets).backward())
    phase("optimizer", optimizer.step)
    before_sync = perf_counter()
    torch.cuda.synchronize()
    end = perf_counter()
    if not measure:
        return None, (torch.stack(losses).sum() / total_targets).item()
    row = {}
    for name, values in stats.items():
        row[f"{name}_gpu_ms"] = sum(start.elapsed_time(stop) for start, stop, _, _ in values)
        row[f"{name}_cpu_dispatch_including_internal_waits_ms"] = sum(value[2] for value in values)
        row[f"{name}_cpu_process_ms"] = sum(value[3] for value in values)
    row.update(sync_tail_ms=(end-before_sync)*1e3, step_wall_ms=(end-wall_start)*1e3,
               step_cpu_process_ms=(process_time()-cpu_start)*1e3,
               input_tokens_per_second=sum(x.numel() for x, _, _ in batches)/(end-wall_start),
               valid_tokens_per_second=total_targets/(end-wall_start),
               forward_calls=len(batches), backward_calls=len(batches))
    return row, (torch.stack(losses).sum() / total_targets).item()


@torch.no_grad()
def eval_batch(model, x, y):
    token_bytes = get_token_bytes(device=DEVICE, tokenizer=tokenizer)
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin = perf_counter()
    cpu_before = process_time()
    start.record()
    losses = model(x, y, loss_reduction="none")
    counts = token_bytes[y.clamp_min(0)].flatten()
    selected = (y.flatten() != -1) & (counts > 0)
    nats = losses.flatten()[selected].double().sum()
    scored_bytes = counts[selected].sum()
    stop.record()
    wait = perf_counter()
    torch.cuda.synchronize()
    end = perf_counter()
    return {"bpb": nats.item() / (math.log(2) * scored_bytes.item()), "gpu_ms": start.elapsed_time(stop),
            "cpu_dispatch_ms": (wait-begin)*1e3, "sync_tail_ms": (end-wait)*1e3,
            "cpu_process_ms": (process_time()-cpu_before)*1e3,
            "wall_ms": (end-begin)*1e3, "forward_calls": 1, "backward_calls": 0,
            "input_tokens_per_second": x.numel()/(end-begin), "scored_bytes": scored_bytes.item()}


def memory():
    return {"allocated_peak_bytes": torch.cuda.max_memory_allocated(),
            "reserved_peak_bytes": torch.cuda.max_memory_reserved()}


def bench_steps(mode, batches, val, capacity=None):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = new_model()
    optimizer = model.setup_optimizer()
    for _ in range(3):
        time_step(model, optimizer, batches, capacity, measure=False)
    samples = [time_step(model, optimizer, batches, capacity)[0] for _ in range(9)]
    result = {"median": {key: median(row[key] for row in samples) for key in samples[0]}, "samples": samples,
              "evaluation": eval_batch(model.eval(), *val), **memory()}
    if mode == "base_accum2":
        torch.cuda.synchronize()
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record()
        start = perf_counter()
        cpu_start = process_time()
        save_checkpoint(ROOT / "bench-checkpoint", 12, model.state_dict(), optimizer.state_dict(),
                        {"model_config": asdict(model.config)}, tokenizer=tokenizer)
        finished = perf_counter()
        cpu_ms = (process_time()-cpu_start)*1e3
        end_event.record()
        torch.cuda.synchronize()
        result["checkpoint"] = {"wall_ms": (finished-start)*1e3, "cpu_process_ms": cpu_ms,
                                "cuda_event_span_including_host_io_ms": start_event.elapsed_time(end_event),
                                "sync_tail_ms": (perf_counter()-finished)*1e3,
                                "forward_calls": 0, "backward_calls": 0,
                                "bytes": sum(p.stat().st_size for p in (ROOT / "bench-checkpoint").rglob("*") if p.is_file())}
    return result


def sparse_parity(x, y, capacity):
    model = new_model()
    stock = model(x, y, loss_reduction="none")
    stock.sum().backward()
    grads = [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    actual = model(x, y, loss_reduction="none", sparse_lm_head_capacity=capacity)
    actual.sum().backward()
    differences = [relative(p.grad, grad) for p, grad in zip(model.parameters(), grads) if grad is not None]
    fallback = model(x, y, loss_reduction="none", sparse_lm_head_capacity=1)
    return {"loss_vector_max_abs": (stock-actual).abs().max().item(), "max_parameter_grad_relative_l2": max(differences),
            "fallback_equal": torch.equal(stock, fallback), "ignored_nonzero": int(actual.flatten()[y.flatten()<0].count_nonzero())}


def embedding(mode, batches, val):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = new_model(mode)
    optimizer = model.setup_optimizer()
    w = model.transformer.wte.weight
    initial = w.detach().float().clone()
    losses = []
    for step in range(8):
        _, loss = time_step(model, optimizer, [batches[step % len(batches)]], measure=False)
        losses.append(loss)
    moments = optimizer.state[w]
    final = w.detach().float()
    touched = torch.unique(torch.cat([batch[0].flatten() for batch in batches]))
    result = {"losses": losses, "weight_update_relative_l2": relative(final, initial),
              "touched_weight_update_relative_l2": relative(final[touched], initial[touched]),
              "touched_elements_changed_fraction": (final[touched] != initial[touched]).float().mean().item(),
              "embedding_weight_dtype": str(w.dtype), "moment_dtype": str(moments["exp_avg"].dtype),
              "eval": eval_batch(model.eval(), *val), **memory()}
    return result, (moments["exp_avg"].detach().cpu(), moments["exp_avg_sq"].detach().cpu())


def nonfinite_checkpoint():
    model = new_model()
    optimizer = model.setup_optimizer()
    w = model.lm_head.weight
    with torch.no_grad():
        w.flatten()[0] = float("nan")
    optimizer.state[w].update(step=1, exp_avg=torch.full_like(w, float("inf")), exp_avg_sq=torch.ones_like(w))
    path = ROOT / "injected-checkpoint"
    save_checkpoint(path, 1, model.state_dict(), optimizer.state_dict(),
                    {"model_config": asdict(model.config)}, tokenizer=tokenizer)
    weights, state, _, _ = load_checkpoint_with_tokenizer(path, 1, "cpu", load_optimizer=True)
    return {"nan_weight_reloaded": not bool(torch.isfinite(weights["lm_head.weight"]).all()),
            "inf_moment_reloaded": any(not bool(torch.isfinite(entry["exp_avg"]).all())
                                       for entry in state["state"].values())}


def finite_input_overflow():
    parameter = torch.nn.Parameter(torch.tensor([3.0], device=DEVICE))
    optimizer = MuonAdamW([dict(kind="adamw", params=[parameter], lr=3e38, weight_decay=1., eps=1e-10,
                                betas=(0.8, 0.96))])
    parameter.grad = torch.tensor([-1.0], device=DEVICE)
    optimizer.step()
    return {"optimizer_returned": True, "parameter_finite": bool(torch.isfinite(parameter).all()),
            "moments_finite": all(bool(torch.isfinite(optimizer.state[parameter][key]).all())
                                  for key in ("exp_avg", "exp_avg_sq"))}


def main():
    base = base_batches("train", 4)
    val = base_batches("val", 1)[0]
    sft = sft_batch("train", 2)
    sft_val = sft_batch("val", 2)
    base = [(x, y, y.numel()) for x, y in base]
    count = int((sft[1] >= 0).sum())
    capacity = 2 ** (count-1).bit_length()
    assert 0 < count <= capacity < sft[1].numel()
    report = {"seed": SEED, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "model_config": asdict(config), "dataset": str(DATASET), "fixed_batches_sha256": hashlib.sha256(
                  b"".join(t.cpu().numpy().tobytes() for a in (*base, val, sft, sft_val) for t in a[:2])).hexdigest(),
              "sft_supervised": count, "sft_positions": sft[1].numel(), "sparse_capacity": capacity,
              "sparse_parity": sparse_parity(*sft, capacity), "nonfinite_checkpoint": nonfinite_checkpoint(),
              "finite_input_overflow": finite_input_overflow(), "benchmark": {}, "embedding": {}}
    for name, batches, data, cap in (("base_accum1", base[:1], val, None), ("base_accum2", base[:2], val, None),
                                     ("sft_dense", [(*sft, count)], sft_val, None),
                                     ("sft_sparse", [(*sft, count)], sft_val, capacity)):
        report["benchmark"][name] = bench_steps(name, batches, data, cap)
    moments = {}
    for variant in "ABC":
        report["embedding"][variant], moments[variant] = embedding(variant, base, val)
    for variant in "AB":
        report["embedding"][variant]["embedding_m1_relative_l2_vs_C"] = relative(moments[variant][0], moments["C"][0])
        report["embedding"][variant]["embedding_m2_relative_l2_vs_C"] = relative(moments[variant][1], moments["C"][1])
        report["embedding"][variant]["final_loss_delta_vs_C"] = (report["embedding"][variant]["losses"][-1]
                                                              - report["embedding"]["C"]["losses"][-1])
    (ROOT / "bench.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
