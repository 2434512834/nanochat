"""Reproducible offline Chinese Dense update benchmark on one CUDA GPU.

Example: python -m scripts.bench_dense_zh --dataset /mnt/d/data/nanochat/lccc_base
         --out research/benchmarks/round01
Only writes to a new output directory. No training checkpoint is read or replaced.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gc
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import threading
import time

import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer, get_token_bytes
from nanochat.training_config import base_batch_lr_scale
from nanochat.training_routes.decay import base_lr_multiplier

BACKENDS = {"math": "MATH", "flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION",
            "cudnn": "CUDNN_ATTENTION"}
OPS = {"math": "_scaled_dot_product_attention_math", "flash": "_scaled_dot_product_flash_attention",
       "efficient": "_scaled_dot_product_efficient_attention", "cudnn": "_scaled_dot_product_cudnn_attention"}
OPTIMIZERS = ("muon", "adamw")
VALID_BATCHES = 4


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    # No in-place replacement of previous trials, even on accidental re-use.
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def pack(tokenizer, texts, batches, batch, seq):
    ids = []
    bos = tokenizer.get_bos_token_id()
    size = batches * batch * (seq + 1)
    for start in range(0, len(texts), 512):
        for encoded in tokenizer.encode(texts[start:start + 512], prepend=bos, num_threads=1):
            ids.extend(encoded)
        if len(ids) >= size:
            break
    if len(ids) < size:
        raise ValueError(f"Not enough unique input tokens: {len(ids)} < {size}")
    data = torch.tensor(ids[:size], dtype=torch.long).view(batches, batch, seq + 1)
    x, y = data[..., :-1], data[..., 1:].clone()
    y.masked_fill_(y == bos, -1)
    if not y.ne(-1).any(dim=(1, 2)).all():
        raise ValueError("No supervised tokens in a batch")
    return x.contiguous(), y


def corpus(args):
    files = {}
    seen = set()
    samples = {}
    for split, limit in (("train", 30000), ("val", 4000)):
        path = sorted((args.dataset / split).glob("*.parquet"))[0]
        rows = next(pq.ParquetFile(path).iter_batches(batch_size=limit, columns=["text"]))
        texts = []
        for text in rows.column(0).to_pylist():
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Unexpected empty or invalid document")
            key = " ".join(text.split())
            if key not in seen:
                texts.append(text)
                seen.add(key)
        files[split] = dict(path=str(path.relative_to(args.dataset)), sha256=digest(path.read_bytes()),
                            rows=len(rows), unique_rows=len(texts))
        samples[split] = texts
    tok = RustBPETokenizer.train_from_iterator(iter(samples["train"]), args.vocab)
    if tok.get_vocab_size() != args.vocab:
        raise RuntimeError("Training sample did not produce the requested tokenizer size")
    result = []
    for split, count in (("train", args.steps + args.warmup), ("val", VALID_BATCHES)):
        x, y = pack(tok, samples[split], count, args.batch, args.seq)
        files[split].update(token_digest=digest(x.numpy().tobytes() + y.numpy().tobytes()),
                            targets_per_step=y.ne(-1).sum((1, 2)).tolist())
        result.append((x, y))
    return (*result, get_token_bytes(tokenizer=tok),
            dict(files=files, tokenizer_sha256=digest(tok.to_snapshot_bytes()), vocab=tok.get_vocab_size()))


def build(args, optimizer, device):
    torch.manual_seed(args.seed)
    cfg = GPTConfig(n_layer=2, n_head=4, n_kv_head=args.kv_heads, n_embd=256, sequence_len=args.seq,
                    vocab_size=args.vocab, window_pattern="L", compute_dtype="bfloat16",
                    embedding_precision="C", ffn_activation="relu2")
    with torch.device(device):
        model = GPT(cfg)
        model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    scale = base_batch_lr_scale(args.batch * args.seq)
    opt = model.setup_optimizer(unembedding_lr=.004 * scale, embedding_lr=.2 * scale,
                                matrix_lr=.02 * scale, scalar_lr=.5 * scale, weight_decay=.28 * scale)
    if optimizer == "adamw":
        # Share AdamW kernels, per-group base LR, WD, clipping and training loop.
        # Only the mixed optimizer's matrix groups are replaced.
        for group in opt.param_groups:
            if group["kind"] == "muon":
                for key in ("block_rows", "momentum", "ns_steps", "beta2", "use_bf16"):
                    group.pop(key, None)
                group.update(kind="adamw", betas=(.9, .95), eps=1e-8)
    opt.set_gradient_policy(1.)
    return model.train(), opt


def multiplier(args, step):
    return base_lr_multiplier(step, args.steps + args.warmup, args.warmup, .5, .1, "cosine")


def flat(tensors):
    return torch.cat([t.detach().float().reshape(-1) for t in tensors])


def update(args, model, opt, train, step, capture=None):
    factor = multiplier(args, step)
    for group in opt.param_groups:
        group["lr"] = factor * group["initial_lr"]
    opt.zero_grad(set_to_none=True)
    x, y = train[0][step], train[1][step]
    loss = model(x, y)
    loss.backward()
    if capture is not None:
        params = [p for p in model.parameters() if p.requires_grad]
        before = flat(params)
        capture["gradient"] = flat(p.grad for p in params)
        capture["loss"] = loss.detach().reshape(1)
    opt.step()
    if capture is not None:
        capture["delta"] = flat(params) - before
    return loss.detach(), opt.last_step_stats["global_grad_norm"]


@torch.no_grad()
def validate(model, val):
    model.eval()
    x, y, lengths = val
    nats = sum(model(a, b, loss_reduction="sum").double() for a, b in zip(x, y, strict=True))
    scored = y[y != -1]
    ce = nats.item() / scored.numel()
    bpb = nats.item() / (math.log(2) * int(lengths[scored].long().sum()))
    model.train()
    if not math.isfinite(ce + bpb):
        raise FloatingPointError("Nonfinite validation")
    return dict(ce=ce, bpb=bpb)


def difference(x, ref):
    if x.shape != ref.shape or x.dtype != ref.dtype:
        raise ValueError("Numerical comparison layout differs")
    error = (x - ref).float()
    return dict(max_abs=error.abs().max().item(),
                relative_l2=(error.norm() / ref.float().norm().clamp_min(1e-30)).item())


def tree_equal(a, b):
    if type(a) is not type(b):
        return False
    if torch.is_tensor(a):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(tree_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(tree_equal(i, j) for i, j in zip(a, b))
    return a == b


def snapshot(args, model, opt, cursor):
    return dict(model=model.state_dict(), optimizer=opt.state_dict(), cursor=cursor,
                next_multiplier=multiplier(args, cursor), rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state())


def audit_resume(args, variant, train, val, reference):
    model, opt = build(args, variant, "cuda")
    sample = {}
    initial = validate(model, val)
    losses, norms = [], []
    with tempfile.TemporaryFile() as checkpoint:
        for step in range(4):
            # Zero-initialized residual output projections can hide numerical
            # differences on the first forward. Compare the fourth step too.
            capture = {} if step in (0, 3) else None
            if capture is not None:
                with torch.no_grad():
                    capture["logits"] = model(train[0][step, :1])[:, :32].clone()
            loss, norm = update(args, model, opt, train, step, capture)
            if capture is not None:
                sample.update({f"{k}_{step + 1}": v for k, v in capture.items()})
            losses.append(loss.item())
            norms.append(norm)
            if step == 1:
                torch.save(snapshot(args, model, opt, 2), checkpoint)
        original = snapshot(args, model, opt, 4)
        checkpoint.seek(0)
        saved = torch.load(checkpoint, weights_only=True)
    restored_model, restored_opt = build(args, variant, "cuda")
    restored_model.load_state_dict(saved["model"])
    restored_opt.load_state_dict(saved["optimizer"], require_initialized=True)
    torch.set_rng_state(saved["rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    if multiplier(args, saved["cursor"]) != saved["next_multiplier"]:
        raise RuntimeError("Scheduler mismatch")
    resumed_losses = []
    for step in range(saved["cursor"], 4):
        resumed_losses.append(update(args, restored_model, restored_opt, train, step)[0].item())
    resumed = snapshot(args, restored_model, restored_opt, 4)
    exact = {key: tree_equal(original[key], resumed[key]) for key in original}
    exact["losses"] = losses[2:] == resumed_losses
    errors = {key: difference(value, reference[key]) for key, value in sample.items()} if reference else {}
    if not all(torch.isfinite(v).all() for v in sample.values()):
        raise FloatingPointError("Nonfinite first update")
    return (dict(losses=losses, norms=norms, resumed_tail=resumed_losses, exact=exact, errors=errors,
                 resume_parameter_error=difference(flat(model.parameters()), flat(restored_model.parameters())),
                 val0=initial, val4=validate(model, val)), sample)


@contextmanager
def gpu_samples():
    """Sample whole-device utilization. Driver windows can overlap; keep sample counts."""
    rows = []
    if not shutil.which("nvidia-smi"):
        yield rows
        return
    line_buffer = ["stdbuf", "-oL"] if shutil.which("stdbuf") else []
    proc = subprocess.Popen([*line_buffer, "nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                             "--format=csv,noheader,nounits", "--loop-ms=100"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def read():
        for line in proc.stdout:
            data = line.strip().split(", ")
            if len(data) == 2 and all(x.isdigit() for x in data):
                rows.append((time.perf_counter(), *map(int, data)))

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    try:
        yield rows
    finally:
        proc.terminate()
        proc.wait()
        thread.join()
        proc.stdout.close()


def profile_step(args, backend, model, opt, train):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        update(args, model, opt, train, args.warmup + args.steps - 1)
        torch.cuda.synchronize()
    events = prof.events()
    kernels = [e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA
               and not e.name.startswith(("Memcpy", "Memset"))]
    ops = sorted({e.name for e in events if "scaled_dot_product" in e.name})
    if not any(OPS[backend] in op for op in ops):
        raise RuntimeError(f"Requested {backend} not observed in profile: {ops}")
    launches = sum(e.name.startswith(("cudaLaunchKernel", "cuLaunchKernel")) for e in events)
    return dict(ops=ops, launch_calls=launches or None, gpu_kernel_events=len(kernels) or None,
                first_kernel_names=list(dict.fromkeys(kernels))[:5])


def trial(args, backend, variant, train, val, samples, profile):
    gc.collect()
    torch.cuda.empty_cache()
    model, opt = build(args, variant, "cuda")
    losses, norms = [], []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps + 1)]
    for event in events:
        event.record()
    for step in range(args.warmup):
        loss, norm = update(args, model, opt, train, step)
        losses.append(loss)
        norms.append(norm)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    cpu = time.process_time()
    start = time.perf_counter()
    events[0].record()
    for step in range(args.steps):
        loss, norm = update(args, model, opt, train, args.warmup + step)
        losses.append(loss)
        norms.append(norm)
        events[step + 1].record()
    torch.cuda.synchronize()
    end = time.perf_counter()
    elapsed, process_seconds = end - start, time.process_time() - cpu
    peak = torch.cuda.max_memory_allocated() / 2**20
    reserved = torch.cuda.max_memory_reserved() / 2**20
    gpu_ms = [a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)]
    activity = [(u, m) for t, u, m in samples if start <= t < end]
    curve = torch.stack(losses).float().tolist()
    moments = [t for s in opt.state.values() for t in s.values() if torch.is_tensor(t)]
    if not (all(math.isfinite(x) for x in curve + norms)
            and all(torch.isfinite(t).all() for t in [*model.parameters(), *moments])):
        raise FloatingPointError("Nonfinite loss, norm, weights or moments")
    metrics = dict(tokens_s=args.batch * args.seq * args.steps / elapsed, wall_s=elapsed,
                   step_ms=elapsed * 1000 / args.steps, gpu_ms=statistics.mean(gpu_ms),
                   peak_mib=peak, reserved_mib=reserved, cpu_pct=process_seconds / elapsed * 100,
                   gpu_pct=statistics.mean(u for u, _ in activity) if activity else None,
                   gpu_samples=len(activity), device_peak_mib=max((m for _, m in activity), default=None),
                   mean_grad=statistics.mean(norms[args.warmup:]), clip_count=sum(x > 1 for x in norms),
                   first_loss=curve[0], last_loss=curve[-1], tail10=statistics.mean(curve[-10:]),
                   **validate(model, val))
    trace = profile_step(args, backend, model, opt, train) if profile else None
    return dict(metrics=metrics, losses=curve, gradient_norms=norms,
                gpu_events_ms=gpu_ms, profile=trace, nonfinite=False)


def summarize(rows):
    out = {}
    for case in sorted({row["case"] for row in rows}):
        selected = [r["metrics"] for r in rows if r["case"] == case]
        out[case] = {}
        for key in selected[0]:
            values = [r[key] for r in selected if r[key] is not None]
            if not values:
                continue
            mean = statistics.mean(values)
            sd = statistics.stdev(values) if len(values) > 1 else None
            out[case][key] = dict(n=len(values), mean=mean, sample_sd=sd,
                                  cv_pct=100 * sd / abs(mean) if sd is not None and mean else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backends", choices=list(BACKENDS), nargs="+", default=list(BACKENDS))
    parser.add_argument("--optimizers", choices=OPTIMIZERS, nargs="+", default=list(OPTIMIZERS))
    parser.add_argument("--kv-heads", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--vocab", type=int, default=13000)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if (min(args.batch, args.seq, args.warmup, args.steps, args.repeats) < 1
            or args.warmup + args.steps <= 4 or args.backends[0] != "math"
            or len(set(args.backends)) != len(args.backends) or len(set(args.optimizers)) != len(args.optimizers)):
        parser.error("Expected unique arms, math first, positive dimensions and >4 total updates")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Requires a BF16 CUDA GPU")
    args.out.mkdir(parents=True, exist_ok=False)
    train_cpu, valid_cpu, byte_counts, provenance = corpus(args)
    train = tuple(t.cuda() for t in train_cpu)
    val = tuple(t.cuda() for t in (*valid_cpu, byte_counts))
    model, optimizer = build(args, "muon", "cuda")
    params = {k: v for k, v in vars(args).items() if k not in ("dataset", "out")}
    manifest = dict(args=params, data=provenance, config=asdict(model.config),
                    parameters=sum(p.numel() for p in model.parameters()),
                    lr_factors=[multiplier(args, i) for i in range(args.warmup + args.steps)],
                    groups=[{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups],
                    python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), hardware=torch.cuda.get_device_name(),
                    capability=torch.cuda.get_device_capability(), tf32=torch.backends.cuda.matmul.allow_tf32,
                    dependencies={p: version(p) for p in ("rustbpe", "tiktoken", "pyarrow", "triton")},
                    sources={str(p): digest(p.read_bytes()) for p in (
                        Path("scripts/bench_dense_zh.py"), Path("nanochat/gpt.py"), Path("nanochat/optim.py"),
                        Path("nanochat/flash_attention.py"), Path("nanochat/tokenizer.py"))})
    if shutil.which("nvidia-smi"):
        manifest["driver"] = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=driver_version",
                                                      "--format=csv,noheader"], text=True).strip()
    write_json(args.out / "manifest.json", manifest)
    print("tokenizer", provenance["tokenizer_sha256"], "parameters", manifest["parameters"], flush=True)
    del model, optimizer
    arms = []
    refs = {}
    unsupported = {}
    for backend in args.backends:
        for variant in args.optimizers:
            case = f"{backend}-{variant}"
            try:
                with sdpa_kernel(getattr(SDPBackend, BACKENDS[backend])):
                    result, sample = audit_resume(args, variant, train, val, refs.get(variant))
            except RuntimeError as exc:
                if backend == "math" or not any(s in str(exc) for s in ("No available kernel",
                                                "No viable backend", "No execution plans support")):
                    raise
                unsupported[case] = str(exc)
                print("unsupported", case, exc, flush=True)
                continue
            if backend == "math":
                refs[variant] = sample
            write_json(args.out / f"audit-{case}.json", result)
            print("audit", case, result["exact"], flush=True)
            arms.append((backend, variant))
    del refs, sample
    rows = []
    with gpu_samples() as samples:
        for index in range(args.repeats):
            # Move the start position and alternate order between repetitions.
            off = index % len(arms)
            order = arms[off:] + arms[:off]
            for backend, variant in (reversed(order) if index % 2 else order):
                case = f"{backend}-{variant}"
                with sdpa_kernel(getattr(SDPBackend, BACKENDS[backend])):
                    row = trial(args, backend, variant, train, val, samples, profile=index == 0)
                row.update(case=case, repeat=index + 1)
                write_json(args.out / f"trial-{index + 1}-{case}.json", row)
                print("trial", index + 1, case, row["metrics"], flush=True)
                rows.append(row)
    write_json(args.out / "summary.json", dict(unsupported=unsupported, results=summarize(rows)))


if __name__ == "__main__":
    main()
