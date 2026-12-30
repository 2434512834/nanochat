"""Offline, isolated A-F GDN + QSA CUDA training and inference trials."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import subprocess
import sys
import time

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.attention_report import hybrid_execution, package_version
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config

ATTENTION = dict(qsa_attention_backend="triton")
INDEX = dict(qsa_index_backend="triton", qsa_streaming_topk=True, qsa_index_tile=1024,
             qsa_compact_indices=True, qsa_selected_backward=True, qsa_index_reuse=True)
ROTARY = dict(qsa_dynamic_rope=True)
GROUPS = dict(A={}, B=ATTENTION, C=INDEX, D=ROTARY, E=ATTENTION | INDEX, F=ATTENTION | INDEX | ROTARY)
PAGED_INFERENCE_GROUPS = frozenset("DF")


def stats(values):
    mean = fmean(values)
    std = stdev(values) if len(values) > 1 else None
    return dict(n=len(values), mean=mean, std=std, cv=std / mean if std is not None and mean else None)


def make_model(group, length, seed):
    torch.manual_seed(seed)
    cfg = GPTConfig(sequence_len=length, vocab_size=512, n_layer=4, n_embd=256,
                    n_head=4, n_kv_head=2, qsa_budget=128, compute_dtype="bfloat16", **GROUPS[group])
    model = GPT(cfg).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    for block in model.transformer.h:
        block.attn.full_sequence_backend = "fla"
        # Exercise the selector gradient from the first diagnostic update.
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.02)
    if cfg.qsa_attention_backend == "triton":
        model.transformer.h[-1].attn.block_layout = True
    return model


def cache_for(model, capacity, *, paged):
    c = model.config
    return KVCache(1, c.n_kv_head, capacity, c.attention_head_dim, c.n_layer,
                   model.get_device(), model.compute_dtype, qsa_paged_cache=paged, **model.kv_cache_options())


def checked_backend(model, gdn="fla"):
    routes = hybrid_execution(model)
    expected = model.config.qsa_attention_backend
    if (routes["attention"] != {"3": expected}
            or routes["index"] != {"3": model.config.qsa_index_backend}
            or routes["gdn"] != dict.fromkeys(("0", "1", "2"), gdn)):
        raise RuntimeError(f"Expected {expected} and {gdn}, observed {routes}")
    return routes


def optimizer(model):
    return mixed_optimizer(model, lr=1.e-4, weight_decay=.01)


def step(model, opt, batch):
    opt.zero_grad(set_to_none=True)
    loss = model(batch[:, :-1], targets=batch[:, 1:])
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
    return torch.stack((loss.detach(), norm))


def snapshot(model, batch):
    opt = optimizer(model)
    weights = [p.detach().clone() for p in model.parameters()]
    loss, norm = step(model, opt, batch).tolist()
    checked_backend(model)
    layer = model.transformer.h[3].attn
    for p in (layer.index_q.weight, layer.index_k.weight, layer.c_proj.weight, model.transformer.h[0].attn.taps):
        if p.grad is None or not p.grad.count_nonzero():
            raise RuntimeError("Missing gradient in QSA/GDN")
    with torch.no_grad():
        grad = torch.cat([p.grad.float().flatten() for p in model.parameters() if p.grad is not None])
        delta = torch.cat([(p.float() - old.float()).flatten() for p, old in zip(model.parameters(), weights)])
        if not (math.isfinite(loss) and math.isfinite(norm) and grad.isfinite().all()
                and delta.isfinite().all() and delta.count_nonzero()):
            raise FloatingPointError("Invalid loss, gradient or parameter update")
    return loss, norm, grad, delta


def validate(group, length, seed, batch):
    a = make_model("A", length, seed)
    b = make_model(group, length, seed)
    b.load_state_dict(a.state_dict())
    # Compare inference on identical, unmodified weights.
    def logits(model, paged):
        with torch.inference_mode():
            model.eval()
            cache = cache_for(model, length + 1, paged=paged)
            out = [model(x, kv_cache=cache, logits_mode="last").float()
                   for x in batch.split([length - 2, 2, 1], 1)]
            checked_backend(model, "scan")
            if cache.get_pos() != length + 1:
                raise RuntimeError("QSA cache cursor mismatch")
            model.train()
            return torch.cat(out, 1)

    x, y = logits(a, False), logits(b, group in PAGED_INFERENCE_GROUPS)
    torch.testing.assert_close(x, y, rtol=.03, atol=.003)
    ref_loss, ref_norm, ref_g, ref_delta = snapshot(a, batch)
    loss, norm, grad, delta = snapshot(b, batch)
    grad_err = (ref_g - grad).norm().item() / ref_g.norm().item()
    update_err = (ref_delta - delta).norm().item() / ref_delta.norm().item()
    # First-step AdamW is sensitive to sign changes near zero. Report this
    # separately from the full-gradient error and reject large deviations.
    metrics = dict(loss=loss, loss_abs=abs(ref_loss-loss), grad_norm=norm, ref_grad_norm=ref_norm,
                   grad_rel=grad_err, grad_max=(ref_g-grad).abs().max().item(),
                   update_rel=update_err, update_norm=delta.norm().item(),
                   logits_max=(x-y).abs().max().item())
    if abs(ref_loss-loss) > .002 or grad_err > .03 or update_err > .10:
        raise RuntimeError(f"BF16 quality gate failed: {metrics}")
    return metrics


def measure(fn, count):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    cpu = time.process_time()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(count + 1)]
    events[0].record()
    results = []
    for i in range(count):
        results.append(fn(i))
        events[i + 1].record()
    events[-1].synchronize()
    elapsed = time.monotonic() - start
    peak = torch.cuda.max_memory_allocated()
    usage = 100 * (time.process_time() - cpu) / elapsed
    times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    if not torch.stack(results).isfinite().all():
        raise FloatingPointError("Nonfinite result during measurement")
    # NVML reports the device's most recent sampling window, including other
    # processes. Sample after timing, never synchronize inside a measured step.
    utilization = torch.cuda.utilization() if package_version("nvidia-ml-py") else None
    return dict(ms=stats(times), ms_samples=times, peak_bytes=peak, cpu_pct=usage, elapsed_s=elapsed,
                gpu_utilization_sample_pct=utilization)


def source_digest():
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), root / "scripts/qsa_profile.py", root / "nanochat/gpt.py",
             root / "nanochat/engine.py", root / "nanochat/attention_report.py",
             *sorted((root / "nanochat/attention").glob("*.py"))]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def trial(group, length, args):
    source = source_digest()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    if package_version("fla-core") != "0.6.2":
        raise RuntimeError("This benchmark requires the tested fla-core==0.6.2")
    rng = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    data = torch.randint(512, (args.warmup + args.steps, 1, length + 1), device="cuda", generator=rng)
    quality = validate(group, length, args.seed, data[0])
    gc.collect()
    torch.cuda.empty_cache()
    model = make_model(group, length, args.seed)
    opt = optimizer(model)
    for i in range(args.warmup):
        if not step(model, opt, data[i]).isfinite().all():
            raise FloatingPointError("Nonfinite warmup")
    train = measure(lambda i, net=model, adam=opt: step(net, adam, data[i + args.warmup]), args.steps)
    train["input_tps"] = train["effective_tps"] = length * 1000 / train["ms"]["mean"]
    train["observed"] = checked_backend(model)
    if not torch.stack([p.isfinite().all() for p in model.parameters()]).all():
        raise FloatingPointError("Nonfinite parameter")
    del opt, model
    gc.collect()
    # Use identical weights in every inference arm, independent of AdamW drift.
    model = make_model(group, length, args.seed).eval()
    prompt = data[0, :, :length]
    paged = group in PAGED_INFERENCE_GROUPS
    with torch.inference_mode():
        capacity = 2 * length + args.decode
        token = data[0, :, -1:]

        def prefill(_):
            cache = cache_for(model, capacity, paged=paged)
            return model(prompt, kv_cache=cache, logits_mode="last")

        # Warm every decode shape including the first newly completed group.
        # A power-of-two prompt can cross a Triton topk specialization boundary.
        temporary = cache_for(model, capacity, paged=paged)
        model(prompt, kv_cache=temporary, logits_mode="last")
        for _ in range(args.decode + 1):
            model(token, kv_cache=temporary, logits_mode="last")
        del temporary
        pre = measure(prefill, args.steps)
        pre["tps"] = length * 1000 / pre["ms"]["mean"]
        pre["observed"] = checked_backend(model, "chunk_delta")
        cache = cache_for(model, capacity, paged=paged)
        model(prompt, kv_cache=cache, logits_mode="last")
        pre["cache"] = cache.qsa_memory_bytes()
        model(token, kv_cache=cache, logits_mode="last")
        dec = measure(lambda i: model(token, kv_cache=cache, logits_mode="last"), args.decode)
        dec["tps"] = 1000 / dec["ms"]["mean"]
        dec["observed"] = checked_backend(model, "scan")
        dec["cache"] = cache.qsa_memory_bytes()
        if cache.get_pos() != length + args.decode + 1:
            raise RuntimeError("Invalid cache length")
    result = dict(group=group, length=length, model=bind_model_config(model.config), source_sha256=source,
                  decode_warmup=args.decode + 1, cache_capacity=capacity,
                  seed=args.seed, warmup=args.warmup, steps=args.steps, decode=args.decode,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  triton=package_version("triton"), fla=package_version("fla-core"), gdn_train="fla",
                  gdn_cached="torch", optimizer="Muon+AdamW", quality=quality, train=train,
                  prefill=pre, decode_stats=dec, inference_cache={"qsa_paged_cache": paged},
                  rope_bytes=model.cos.nbytes + model.sin.nbytes)
    if args.profile:
        from scripts.qsa_profile import profile_qsa
        x = torch.randn(1, length, model.config.n_embd, device="cuda", dtype=model.compute_dtype)
        result["profile"] = profile_qsa(model.transformer.h[3].attn, x, (model.cos[:, :length], model.sin[:, :length]))
    if source != source_digest():
        raise RuntimeError("QSA sources changed during measurement")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 1024, 2048, 4096, 8192, 12288])
    parser.add_argument("--groups", default="ABCDEF")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (min(args.runs, args.warmup, args.steps, args.decode) < 1 or min(args.lengths) <= 256
            or not args.groups or set(args.groups) - GROUPS.keys()):
        parser.error("Use groups A-F, positive samples and lengths above 256 for the compact baseline")
    if args.worker:
        if len(args.groups) != 1 or len(args.lengths) != 1:
            parser.error("One arm and length per worker")
        result = trial(args.groups, args.lengths[0], args)
        with args.output.open("x") as file:
            json.dump(result, file, allow_nan=False)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    source = source_digest()
    for length in args.lengths:
        for i in range(args.runs):
            for group in (args.groups if i % 2 == 0 else args.groups[::-1]):
                dest = args.output / f"{group}-{length}-{i}.json"
                cmd = [sys.executable, "-m", "scripts.bench_qsa", "--worker", "--output", str(dest),
                       "--lengths", str(length), "--groups", group, "--seed", str(args.seed),
                       "--steps", str(args.steps), "--warmup", str(args.warmup), "--decode", str(args.decode)]
                if args.profile and i == 0:
                    cmd.append("--profile")
                subprocess.run(cmd, check=True)
                row = json.loads(dest.read_text())
                if row["source_sha256"] != source:
                    raise RuntimeError("The comparison spans different QSA sources")
                print(dest, row["train"]["input_tps"], row["quality"], flush=True)
        summary = {}
        for group in args.groups:
            rows = [json.loads((args.output / f"{group}-{length}-{i}.json").read_text()) for i in range(args.runs)]
            summary[group] = {name: stats([r[key][metric] for r in rows]) for name, key, metric in (
                ("train", "train", "input_tps"), ("prefill", "prefill", "tps"),
                ("decode", "decode_stats", "tps"), ("peak", "train", "peak_bytes"))}
        (args.output / f"summary-{length}.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
