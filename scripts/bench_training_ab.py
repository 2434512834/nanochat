"""Single-GPU GPT update benchmark. Run python -m scripts.bench_training_ab --help."""
import argparse
import gc
import json
import math
import os
import statistics as stats
import time
from pathlib import Path

import torch

from scripts.optimization_profile import TrainingStepProfiler


def build(args, variant):
    from nanochat.gpt import GPT, GPTConfig

    torch.manual_seed(args.seed)
    cfg = GPTConfig(sequence_len=args.seq, vocab_size=8192, n_layer=args.layers,
                    n_embd=args.width, n_head=args.width // 64, n_kv_head=args.width // 64,
                    compute_dtype="bfloat16")
    with torch.device("cuda"):
        model = GPT(cfg)
        model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    model.loss_chunk_size = args.chunk if variant == "chunk" else 0
    model.recompute_mode = "block" if variant == "recompute" else "off"
    if args.optimizer == "nanochat":
        opt = model.setup_optimizer()
        for group in opt.param_groups:
            group["lr"] *= .02
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    return model.train(), opt


def update(model, opt, batch):
    if not batch.is_cuda:
        batch = batch.to("cuda", non_blocking=True)
    opt.zero_grad(set_to_none=True)
    loss = model(batch[:, :-1], targets=batch[:, 1:])
    loss.backward()
    opt.step()
    return loss.detach()


def check(args, batches):
    # Compare actual updates, not just the much larger absolute weights.
    snapshots = []
    errors = dict(loss=0., gradient=0., update=0.)
    failed = set()
    for label in "ab":
        model, opt = build(args, getattr(args, label))
        params = [p for p in model.parameters() if p.requires_grad]
        for i, batch in enumerate(batches[:args.check_steps]):
            before = [p.detach().float().clone() for p in params]
            loss = update(model, opt, batch)
            values = dict(loss=loss.float().cpu(),
                          gradient=torch.cat([p.grad.detach().float().flatten() for p in params
                                              if p.grad is not None]).cpu(),
                          update=torch.cat([(p.detach().float()-v).flatten()
                                            for p, v in zip(params, before)]).cpu())
            mask = [p.grad is not None for p in params]
            if label == "a":
                snapshots.append((mask, values))
                continue
            expected_mask, ref = snapshots[i]
            if mask != expected_mask:
                failed.add("gradient_mask")
            for key, x in values.items():
                y = ref[key]
                if x.shape != y.shape or not (x.isfinite().all() and y.isfinite().all()):
                    failed.add(key)
                    continue
                errors[key] = max(errors[key], (x.double()-y.double()).abs().max().item())
                if not torch.allclose(x, y, atol=args.atol, rtol=args.rtol):
                    failed.add(key)
        del model, opt, params, before
    return dict(max_abs_error=errors, failed=sorted(failed))


def trial(args, label, batches, profile=False):
    gc.collect()
    torch.cuda.empty_cache()
    model, opt = build(args, getattr(args, label))
    for batch in batches[:args.warmup]:
        update(model, opt, batch)
    torch.cuda.synchronize()
    if profile:
        profiler = TrainingStepProfiler(args.out / label, active_steps=args.profile)
        profiler.start()
        try:
            for i in range(args.profile + 1):
                update(model, opt, batches[args.warmup + i % args.steps])
                profiler.step()
        finally:
            profiler.close()
        return

    events = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps + 1)]
    for event in events:
        event.record()  # Initialize lazy CUDA handles outside the measurement.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    start = time.perf_counter()
    events[0].record()
    for event, batch in zip(events[1:], batches[args.warmup:]):
        losses.append(update(model, opt, batch))
        event.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    return dict(label=label, wall_ms=wall * 1000 / args.steps, peak_mib=peak,
                gpu_ms=[x.elapsed_time(y) for x, y in zip(events, events[1:])],
                losses=torch.stack(losses).float().tolist())


def summarize(rows, tokens):
    result = {}
    for label in "ab":
        selected = [r for r in rows if r["label"] == label]
        times = [r["wall_ms"] for r in selected]
        gpu = sorted(t for r in selected for t in r["gpu_ms"])
        result[label] = dict(wall_ms=stats.median(times), tokens_s=1000*tokens/stats.median(times),
                             gpu_p50=stats.median(gpu), gpu_p95=gpu[math.ceil(.95*len(gpu))-1],
                             wall_cv_pct=100*stats.pstdev(times)/stats.mean(times),
                             peak_mib=max(r["peak_mib"] for r in selected))
    gains = []
    for i in range(0, len(rows), 4):
        a, b, c, d = [r["wall_ms"] for r in rows[i:i+4]]
        gains.append(100*((a+d)/(b+c)-1))
    return result, gains


def verdict(gains, failed):
    if failed:
        return "数值检查失败"
    if len(gains) < 3 or min(gains) <= 0 <= max(gains):
        return "收益不明确"
    gain = stats.median(gains)
    if gain >= 5:
        return "明显提速"
    if gain >= 2:
        return "提速"
    return "降速" if gain < -2 else "收益不明确"


def report(args, rows, checks):
    summary, gains = summarize(rows, args.batch * args.seq)
    for row in rows:
        if not all(map(math.isfinite, row["losses"])):
            checks["failed"].append("nonfinite_loss")
            row["losses"] = [v if math.isfinite(v) else None for v in row["losses"]]
        elif not all(y is not None and math.isclose(x, y, abs_tol=args.atol, rel_tol=args.rtol)
                     for x, y in zip(row["losses"], rows[0]["losses"])):
            checks["failed"].append("loss_trajectory")
    checks["failed"] = sorted(set(checks["failed"]))
    decision = verdict(gains, checks["failed"])
    gpu = torch.cuda.get_device_name()
    result = dict(config=vars(args), gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda,
                  checks=checks, summary=summary, gains_pct=gains, verdict=decision, trials=rows)
    (args.out / "report.json").write_text(
        json.dumps(result, indent=2, default=str, ensure_ascii=False, allow_nan=False), encoding="utf8")
    lines = ["# GPT 单卡训练对照", "", f"{gpu} · {args.optimizer} · {args.rounds} 轮 ABBA",
             "", f"**{decision}**，各轮吞吐变化的中位数为 {stats.median(gains):+.2f}%。",
             "", "|方案|每步墙钟 ms|tokens/s|GPU P50 ms|GPU P95 ms|墙钟 CV %|峰值 MiB|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, s in summary.items():
        lines.append(f"|{label.upper()} {getattr(args, label)}|" +
                     "|".join(f"{v:.3f}" for v in s.values()) + "|")
    lines.extend(["", "各轮吞吐变化 " + "、".join(f"{v:+.2f}%" for v in gains),
                  "", "数值检查 " + (", ".join(checks["failed"]) or "通过"),
                  "", "最大绝对误差 " + "，".join(f"{k} {v:.3g}" for k,v in checks["max_abs_error"].items()),
                  "", "使用固定随机 token，包含前向、反向和参数更新，不含磁盘读取。",
                  "计入主机到显卡的数据传输。" if args.host else "输入已驻留显存。",
                  f"前 {args.check_steps} 步检查梯度及参数更新，所有计时步检查损失。",
                  f"绝对容差 {args.atol:g}，相对容差 {args.rtol:g}。"])
    text = "\n".join(lines)
    (args.out / "report.md").write_text(text+"\n", encoding="utf8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label, default in (("a", "recompute"), ("b", "plain")):
        parser.add_argument("--"+label, choices=["plain", "chunk", "recompute"], default=default)
    parser.add_argument("--optimizer", choices=["adamw", "nanochat"], default="adamw")
    parser.add_argument("--out", type=Path, default=Path("outputs/training_ab"))
    parser.add_argument("--host", action="store_true", help="Include copies from pinned CPU memory")
    for key, default in dict(rounds=3, steps=20, warmup=5, batch=2, seq=512, layers=4,
                             width=256, chunk=256, check_steps=2, profile=0, seed=2026).items():
        parser.add_argument("--"+key.replace("_", "-"), type=int, default=default)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args()
    if int(os.getenv("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available():
        parser.error("Run on a single CUDA GPU without torchrun")
    if min(args.steps, args.rounds, args.warmup, args.batch, args.seq, args.layers,
           args.width, args.chunk, args.check_steps) < 1 or args.width % 64 or args.profile < 0:
        parser.error("Expected positive sizes, width divisible by 64 and profile >= 0")
    if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        parser.error("Invalid tolerances")
    args.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(args.seed)
    data = torch.randint(8192, (max(args.check_steps, args.warmup+args.steps),
                                args.batch, args.seq+1), generator=gen)
    data = data.pin_memory() if args.host else data.cuda()
    checks = check(args, data)
    rows = [trial(args, label, data[:args.warmup+args.steps]) for label in "abba"*args.rounds]
    report(args, rows, checks)
    if args.profile:
        for label in "ab":
            trial(args, label, data, profile=True)
    if checks["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
