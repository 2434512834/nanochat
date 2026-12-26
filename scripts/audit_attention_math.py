"""Offline 4060 Ti probe. Run from the project root with python -m scripts.audit_attention_math."""
import os
os.environ.update(NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1")
import json
import importlib.metadata
import time
from contextlib import nullcontext
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import profile, ProfilerActivity

from nanochat.gpt import GPT, GPTConfig
from nanochat.engine import KVCache, sample_next_token


def model(dtype, kv):
    torch.manual_seed(20261224)
    cfg = GPTConfig(n_layer=2, n_head=4, n_kv_head=kv, n_embd=256, sequence_len=256,
                    vocab_size=1024, embedding_precision="C", compute_dtype=dtype, ffn_activation="swiglu")
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device="cuda")
    m.init_weights()
    # Nonzero output projections exercise attention gradients from the first step.
    for block in m.transformer.h:
        for proj in (block.attn.c_proj, block.mlp.c_proj):
            torch.nn.init.normal_(proj.weight, std=0.015625)
    return m


def summary(u, v):
    diff = (u - v).double()
    return [diff.abs().max().item(), (diff.norm() / v.double().norm().clamp_min(1e-30)).item()]


def vector(params, *, grad=False):
    return torch.cat([(p.grad if grad else p.detach()).flatten().float() for p in params]).cpu()


def gpu_case(requested, forced, packed, fused, record, refs):
    m = model("bfloat16", record["kv_heads"])
    cfg = m.config
    params = [p for p in m.parameters() if p.requires_grad]
    m.configure_attention_backend("cuda", requested, preflight_batch_size=2, report=record)
    m.fused_softcap_ce = m.require_fused_ce = fused
    tokens = torch.randint(cfg.vocab_size, (2, 257), device="cuda")
    x, y = tokens[:, :-1], tokens[:, 1:].contiguous()
    docs = (torch.arange(256, device="cuda") // 64).int().repeat(2, 1)
    y[:, 63::64] = -1
    kw = {"document_ids": docs, "reset_document_positions": True} if packed else {}
    optimizer = torch.optim.SGD(params, lr=0.125, foreach=False)

    def train():
        optimizer.zero_grad(set_to_none=True)
        loss = m(x, targets=y, **kw)
        loss.backward()
        optimizer.step()
        return loss

    backend = sdpa_kernel(getattr(SDPBackend, forced)) if forced else nullcontext()
    with backend:
        with torch.no_grad():
            logits = m(x, **kw).cpu()
        start = vector(params)
        loss = train().item()
        grad = vector(params, grad=True)
        delta = vector(params) - start
        assert torch.isfinite(grad).all() and delta.norm() > 0
        record.update(loss=loss, grad_norm=grad.norm().item(), update_norm=delta.norm().item())
        for _ in range(3):
            train()
        delta4 = vector(params) - start
        outputs = (logits, grad, delta, delta4)
        key = (packed, cfg.n_kv_head)
        if key not in refs:
            assert forced == "MATH"
            refs[key] = outputs
        record["errors"] = [summary(u, v) for u, v in zip(outputs, refs[key], strict=True)]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(10):
                last = train()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        record.update(peak_mib=torch.cuda.max_memory_allocated() / 2**20, seconds=times,
                      tokens_per_s=5120 / sorted(times)[1], last_loss=last.item())
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            train()
            torch.cuda.synchronize()
        events = p.events()
        record["ops"] = sorted(set(ev.name for ev in events if ev.name.startswith("aten::_scaled_dot")))
        record["kernels"] = sorted(set(ev.name[:170] for ev in events if
            ev.device_type == torch.autograd.DeviceType.CUDA and any(k in ev.name.lower() for k in
            ("flash", "attn", "attention", "fmha", "softcap", "softmax", "cudnn", "triton_", "mem_eff", "_loss", "_scale_cast"))))
        record["cuda_events"] = sum(ev.device_type == torch.autograd.DeviceType.CUDA for ev in events)
    if not packed:
        m.eval()
        with torch.inference_mode():
            data = tokens[:, :37]
            full = m(data)
            cache = KVCache(2, cfg.n_kv_head, 64, 64, 2, "cuda", m.cos.dtype, kv_layers=m.kv_cache_layers())
            chunks = torch.cat([m(part, kv_cache=cache) for part in data.split([13, 5, 18, 1], 1)], 1)
            record.update(kv=summary(chunks, full), kv_pos=cache.get_pos(), kv_shape=list(cache.k_cache.shape),
                          greedy_equal=(full.argmax(-1) == chunks.argmax(-1)).float().mean().item())
            rng = torch.Generator(device="cuda").manual_seed(88)
            before = rng.get_state()
            a = sample_next_token(full[:, -1], rng, temperature=0.7, top_k=32)
            rng.set_state(before)
            b = sample_next_token(full[:, -1], rng, temperature=0.7, top_k=32)
            record["rng_replay"] = torch.equal(a, b)


def optional_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                          flash_attn=optional_version("flash_attn"),
                          triton=optional_version("triton"))), flush=True)
    refs = {}
    failed = False
    for packed, kv in [(False, 2), (True, 2), (False, 4)]:
        modes = [("sdpa", "MATH", False), ("sdpa", None, False), ("fa2", None, False)]
        if not packed:
            modes += [("sdpa", kind, False) for kind in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION")]
            modes += [(v, None, False) for v in ("fa2-torch", "fa3", "auto")]
        modes += [("sdpa", None, True)]
        if kv == 4:
            modes = [("sdpa", f, False) for f in ("MATH", "EFFICIENT_ATTENTION")]
        for name, forced, fused in modes:
            result = dict(kv_heads=kv, requested=name, forced=forced, packed=packed, fused=fused)
            try:
                gpu_case(name, forced, packed, fused, result, refs)
                if not result["cuda_events"]:
                    raise RuntimeError("No CUDA kernel trace was captured")
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {str(exc)[:340]}"
                # Optional kernels may be unavailable. Record all cases, then exit nonzero on an unexpected error.
                unavailable = forced == "EFFICIENT_ATTENTION" and kv == 2 and "No available kernel" in str(exc)
                failed |= not unavailable
            print(json.dumps(result, ensure_ascii=False), flush=True)
            torch.cuda.empty_cache()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
