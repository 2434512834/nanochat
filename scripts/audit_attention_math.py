"""Offline 4060 Ti probe. Run from the project root with python -m scripts.audit_attention_math."""
import os
import json
import importlib.metadata
import math
import time
from contextlib import nullcontext
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import profile, ProfilerActivity

from nanochat.gpt import GPT, GPTConfig
from nanochat.engine import KVCache, sample_next_token


SDPA_OPERATORS = {
    "MATH": "aten::_scaled_dot_product_attention_math",
    "FLASH_ATTENTION": "aten::_scaled_dot_product_flash_attention",
    "EFFICIENT_ATTENTION": "aten::_scaled_dot_product_efficient_attention",
    "CUDNN_ATTENTION": "aten::_scaled_dot_product_cudnn_attention",
}
TOLERANCES = {
    "logits": (0.03, 0.02), "loss": (0.01, 0), "gradients": (0.001, 0.05),
    "update_1": (6e-4, 1e-5), "update_4": (6e-4, 1e-5), "cached_logits": (0.03, 0.02),
    "document_isolation": (0, 0),
}


def audit_route(requested, forced):
    if forced and forced != "MATH":
        # The legacy SDPA route intentionally pins Math for CUDA BF16 gradients.
        return "sdpa-auto"
    return requested


def verify_trace(record):
    """Validate the actual training dispatch, rather than the requested label."""
    if not record["cuda_events"]:
        raise ValueError("No CUDA events in the training trace")
    operators = set(record["ops"])
    observed = {name for name, op in SDPA_OPERATORS.items() if op in operators}
    prefix = "_flash_attn_varlen" if record["packed"] else "_flash_attn"
    extension = {
        "fa2": {(f"flash_attn::{prefix}_forward", f"flash_attn::{prefix}_backward")},
        "fa3": {("flash_attn_3::fwd", "flash_attn_3::bwd"), ("flash_attn3::fwd", "flash_attn3::bwd")},
    }
    observed.update(name for name, pairs in extension.items() if any(set(pair) <= operators for pair in pairs))
    record["observed_training_backends"] = sorted(observed)
    requested = record["requested"]
    expected = record["forced"] or {
        "sdpa": "MATH", "fa2-torch": "FLASH_ATTENTION", "fa2": "fa2", "fa3": "fa3",
    }.get(requested)
    record["expected_training_backend"] = expected
    if not observed or (expected is not None and observed != {expected}):
        raise ValueError(f"Training trace expected {expected or 'native SDPA'}, observed {sorted(observed)}")
    if requested == "auto" and not observed <= SDPA_OPERATORS.keys():
        raise ValueError("Auto training must use native SDPA on this path")
    for name in (observed & SDPA_OPERATORS.keys()) - {"MATH"}:
        if SDPA_OPERATORS[name] + "_backward" not in operators:
            raise ValueError(f"Training trace lacks the {name} backward operator")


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


def numeric_check(name, actual, expected):
    atol, rtol = TOLERANCES[name]
    actual, expected = actual.double(), expected.double()
    if actual.shape != expected.shape or not expected.numel():
        raise ValueError(f"{name} requires nonempty tensors with equal shapes")
    finite = actual.isfinite() & expected.isfinite()
    diff = (actual - expected).abs()
    outside = (~finite | (diff > atol + rtol * expected.abs())).sum().item()
    all_finite = bool(finite.all())
    return dict(atol=atol, rtol=rtol, elements=expected.numel(), outside=outside,
                nonfinite=(~finite).sum().item(), max_abs=diff.max().item() if all_finite else None,
                relative_l2=(diff.norm() / expected.norm().clamp_min(1e-30)).item() if all_finite else None)


def verify_numerics(checks):
    failed = [name for name, result in checks.items() if result["outside"]]
    if not checks or failed:
        raise ValueError(f"Numerical gate failed: {', '.join(failed) or 'missing checks'}")


def vector(params, *, grad=False):
    return torch.cat([(p.grad if grad else p.detach()).flatten().float() for p in params]).cpu()


def gpu_case(requested, forced, packed, fused, record, refs):
    m = model("bfloat16", record["kv_heads"])
    cfg = m.config
    params = [p for p in m.parameters() if p.requires_grad]
    route = audit_route(requested, forced)
    record["model_backend_request"] = route
    m.configure_attention_backend("cuda", route, preflight_batch_size=2, report=record, packed=packed)
    m.fused_softcap_ce = m.require_fused_ce = fused
    tokens = torch.randint(cfg.vocab_size, (2, 257), device="cuda")
    x, y = tokens[:, :-1], tokens[:, 1:].contiguous()
    docs = (torch.arange(256, device="cuda") // 64).int().repeat(2, 1)
    y[:, 63::64] = -1
    kw = {"document_ids": docs} if packed else {}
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
        loss = train().detach().float().cpu()
        grad = vector(params, grad=True)
        delta = vector(params) - start
        if not torch.isfinite(grad).all() or not torch.isfinite(delta).all() or delta.norm() <= 0:
            raise ValueError("Nonfinite gradients or missing parameter update")
        record.update(grad_norm=grad.double().norm().item(), update_norm=delta.double().norm().item())
        for _ in range(3):
            train()
        delta4 = vector(params) - start
        outputs = dict(logits=logits, loss=loss, gradients=grad, update_1=delta, update_4=delta4)
        key = (packed, cfg.n_kv_head)
        reference = refs.get(key)
        if reference is None and forced != "MATH":
            raise ValueError("A verified Math reference is missing for this shape")
        comparisons = reference if reference is not None else outputs
        checks = {name: numeric_check(name, value, comparisons[name]) for name, value in outputs.items()}
        record["numerical_checks"] = checks
        record["errors"] = [[checks[name]["max_abs"], checks[name]["relative_l2"]]
                            for name in ("logits", "gradients", "update_1", "update_4")]
        if packed:
            with torch.no_grad():
                modified = x.clone()
                modified[:, :64] = (modified[:, :64] + 1) % cfg.vocab_size
                original = m(x, **kw)[:, 64:].cpu()
                other = m(modified, **kw)[:, 64:].cpu()
                checks["document_isolation"] = numeric_check("document_isolation", other, original)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            train()
            torch.cuda.synchronize()
        events = p.events()
        record["ops"] = sorted({ev.name for ev in events if ev.name.startswith(
            ("aten::_scaled_dot", "flash_attn::", "flash_attn_3::", "flash_attn3::"))})
        record["kernels"] = sorted({ev.name[:170] for ev in events if
            ev.device_type == torch.autograd.DeviceType.CUDA and any(k in ev.name.lower() for k in
            ("flash", "attn", "attention", "fmha", "softcap", "softmax", "cudnn", "triton_", "mem_eff", "_loss", "_scale_cast"))})
        record["cuda_events"] = sum(ev.device_type == torch.autograd.DeviceType.CUDA for ev in events)
        verify_trace(record)
        verify_numerics(checks)
        record["loss"] = loss.item()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(10):
                last = train()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        last_loss = last.item()
        if not math.isfinite(last_loss):
            raise ValueError("Nonfinite loss during the timed updates")
        record.update(peak_mib=torch.cuda.max_memory_allocated() / 2**20, seconds=times,
                      tokens_per_s=5120 / sorted(times)[1], last_loss=last_loss)
    if not packed:
        m.eval()
        with torch.inference_mode():
            data = tokens[:, :37]
            full = m(data)
            cache = KVCache(2, cfg.n_kv_head, 64, 64, 2, "cuda", m.cos.dtype, kv_layers=m.kv_cache_layers())
            chunks = torch.cat([m(part, kv_cache=cache) for part in data.split([13, 5, 18, 1], 1)], 1)
            checks["cached_logits"] = numeric_check("cached_logits", chunks, full)
            record.update(kv_pos=cache.get_pos(), kv_shape=list(cache.k_cache.shape),
                          kv=[checks["cached_logits"]["max_abs"], checks["cached_logits"]["relative_l2"]],
                          kv_backend_scope="configured inference route, separate from training trace",
                          greedy_equal=(full.argmax(-1) == chunks.argmax(-1)).float().mean().item())
            rng = torch.Generator(device="cuda").manual_seed(88)
            before = rng.get_state()
            a = sample_next_token(full[:, -1], rng, temperature=0.7, top_k=32)
            rng.set_state(before)
            b = sample_next_token(full[:, -1], rng, temperature=0.7, top_k=32)
            record["rng_replay"] = torch.equal(a, b)
            if record["kv_pos"] != data.size(1) or not record["rng_replay"]:
                raise ValueError("KV-cache offset or RNG replay failed")
        verify_numerics(checks)
    if reference is None:
        refs[key] = outputs


def optional_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    os.environ.update(NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        print(json.dumps(dict(status="NOT_RUN", reason="requires native CUDA BF16", exit_code=2)))
        return 2
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                          flash_attn=optional_version("flash_attn"),
                          triton=optional_version("triton"))), flush=True)
    refs = {}
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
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
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {str(exc)[:340]}"
                unavailable = forced not in (None, "MATH") and "No available kernel" in str(exc)
                result["status"] = "SKIP" if unavailable else "FAIL"
            else:
                result["status"] = "PASS"
            counts[result["status"]] += 1
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
            torch.cuda.empty_cache()
    exit_code = 1 if counts["FAIL"] else 2 if counts["SKIP"] else 0
    print(json.dumps(dict(status="FAIL" if exit_code == 1 else "INCOMPLETE" if exit_code else "PASS",
                          cases=counts, exit_code=exit_code)))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
