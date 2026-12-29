"""Run a real update on a single, unpadded, fully causal synthetic sequence.

The tiny model tests kernel and optimizer feasibility only. It cannot establish
retrieval quality, throughput, or the memory needs of a production model.
"""
import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import RoPEConfig, bind_model_config


class NativeCheckError(RuntimeError):
    """A completed update whose requested postconditions failed."""

    def __init__(self, result, error):
        result.update(status="FAIL", error=str(error))
        self.result = result
        super().__init__(str(error))


@torch.no_grad()
def _last_attention(q, k, v):
    """FP64 reference for the last query only, with bounded casts even at 1M."""
    if q.size(-2) != 1:
        raise ValueError("Expected one query")
    query = q.double() / math.sqrt(q.size(-1))
    scores = torch.cat([query @ chunk.double().transpose(-1, -2) for chunk in k.split(16384, dim=-2)], dim=-1)
    weights = scores.softmax(-1)
    result = torch.zeros_like(query)
    for part, values in zip(weights.split(16384, dim=-1), v.split(16384, dim=-2)):
        result.add_(part @ values.double())
    return result


class _AttentionTrace(TorchDispatchMode):
    """Observe the real full/prefill/decode ATen operators without substituting a backend."""

    def __init__(self, length):
        super().__init__()
        self.length = length
        self.calls = []
        self.samples = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        if func == torch.ops.aten.scaled_dot_product_attention.default:
            q, k, v = args[:3]
            self.calls.append({
                "op": str(func), "q": list(q.shape), "k": list(k.shape), "dtype": str(q.dtype),
                "causal": args[5] if len(args) > 5 else kwargs.get("is_causal", False),
                "explicit_mask": (args[3] if len(args) > 3 else kwargs.get("attn_mask")) is not None,
            })
            if k.size(-2) == self.length:
                self.samples.append((q[..., -1:, :].clone(), k, v, output[..., -1:, :].clone()))
        return output

    @torch.inference_mode()
    def report(self):
        evidence = {"calls": self.calls}
        if len(self.samples) == 2:
            (q, k, v, full), (last, keys, values, cached) = self.samples
            reference = _last_attention(q, k, v)
            evidence.update(
                same_last_query=torch.equal(q, last), same_keys=torch.equal(k, keys),
                same_values=torch.equal(v, values), output_max_abs=(full.float() - cached.float()).abs().max().item(),
                full_fp64_max_abs=(full - reference).abs().max().item(),
                cached_fp64_max_abs=(cached - reference).abs().max().item(),
            )
        return evidence


def _verify_context(model, length, device, evidence):
    from scripts.validation.context import physical

    trace = _AttentionTrace(length)
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) if device.type == "cuda" else nullcontext()
    profile = None
    try:
        with profiler as profile, trace:
            physical(SimpleNamespace(device=device), model, length, evidence)
    finally:
        evidence["attention"] = trace.report()
        if profile is not None:
            evidence["attention"]["flash_events"] = [
                event.name.split("<", 1)[0] for event in profile.events() if "flash" in event.name
            ]


@torch.no_grad()
def _verify_adamw_step(optimizer, initial):
    """Check AdamW's part of the first update against the bias-corrected formula."""
    groups = optimizer.param_groups
    adamw = [group for group in groups if group["kind"] == "adamw"]
    parameters = {param for group in groups for param in group["params"]}
    owners = {param for group in adamw for param in group["params"]}
    owners.update(group["params"][0] for group in groups if group["kind"] == "muon")
    if not adamw or set(initial) != parameters or set(optimizer.state) != owners:
        raise ValueError("Optimizer state does not cover all trainable parameters")
    differences = []
    for group in adamw:
        beta1, beta2, lr, decay, eps = torch.tensor(
            [*group["betas"], group["lr"], group["weight_decay"], group["eps"]],
            dtype=torch.float32, device="cpu",
        )
        for param in group["params"]:
            state = optimizer.state[param]
            if type(state.get("step")) is not int or state["step"] != 1 or param.grad is None:
                raise ValueError("Expected exactly one AdamW update and a gradient per parameter")
            grad = param.grad.float()
            first, second = grad * (1 - beta1), grad.square() * (1 - beta2)
            for name, expected in (("exp_avg", first), ("exp_avg_sq", second)):
                value = state.get(name)
                if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
                    raise ValueError(f"Missing or nonfinite AdamW {name}")
                torch.testing.assert_close(value, expected, rtol=1e-5, atol=0)
            # Preserve FP32 bias corrections and the final multiply-add. Algebraic
            # cancellation of the moments changes the precision near zero crossings.
            normalized = first / ((second / (1 - beta2)).sqrt() + eps)
            expected = torch.add(initial[param] * (1 - lr * decay), normalized, alpha=-(lr / (1 - beta1)).item())
            torch.testing.assert_close(param, expected, rtol=1e-5, atol=1e-7)
            differences.append((param - expected).abs().amax())
    return {"state_count": len(differences), "step": 1, "max_update_error": torch.stack(differences).amax().item()}


@torch.no_grad()
def _verify_muon_step(optimizer, initial):
    groups = [group for group in optimizer.param_groups if group["kind"] == "muon"]
    parameter_count = updated_count = 0
    for group in groups:
        params = group["params"]
        first = params[0]
        rows, columns = first.shape
        state = optimizer.state[first]
        momentum = state.get("momentum_buffer")
        variance = state.get("second_momentum_buffer")
        variance_shape = (len(params), rows, 1) if rows >= columns else (len(params), 1, columns)
        if (not isinstance(momentum, torch.Tensor) or not isinstance(variance, torch.Tensor)
                or variance.shape != variance_shape or variance.dtype != first.dtype
                or not torch.isfinite(variance).all() or torch.any(variance < 0)):
            raise ValueError("Missing or invalid Muon first-step state")
        if any(param.grad is None or not torch.isfinite(param).all() for param in params):
            raise ValueError("Muon parameters must remain finite and receive gradients")
        contribution = 1 - torch.tensor(group["momentum"], dtype=torch.float32, device="cpu")
        expected = torch.stack([param.grad for param in params]) * contribution.to(first.dtype)
        torch.testing.assert_close(momentum, expected, rtol=1e-5, atol=0)
        parameter_count += len(params)
        updated_count += sum(not torch.equal(param, initial[param]) for param in params)
    if not updated_count:
        raise ValueError("The first step did not update any Muon parameter")
    return {"group_count": len(groups), "parameter_count": parameter_count, "updated_parameters": updated_count}


def probe(length, device, seed=42, *, verify_update=False, fa2_single_split=False):
    device = torch.device(device)
    if type(length) is not int or length < 2 or device.type not in ("cpu", "cuda"):
        raise ValueError("Expected length >= 2 on CPU or CUDA")
    if type(verify_update) is not bool:
        raise ValueError("verify_update must be a boolean")
    cuda = device.type == "cuda"
    if type(fa2_single_split) is not bool or (fa2_single_split and not cuda):
        raise ValueError("Single-split FA2 requires CUDA and a boolean option")
    if not cuda and length > 4096:
        raise ValueError("CPU probe limited to 4096 positions to avoid quadratic attention buffers")
    if cuda:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The CUDA probe requires BF16")
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    cfg = GPTConfig(sequence_len=length, n_layer=1, n_head=1, n_kv_head=1, n_embd=64,
                    vocab_size=128, ffn_hidden_dim=128, window_pattern="L", embedding_precision="C",
                    compute_dtype="bfloat16" if cuda else "float32",
                    position=RoPEConfig(initial_max_position=min(1024, length)))
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=device)
    model.init_weights()
    model.fused_softcap_ce = False
    requested = "fa2" if fa2_single_split else ("fa2-torch" if cuda else "sdpa")
    backend = model.configure_attention_backend(device, requested, fa2_single_split=fa2_single_split)
    optimizer = model.setup_optimizer(matrix_lr=0.001)
    tokens = torch.randint(cfg.vocab_size, (1, length + 1), device=device)
    head = model.lm_head.weight
    initial = {p: p.detach().clone() for p in model.parameters() if p.requires_grad} if verify_update else None
    before = initial[head] if verify_update else head.detach().clone()
    timed = verify_update and cuda
    if timed:
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream(device)
    if cuda:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    if timed:
        begin.record(stream)
    loss = model(tokens[:, :-1], targets=tokens[:, 1:])
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if timed:
        end.record(stream)
    delta = (head.detach() - before).float().norm().item()
    if not (math.isfinite(loss.item()) and math.isfinite(delta) and delta > 0 and grad.item() > 0
            and model.cos.size(1) == length):
        raise RuntimeError("No finite update at the requested native context length")
    result = dict(length=length, supervised_tokens=length, seed=seed, backend=backend,
                device=torch.cuda.get_device_name(device) if cuda else "cpu",
                torch_version=str(torch.__version__), loss=loss.item(), grad_norm=grad.item(),
                lm_head_delta=delta, elapsed_seconds=time.perf_counter() - start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                **bind_model_config(cfg))
    if fa2_single_split:
        result["fa2_single_split"] = True
    if verify_update:
        if timed:
            end.synchronize()
            elapsed_ms = begin.elapsed_time(end)
            if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                raise RuntimeError("Invalid CUDA event interval")
            result.update(cuda_update_ms=elapsed_ms, cuda_tokens_per_second=length * 1000 / elapsed_ms)
        evidence = {"phase": "optimizer"}
        result["post_update"] = evidence
        try:
            result["adamw"] = _verify_adamw_step(optimizer, initial)
            result["muon"] = _verify_muon_step(optimizer, initial)
            optimizer.zero_grad(set_to_none=True)
            model.eval()
            evidence["phase"] = "full"
            _verify_context(model, length, device, evidence)
            evidence.pop("phase")
        except (ValueError, RuntimeError, AssertionError) as exc:
            evidence[evidence["phase"]] = "FAIL"
            raise NativeCheckError(result, exc) from exc
        finally:
            if cuda:
                result["peak_including_checks_bytes"] = torch.cuda.max_memory_allocated(device)
        result["status"] = "PASS"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fa2-single-split", action="store_true",
                        help="Use external FA2 for full and cached attention, with num_splits=1 for KV")
    parser.add_argument("--verify-update", action="store_true",
                        help="Check first-step AdamW and Muon state, full vs cached logits and CUDA event time")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file with one record per update")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as report:
        for length in args.lengths:
            try:
                result = probe(length, args.device, args.seed, verify_update=args.verify_update,
                               fa2_single_split=args.fa2_single_split)
            except NativeCheckError as exc:
                print(json.dumps(exc.result, allow_nan=False), file=report, flush=True)
                raise
            print(json.dumps(result, allow_nan=False), file=report, flush=True)
            print(length, result["loss"], result["lm_head_delta"], flush=True)


if __name__ == "__main__":
    main()
