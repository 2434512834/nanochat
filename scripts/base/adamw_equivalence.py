"""Offline four-way audit of language-model loss, QKV layout, and AdamW updates."""

import argparse
import math
import os
import platform
import statistics
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

import torch

from nanochat.common import COMPUTE_DTYPE
from nanochat.fingerprints import canonical_json_sha256
from nanochat.model import gpt_components
from nanochat.model.flash_attention import attention_backend
from nanochat.model.gpt_optimizer import build_adamw_optimizer
from scripts.base import rtx3090_benchmark as benchmark
from scripts.base.base_optimization_ab import _tensor_map_sha256
from tasks.eval_artifacts import atomic_write_json, file_sha256, validate_output_target

VARIANTS = {
    "baseline": ("full", False),
    "chunked": ("chunked", False),
    "qkv": ("full", True),
    "combined": ("chunked", True),
}
ORACLE_STEPS = {1, 2, 5, 10, 20}
TRAJECTORY_STEPS = {1, 10, 20, 100, 500}
TOLERANCES = {
    torch.float32: (2e-7, 2e-5),
    torch.float16: (3e-6, 0.008),
    torch.bfloat16: (1e-5, 0.02),
}
EPS_BUCKETS = ("<0.1", "[0.1,1)", "[1,10)", "[10,100)", ">=100")


def adamw_reference_step(
    weight, gradient, first_moment, second_moment, step, *,
    lr, betas, eps, weight_decay, maximize=False, max_second_moment=None,
):
    """One FP64 AdamW transition before rounding back to the parameter dtype."""
    beta1, beta2 = betas
    gradient = gradient.double()
    if maximize:
        gradient = -gradient
    first = beta1 * first_moment + (1.0 - beta1) * gradient
    second = beta2 * second_moment + (1.0 - beta2) * gradient.square()
    maximum = None if max_second_moment is None else torch.maximum(max_second_moment, second)
    variance = second if maximum is None else maximum
    denominator = (variance / (1.0 - beta2**step)).sqrt() + eps
    updated = weight.double() * (1.0 - lr * weight_decay)
    updated = updated - (lr / (1.0 - beta1**step)) * (first / denominator)
    return updated, first, second, maximum


def canonical_qkv_tensors(model, tensors):
    """Compare fused Q/K/V slices with their separate parameters or optimizer moments."""
    result = {}
    for name, tensor in tensors.items():
        value = tensor.detach().cpu().clone()
        if name.endswith(".c_qkv.weight"):
            config = model.config
            kv_rows = config.n_kv_head * (config.n_embd // config.n_head)
            parts = value.split((config.n_embd, kv_rows, kv_rows))
            for projection, part in zip(("c_q", "c_k", "c_v"), parts, strict=True):
                result[name.replace("c_qkv", projection)] = part
        else:
            result[name] = value
    return result


class AdamWReference:
    """Replay the observed gradients and compare weights, moments, and step counters."""

    def __init__(self, optimizer):
        self.history = {}
        self.groups = {id(parameter): group for group in optimizer.param_groups for parameter in group["params"]}

    def check(self, model, optimizer, previous, step):
        measure = step in ORACLE_STEPS
        expected_delta, observed_delta = {}, {}
        expected_state, observed_state = {}, {}
        for name, parameter in model.named_parameters():
            group = self.groups[id(parameter)]
            old_weight = previous[name]
            if name not in self.history:
                zeros = torch.zeros_like(old_weight, dtype=torch.float64)
                self.history[name] = zeros, zeros, zeros if group["amsgrad"] else None
            first, second, maximum = self.history[name]
            expected, first, second, maximum = adamw_reference_step(
                old_weight, parameter.grad.detach().cpu(), first, second, step,
                lr=group["lr"], betas=group["betas"], eps=group["eps"],
                weight_decay=group["weight_decay"], maximize=group["maximize"],
                max_second_moment=maximum,
            )
            self.history[name] = first, second, maximum
            if measure:
                actual_state = optimizer.state[parameter]
                if int(actual_state["step"].item()) != step:
                    raise RuntimeError(f"AdamW {name} state did not advance to step {step}")
                expected_delta[name] = expected.to(old_weight.dtype) - old_weight
                observed_delta[name] = parameter.detach().cpu() - old_weight
                moments = {"exp_avg": first, "exp_avg_sq": second}
                if maximum is not None:
                    moments["max_exp_avg_sq"] = maximum
                for field, moment in moments.items():
                    value = actual_state[field].detach().cpu()
                    key = f"{name}:{field}"
                    expected_state[key] = moment.to(value.dtype)
                    observed_state[key] = value
        if not measure:
            return None
        return {
            "update": benchmark.comparison(expected_delta, observed_delta, *TOLERANCES[torch.float32]),
            "optimizer_state": benchmark.comparison(expected_state, observed_state, atol=2e-9, rtol=2e-5),
            "step_counters_match": True,
        }


def metric_pair(expected, actual):
    delta = (actual.double() - expected.double()).abs()
    # A symmetric denominator gives zero for two exact zeros and meaningful
    # relative distances when the reference is close to zero.
    scale = torch.maximum(expected.abs(), actual.abs()).double()
    relative = torch.where(scale > 0, delta / scale, 0.0)
    norm = float(torch.linalg.vector_norm(delta))
    index = int(delta.reshape(-1).argmax())
    coordinates = [int(value) for value in torch.unravel_index(torch.tensor(index), delta.shape)]
    return {
        "max_abs": float(delta.reshape(-1)[index]),
        "max_relative": float(relative.max()),
        "l2": norm,
        "rms": norm / math.sqrt(delta.numel()),
        "flat_index": index,
        "coordinates": coordinates,
        "reference": float(expected.reshape(-1)[index]),
        "candidate": float(actual.reshape(-1)[index]),
    }


def sensitivity(reference, actual, eps):
    per_parameter = {}
    buckets = {
        band: {"count": 0, "sign_flips": 0, "gradient_max_abs": 0.0,
               "update_max_abs": 0.0, "update_sum_squares": 0.0}
        for band in EPS_BUCKETS
    }
    boundaries = torch.tensor([0.1, 1, 10, 100], dtype=torch.float64)
    for name, gradient in reference["gradient"].items():
        other = actual["gradient"][name]
        reference_update = reference["delta"][name]
        actual_update = actual["delta"][name]
        grad_error = metric_pair(gradient, other)
        update_error = metric_pair(reference_update, actual_update)
        index = update_error["flat_index"]
        sizes = gradient.abs().double() / eps
        flips = ((gradient < 0) & (other > 0)) | ((gradient > 0) & (other < 0))
        per_parameter[name] = {
            "shape": list(gradient.shape), "gradient": grad_error, "update": update_error,
            "sign_flips": int(flips.sum()), "reference_abs_gradient_below_eps": int((sizes < 1).sum()),
            "candidate_abs_gradient_below_eps": int((other.abs() < eps).sum()),
            "gradient_at_largest_update_difference": [
                float(gradient.reshape(-1)[index]), float(other.reshape(-1)[index]),
            ],
        }
        groups = torch.bucketize(sizes, boundaries, right=True)
        gradient_difference = (other.double() - gradient.double()).abs()
        update_difference = (actual_update.double() - reference_update.double()).abs()
        for number, band in enumerate(EPS_BUCKETS):
            mask = groups == number
            count = int(mask.sum())
            if count:
                bucket = buckets[band]
                bucket["count"] += count
                bucket["sign_flips"] += int(flips[mask].sum())
                bucket["gradient_max_abs"] = max(bucket["gradient_max_abs"], float(gradient_difference[mask].max()))
                difference = update_difference[mask]
                bucket["update_max_abs"] = max(bucket["update_max_abs"], float(difference.max()))
                bucket["update_sum_squares"] += float(difference.square().sum())
    for bucket in buckets.values():
        squares = bucket.pop("update_sum_squares")
        bucket["update_rms"] = math.sqrt(squares / bucket["count"]) if bucket["count"] else 0.0
    return {"per_parameter": per_parameter, "buckets_by_reference_abs_gradient_over_eps": buckets}


def freeze_updates(root, args, device, split, steps):
    with closing(benchmark.loader(root, args, device, split)) as data:
        # The packer can reuse its output buffers, so take ownership before
        # requesting the next microbatch.
        return tuple(
            tuple((x.clone(), y.clone(), None) for x, y, _ in (next(data) for _ in range(args.accumulation)))
            for _ in range(steps)
        )


def update_fingerprint(update):
    return canonical_json_sha256([
        _tensor_map_sha256({"x": inputs, "y": targets}) for inputs, targets, _ in update
    ])


def snapshot(model, optimizer, previous):
    params = dict(model.named_parameters())
    weights = {name: p.detach().cpu() for name, p in params.items()}
    return {
        "weight": canonical_qkv_tensors(model, weights),
        "gradient": canonical_qkv_tensors(model, {name: p.grad for name, p in params.items()}),
        "delta": canonical_qkv_tensors(model, {name: weight - previous[name] for name, weight in weights.items()}),
        "exp_avg": canonical_qkv_tensors(model, {
            name: optimizer.state[p]["exp_avg"] for name, p in params.items()
        }),
        "exp_avg_sq": canonical_qkv_tensors(model, {
            name: optimizer.state[p]["exp_avg_sq"] for name, p in params.items()
        }),
        "step_counters": sorted({int(optimizer.state[p]["step"].item()) for p in params.values()}),
    }


def map_l2(tensors):
    return math.sqrt(sum(float(tensor.cpu().double().square().sum()) for tensor in tensors.values()))


def cross_update(reference, actual, atol, rtol):
    differences = {
        key: benchmark.comparison(reference[key], actual[key], atol, rtol)
        for key in ("gradient", "delta", "exp_avg", "exp_avg_sq")
    }
    drift = {name: actual["weight"][name] - value for name, value in reference["weight"].items()}
    differences["relative_weight_drift_l2"] = map_l2(drift) / map_l2(reference["weight"])
    differences["update_rms_error"] = (
        math.sqrt(sum(float((actual["delta"][name] - value).double().square().sum())
                      for name, value in reference["delta"].items())
                  / sum(value.numel() for value in reference["delta"].values()))
    )
    differences["step_counters_match"] = actual["step_counters"] == reference["step_counters"]
    return differences


@torch.no_grad()
def forward_stages(model, inputs):
    values = {}
    rotary_calls = 0
    apply_rotary_emb = gpt_components.apply_rotary_emb

    def record_rotary(tensor, cos, sin):
        nonlocal rotary_calls
        output = apply_rotary_emb(tensor, cos, sin)
        layer, query_or_key = divmod(rotary_calls, 2)
        values[f"block.{layer}.rope.{('q', 'k')[query_or_key]}"] = output.cpu().clone()
        rotary_calls += 1
        return output

    with ExitStack() as hooks:
        def capture(name, module, *, before=False):
            def save(_module, inputs, output=None):
                value = inputs[0] if before else output
                values[name] = value.detach().cpu().clone()

            handle = (module.register_forward_pre_hook(save) if before
                      else module.register_forward_hook(save))
            hooks.callback(handle.remove)

        for index, block in enumerate(model.transformer.h):
            prefix = f"block.{index}"
            attention = block.attn
            if attention.qkv_fusion:
                capture(f"{prefix}.qkv", attention.c_qkv)
            else:
                for part in ("q", "k", "v"):
                    capture(f"{prefix}.projection.{part}", getattr(attention, f"c_{part}"))
            if attention.q_norm is not None:
                capture(f"{prefix}.q_norm", attention.q_norm)
                capture(f"{prefix}.k_norm", attention.k_norm)
            capture(f"{prefix}.attention_output", attention.c_proj, before=True)
            capture(f"{prefix}.output_projection", attention.c_proj)
            capture(f"{prefix}.output", block)
        capture("final_norm", model.final_norm)
        capture("lm_head", model.lm_head)
        with patch.object(gpt_components, "apply_rotary_emb", record_rotary):
            model(inputs)
    for index, block in enumerate(model.transformer.h):
        if block.attn.qkv_fusion:
            prefix = f"block.{index}"
            attn = block.attn
            combined = values.pop(f"{prefix}.qkv")
            for part, value in zip(
                ("q", "k", "v"), combined.split((attn.q_dim, attn.kv_dim, attn.kv_dim), dim=-1),
                strict=True,
            ):
                values[f"{prefix}.projection.{part}"] = value
    return values


@torch.no_grad()
def token_losses(model, update, loss_impl, chunk_size):
    return torch.cat([
        model(inputs, targets, loss_reduction="none", loss_impl=loss_impl, loss_chunk_size=chunk_size)
        .flatten().cpu()
        for inputs, targets, _ in update
    ])


def new_experiment(args, device, dtype, *, fused_projection):
    model, _, _ = benchmark.make_model(args, "J" if fused_projection else "A", device, dtype)
    optimizer = build_adamw_optimizer(model, lr=3e-4, fused="on" if args.fused_adamw else "off")
    if optimizer.state:
        raise RuntimeError("numerical audit requires a fresh AdamW optimizer")
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    return model, optimizer, scaler


def run_experiment(args, device, dtype, updates, validation, *, loss_impl, fused_projection, reference=None):
    model, optimizer, scaler = new_experiment(args, device, dtype, fused_projection=fused_projection)
    initial_sha256 = _tensor_map_sha256(canonical_qkv_tensors(model, dict(model.named_parameters())))
    initial_forward = forward_stages(model, updates[0][0][0])
    initial_token_loss = token_losses(model, updates[0], loss_impl, args.loss_chunk_size)
    (group,) = optimizer.param_groups
    config = {key: value for key, value in group.items() if key != "params"}
    if reference is not None:
        if initial_sha256 != reference["initial_sha256"] or config != reference["optimizer_options"]:
            raise RuntimeError("the variant and reference must use the same canonical weights and AdamW options")

    atol, rtol = TOLERANCES[dtype]
    oracle = AdamWReference(optimizer)
    checks, records, saved = {}, [], {}
    report = {
        "model_config": model.config.__dict__,
        "initial_sha256": initial_sha256,
        "first_update_sha256": update_fingerprint(updates[0]),
        "optimizer_options": config,
        "optimizer_config_sha256": canonical_json_sha256(config),
        "optimizer_reference": {},
        "trajectory_checkpoints": checks,
        "updates": records,
    }
    if reference is not None:
        base_forward = reference["forward"]
        measured_forward = {name: metric_pair(value, initial_forward[name]) for name, value in base_forward.items()}
        report["forward"] = {
            "within_tolerance": all(torch.allclose(initial_forward[key], value, atol=atol, rtol=rtol)
                                    for key, value in base_forward.items()),
            "first_different_stage": next(
                (key for key, value in measured_forward.items() if value["max_abs"]), None,
            ),
            "stages": measured_forward,
        }
        report["first_token_loss"] = metric_pair(reference["token_loss"], initial_token_loss)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step, update in enumerate(updates, 1):
        previous = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
        metrics = benchmark.train_step(
            model, model, optimizer, scaler, iter(update), args, {"loss_impl": loss_impl}, device,
        )
        parameters = dict(model.named_parameters())
        metrics.update(
            step=step, lr=optimizer.param_groups[0]["lr"],
            gradient_norm=map_l2({k: p.grad.detach() for k, p in parameters.items()}),
            update_norm=map_l2({k: p.detach().cpu() - previous[k] for k, p in parameters.items()}),
        )
        if not all(math.isfinite(metrics[key]) for key in ("loss", "gradient_norm", "update_norm")):
            raise FloatingPointError(f"non-finite numerical audit update at step {step}")
        records.append(metrics)
        if step <= max(ORACLE_STEPS):
            proof = oracle.check(model, optimizer, previous, step)
            if proof is not None:
                report["optimizer_reference"][str(step)] = proof
        if step in TRAJECTORY_STEPS or step == len(updates):
            current = snapshot(model, optimizer, previous)
            if reference is None:
                saved[step] = current
            else:
                expected = reference["snapshots"][step]
                checks[str(step)] = cross_update(expected, current, atol, rtol)
                if step == 1:
                    checks["1"]["loss_passed"] = math.isclose(
                        metrics["loss"], reference["first_loss"], rel_tol=rtol / 10, abs_tol=atol,
                    )
                    report["first_update_sensitivity"] = sensitivity(expected, current, group["eps"])

    samples = records[min(5, len(records) - 1):]
    times = sorted(row["wall_seconds"] for row in samples)
    report["timing"] = {
        "updates": len(samples), "median_step_seconds": statistics.median(times),
        "p95_step_seconds": times[math.ceil(len(times) * 0.95) - 1],
        "min_step_seconds": times[0], "max_step_seconds": times[-1],
        "nominal_tokens_per_second": len(times) * args.batch_size * args.sequence_length * args.accumulation / sum(times),
        "supervised_tokens_per_second": sum(row["valid_tokens"] for row in samples) / sum(times),
        "cuda_memory": benchmark.cuda_memory(device),
    }
    model.eval()
    with torch.no_grad():
        report["held_out_full_loss"] = (
            sum(float(token_losses(model, update, "full", args.loss_chunk_size).sum()) for update in validation)
            / sum(int((y != -1).sum()) for update in validation for _, y, _ in update)
        )
    return report, {
        "snapshots": saved, "initial_sha256": initial_sha256, "optimizer_options": config,
        "forward": initial_forward, "token_loss": initial_token_loss,
        "first_loss": records[0]["loss"],
    }


def chunk_sweep(args, device, dtype, update, reference):
    result = {}
    atol, rtol = TOLERANCES[dtype]
    for size in sorted({1, 2, 8, 16, 32, 64, 256, args.batch_size * args.sequence_length}):
        config = argparse.Namespace(**{**vars(args), "loss_chunk_size": size})
        model, optimizer, scaler = new_experiment(config, device, dtype, fused_projection=False)
        tokens = token_losses(model, update, args.chunked_impl, size)
        previous = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
        metrics = benchmark.train_step(model, model, optimizer, scaler, iter(update), config,
                                       {"loss_impl": args.chunked_impl}, device)
        candidate = snapshot(model, optimizer, previous)
        differences = cross_update(reference["snapshots"][1], candidate, atol, rtol)
        head = metric_pair(reference["snapshots"][1]["gradient"]["lm_head.weight"],
                           candidate["gradient"]["lm_head.weight"])
        result[str(size)] = {
            "token_loss": metric_pair(reference["token_loss"], tokens),
            "loss_absolute_difference": abs(metrics["loss"] - reference["first_loss"]),
            "lm_head_gradient": head,
            "worst_non_head_gradient": {
                "parameter": max(
                    (name for name in candidate["gradient"] if name != "lm_head.weight"),
                    key=lambda name: float((reference["snapshots"][1]["gradient"][name]
                                            - candidate["gradient"][name]).abs().max()),
                ),
            },
            **differences,
        }
    return result


def fixed_point_gradients(args, device, dtype, update, reference_weights):
    """Compare gradients from each path at the very same trained parameters."""
    records = {}
    count = sum(int((y != -1).sum()) for _, y, _ in update)
    nominal = sum(y.numel() for _, y, _ in update)
    for name, (implementation, fused) in VARIANTS.items():
        model, optimizer, scaler = new_experiment(args, device, dtype, fused_projection=fused)
        if implementation == "chunked":
            implementation = args.chunked_impl
        with torch.no_grad():
            for key, parameter in model.named_parameters():
                if key.endswith(".c_qkv.weight"):
                    value = torch.cat([
                        reference_weights[key.replace("c_qkv", projection)]
                        for projection in ("c_q", "c_k", "c_v")
                    ])
                else:
                    value = reference_weights[key]
                parameter.copy_(value)
        accumulated_loss = 0.0
        for inputs, targets, _ in update:
            loss = model(inputs, targets, loss_reduction="sum", loss_impl=implementation,
                         loss_chunk_size=args.loss_chunk_size)
            scaler.scale(loss / nominal).backward()
            accumulated_loss += float(loss.detach())
        scaler.unscale_(optimizer)
        torch._foreach_mul_([parameter.grad for parameter in model.parameters()], nominal / count)
        accumulated_loss /= count
        gradients = canonical_qkv_tensors(model, {key: parameter.grad for key, parameter in model.named_parameters()})
        if name == "baseline":
            base_loss = accumulated_loss
            base_gradients = gradients
        else:
            records[name] = {
                "loss_absolute_difference": abs(accumulated_loss - base_loss),
                "gradient": benchmark.comparison(base_gradients, gradients, *TOLERANCES[dtype]),
            }
    return records


def qkv_backward_probe(args, device, dtype, update):
    """Isolate the projection backward at identical input and output gradients."""
    model, _, scaler = new_experiment(args, device, dtype, fused_projection=False)
    slots = {}
    parts = ("q", "k", "v")

    def retain(key):
        def save(_module, inputs, output):
            output.retain_grad()
            slots[key] = inputs[0].detach(), output

        return save

    inputs, targets, _ = update[0]
    with ExitStack() as hooks:
        for index, block in enumerate(model.transformer.h):
            for part in parts:
                projection = getattr(block.attn, f"c_{part}")
                handle = projection.register_forward_hook(retain((index, part)))
                hooks.callback(handle.remove)
        scaler.scale(model(inputs, targets, loss_reduction="mean")).backward()

    results = {}
    for index, block in enumerate(model.transformer.h):
        activation = slots[index, "q"][0]
        upstream = [slots[index, part][1].grad.detach() for part in parts]
        weights = [getattr(block.attn, f"c_{part}").weight.detach() for part in parts]
        separate_input = activation.clone().requires_grad_()
        separate_weights = [weight.clone().requires_grad_() for weight in weights]
        separate_grads = torch.autograd.grad(
            tuple(torch.nn.functional.linear(separate_input, weight.to(dtype)) for weight in separate_weights),
            (separate_input, *separate_weights), grad_outputs=tuple(upstream),
        )
        fused_input = activation.clone().requires_grad_()
        fused_weight = torch.cat(weights).requires_grad_()
        fused_activation, fused_gradient = torch.autograd.grad(
            torch.nn.functional.linear(fused_input, fused_weight.to(dtype)),
            (fused_input, fused_weight), grad_outputs=torch.cat(upstream, dim=-1),
        )
        grad_pieces = fused_gradient.split((block.attn.q_dim, block.attn.kv_dim, block.attn.kv_dim))
        results[str(index)] = {
            "input_gradient": metric_pair(separate_grads[0].cpu(), fused_activation.cpu()),
            "weight_gradients": {
                part: metric_pair(separate.cpu(), fused.cpu())
                for part, separate, fused in zip(parts, separate_grads[1:], grad_pieces, strict=True)
            },
        }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500, choices=(1, 10, 20, 100, 500))
    parser.add_argument("--loss-chunk-size", type=int, default=8)
    parser.add_argument("--chunked-impl", choices=("chunked", "chunked_global"), default="chunked")
    parser.add_argument("--gqa-group-size", type=int, default=1, choices=(1, 2, 4, 8, 16))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "production"), default="fp32")
    parser.add_argument("--fused-adamw", action="store_true")
    args = parser.parse_args(argv)
    if args.loss_chunk_size < 1:
        parser.error("--loss-chunk-size must be positive")
    if args.device == "cpu" and (args.fused_adamw or args.precision != "fp32"):
        parser.error("the CPU audit uses FP32 and standard AdamW")
    destination = validate_output_target(args.output)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    dtype = COMPUTE_DTYPE if args.precision == "production" else torch.float32
    if dtype == torch.float32:
        torch.set_float32_matmul_precision("highest")
    hardware = benchmark.hardware("3090")
    config = vars(args).copy()
    config.pop("output")
    config.update(
        width=128, layers=6, head_dim=8, vocab_size=288, batch_size=1, sequence_length=32,
        accumulation=2, seed=3090, grad_clip_norm=0.0, local_window=8,
    )
    args = argparse.Namespace(**config)
    cpu_info = Path("/proc/cpuinfo")
    source_root = Path(__file__).resolve().parents[2]
    report = {
        "protocol": config,
        "environment": {
            "python": platform.python_version(), "kernel": platform.release(),
            "cpu": next((line.partition(":")[2].strip() for line in cpu_info.read_text().splitlines()
                         if line.startswith("model name")), None) if cpu_info.is_file() else platform.processor(),
            "hardware": hardware, "dtype": str(dtype), "blas": torch.__config__.parallel_info(),
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "NANOCHAT_DTYPE": os.environ.get("NANOCHAT_DTYPE"),
        },
        "source_files_sha256": {path: file_sha256(source_root / path)
                                for path in (*benchmark.SOURCE_FILES, "scripts/base/adamw_equivalence.py")},
        "target_gpu": {"status": "BLOCKED", "reason": hardware.get("blocker", "target not measured by this run")},
        "results": {},
    }
    precision_name = {torch.float16: "fp16", torch.bfloat16: "bf16"}.get(dtype)
    unsupported = precision_name is not None and not hardware.get("supported_precisions", {}).get(
        precision_name, {},
    ).get("supported")
    if args.device == "cuda" and (hardware.get("blocker") or unsupported):
        if not hardware.get("blocker"):
            report["target_gpu"]["reason"] = f"requested CUDA compute dtype {dtype} is unavailable"
        atomic_write_json(destination, report, pretty=True)
        return 2

    with tempfile.TemporaryDirectory(prefix="nanochat-adamw-audit-") as directory, attention_backend("sdpa"):
        root = Path(directory)
        report["fixture"] = benchmark.fixture(root, args)
        updates = freeze_updates(root, args, device, "train", args.steps)
        validation = freeze_updates(root, args, device, "val", 8)
        report["data"] = {
            "first_update_sha256": update_fingerprint(updates[0]),
            "ordered_updates_sha256": canonical_json_sha256([update_fingerprint(row) for row in updates]),
            "validation_sha256": canonical_json_sha256([update_fingerprint(row) for row in validation]),
            "loss_mask": "target != -1", "token_weights": "implicit unit weights",
        }
        reference = None
        for name, (implementation, fused) in VARIANTS.items():
            print(f"{name} ({args.steps} synthetic optimizer updates)", flush=True)
            if implementation == "chunked":
                implementation = args.chunked_impl
            case, state = run_experiment(
                args, device, dtype, updates, validation, loss_impl=implementation,
                fused_projection=fused, reference=reference,
            )
            if reference is None:
                reference = state
            report["results"][name] = case
        report["chunk_sweep"] = chunk_sweep(args, device, dtype, updates[0], reference)
        anchor = 100 if 100 in reference["snapshots"] else max(reference["snapshots"])
        report["fixed_parameter_comparison"] = {
            "baseline_step": anchor,
            "first_update": fixed_point_gradients(
                args, device, dtype, updates[0], reference["snapshots"][anchor]["weight"],
            ),
        }
        report["qkv_projection_backward"] = qkv_backward_probe(args, device, dtype, updates[0])
    failed = False
    for name, result in report["results"].items():
        own_update_passed = all(item["update"]["passed"] and item["optimizer_state"]["passed"]
                                for item in result["optimizer_reference"].values())
        first = result["trajectory_checkpoints"].get("1")
        passed = own_update_passed and (
            first is None or (first["loss_passed"] and first["gradient"]["passed"]
                              and first["delta"]["passed"] and first["step_counters_match"])
        )
        result["own_adamw_reference_passed"] = own_update_passed
        result["first_update_gate"] = "PASS" if passed else "FAIL"
        print(f"{name}: first update {result['first_update_gate']}, AdamW reference {own_update_passed}", flush=True)
        failed |= not passed
    if device.type == "cuda":
        report["target_gpu"] = {
            "status": "FAIL" if failed else "PASS", "precision": str(dtype),
            "scope": "synthetic numerical run",
        }
    atomic_write_json(destination, report, pretty=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
