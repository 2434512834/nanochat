"""Minimal FP8 training for nanochat — tensorwise dynamic scaling only.

Drop-in replacement for torchao's Float8Linear (~2000 lines) with ~150 lines.
We only need the "tensorwise" recipe (one scalar scale per tensor), not the full
generality of torchao (rowwise scaling, FSDP float8 all-gather, DTensor, tensor
subclass dispatch tables, etc.)

How FP8 training works
======================
A standard Linear layer does one matmul in forward and two in backward:
  forward:      output     = input      @ weight.T
  backward:     grad_input = grad_output @ weight
                grad_weight= grad_output.T @ input

FP8 training wraps each of these three matmuls with:
  1. Compute scale = FP8_MAX / max(|tensor|)  for each operand
  2. Quantize: fp8_tensor = clamp(tensor * scale, -FP8_MAX, FP8_MAX).to(fp8)
  3. Matmul via torch._scaled_mm (cuBLAS FP8 kernel, ~2x faster than bf16)
  4. Dequantize: _scaled_mm handles this internally using the inverse scales

The key insight: torch._scaled_mm and the float8 dtypes are PyTorch built-ins.
torchao is just orchestration around these primitives. We can call them directly.

FP8 dtype choice
================
There are two FP8 formats. We use both, following the standard convention:
  - float8_e4m3fn: 4-bit exponent, 3-bit mantissa, range [-448, 448]
    Higher precision (more mantissa bits), used for input and weight.
  - float8_e5m2:   5-bit exponent, 2-bit mantissa, range [-57344, 57344]
    Wider range (more exponent bits), used for gradients which can be large.

torch._scaled_mm layout requirements
=====================================
The cuBLAS FP8 kernel requires specific memory layouts:
  - First argument (A):  must be row-major (contiguous)
  - Second argument (B): must be column-major (B.t().contiguous().t())
If B is obtained by transposing a contiguous tensor (e.g. weight.t()), it is
already column-major — no copy needed. Otherwise we use _to_col_major().

How this differs from torchao's approach
========================================
torchao uses a "tensor subclass" architecture: Float8TrainingTensor is a subclass
of torch.Tensor that bundles FP8 data + scale + metadata. It implements
__torch_dispatch__ with a dispatch table that intercepts every aten op (mm, t,
reshape, clone, ...) and handles it in FP8-aware fashion. When you call
  output = input @ weight.T
the @ operator dispatches to aten.mm, which gets intercepted and routed to
torch._scaled_mm behind the scenes. This is ~2000 lines of code because you need
a handler for every tensor operation that might touch an FP8 tensor.

We take a simpler approach: a single autograd.Function (_Float8Matmul) that takes
full-precision inputs, quantizes to FP8 internally, calls _scaled_mm, and returns
full-precision outputs. Marked @allow_in_graph so torch.compile treats it as one
opaque node rather than trying to trace inside.

The trade-off is in how torch.compile sees the two approaches:
  - torchao: compile decomposes the tensor subclass (via __tensor_flatten__) and
    sees every individual op (amax, scale, cast, _scaled_mm) as separate graph
    nodes. Inductor can fuse these with surrounding operations (e.g. fuse the
    amax computation with the preceding layer's activation function).
  - ours: compile sees a single opaque call. It can optimize everything around
    the FP8 linear (attention, norms, etc.) but cannot fuse across the boundary.

Both call the exact same cuBLAS _scaled_mm kernel — the GPU matmul is identical.
The difference is only in the "glue" ops (amax, scale, cast) which are tiny
compared to the matmul. In practice this means our version is slightly faster
(less compilation overhead, no tensor subclass dispatch cost) but can produce
subtly different floating-point rounding paths under torch.compile, since Inductor
generates a different graph. Numerics are bitwise identical in eager mode.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Avoid division by zero when computing scale from an all-zeros tensor
EPS = 1e-12
FP8_OUTPUTS = ("forward", "grad_input", "grad_weight")
# Per-shape startup bounds for synthetic inputs against the BF16 path.
STARTUP_FP8_LIMITS = {
    "max_rms_relative": dict.fromkeys(FP8_OUTPUTS, 0.20),
    "min_cosine": dict.fromkeys(FP8_OUTPUTS, 0.98),
}


def fp8_error_failures(output, stats, thresholds=None):
    if stats["nonfinite"]:
        return [f"nonfinite={stats['nonfinite']}"]
    if any(stats.get(key) is None or not math.isfinite(stats[key]) for key in ("rms_relative", "cosine")):
        return ["undefined or nonfinite derived metrics"]
    if thresholds is None:
        return []
    failures = []
    if stats["rms_relative"] > thresholds["max_rms_relative"][output]:
        failures.append(f"rms_relative={stats['rms_relative']:.4g} exceeded threshold")
    if stats["cosine"] < thresholds["min_cosine"][output]:
        failures.append(f"cosine={stats['cosine']:.4g} below threshold")
    return failures


@torch.no_grad()
def _to_fp8(x, fp8_dtype):
    """Dynamically quantize a tensor to FP8 using tensorwise scaling.

    "Tensorwise" means one scalar scale for the entire tensor (as opposed to
    "rowwise" which computes a separate scale per row). Tensorwise is faster
    because cuBLAS handles the scaling; rowwise needs the CUTLASS kernel.

    Returns (fp8_data, inverse_scale) for use with torch._scaled_mm.
    """
    fp8_max = torch.finfo(fp8_dtype).max
    # Compute the max absolute value across the entire tensor
    amax = x.float().abs().max()
    # Scale maps [0, amax] -> [0, fp8_max]. Use float64 for the division to
    # ensure consistent numerics between torch.compile and eager mode.
    # (torchao does the same upcast — without it, compile/eager can diverge)
    scale = fp8_max / amax.double().clamp(min=EPS)
    scale = scale.float()
    # Quantize: scale into FP8 range, saturate (clamp prevents overflow when
    # casting — PyTorch's default is to wrap, not saturate), then cast to FP8
    x_scaled = x.float() * scale
    x_clamped = x_scaled.clamp(-fp8_max, fp8_max)
    x_fp8 = x_clamped.to(fp8_dtype)
    # _scaled_mm expects the *inverse* of our scale (it multiplies by this to
    # convert FP8 values back to the original range during the matmul)
    inv_scale = scale.reciprocal()
    return x_fp8, inv_scale


@torch.no_grad()
def tensorwise_scale_diagnostics(x: torch.Tensor, fp8_dtype: torch.dtype) -> dict:
    """Read-only diagnostics for one operand of the tensorwise FP8 recipe.

    This does not modify x or any training Scale state. Dynamic Scale is
    recomputed from each operand in this recipe, so no persistent Scale exists.
    Invalid/empty inputs are reported without invoking the quantizer.
    """
    if fp8_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError(f"unsupported FP8 dtype: {fp8_dtype}")
    detached = x.detach()
    count = detached.numel()
    finite = torch.isfinite(detached)
    nonfinite = count - int(finite.sum().item())
    zero_count = int(((detached == 0) & finite).sum().item())
    result = {
        "dtype": str(fp8_dtype),
        "elements": count,
        "input_nonfinite": nonfinite,
        "zero_count": zero_count,
        "zero_fraction": zero_count / count if count else None,
        "amax": None,
        "inverse_scale": None,
        "scale": None,
        "scale_finite_positive": False,
        "nonfinite_quantized": None,
        "saturated_fraction": None,
        "nonzero_underflow_fraction": None,
    }
    if count == 0 or nonfinite:
        return result
    original = detached.float()
    quantized, inverse_scale = _to_fp8(detached, fp8_dtype)
    decoded = quantized.float()
    maximum = torch.finfo(fp8_dtype).max
    nonzero = original != 0
    inverse = float(inverse_scale.item())
    result.update({
        "amax": float(original.abs().max().item()),
        "inverse_scale": inverse,
        "scale": 1.0 / inverse if inverse > 0 and math.isfinite(inverse) else None,
        "scale_finite_positive": bool(math.isfinite(inverse) and inverse > 0),
        "nonfinite_quantized": int((~torch.isfinite(decoded)).sum().item()),
        "saturated_fraction": float((decoded.abs() >= maximum).sum().item() / count),
        "nonzero_underflow_fraction": float(((decoded == 0) & nonzero).sum().item()
                                            / max(1, int(nonzero.sum().item()))),
    })
    return result


def _to_col_major(x):
    """Rearrange a 2D tensor's memory to column-major layout.

    torch._scaled_mm requires its second operand in column-major layout.
    The trick: transpose -> contiguous (forces a copy in transposed order)
    -> transpose back. The result has the same logical shape but column-major
    strides, e.g. a [M, N] tensor gets strides (1, M) instead of (N, 1).
    """
    return x.t().contiguous().t()


# allow_in_graph tells torch.compile to treat this as an opaque operation —
# dynamo won't try to decompose it into smaller ops. See the module docstring
# for how this differs from torchao's tensor subclass approach.
@torch._dynamo.allow_in_graph
class _Float8Matmul(torch.autograd.Function):
    """Custom autograd for the three FP8 GEMMs of a Linear layer.

    The forward quantizes input and weight to FP8 and saves
    the quantized tensors + scales for backward.
    """

    @staticmethod
    def forward(ctx, input_2d, weight, cast):
        ctx.cast = cast
        # Quantize both operands to e4m3 (higher precision format)
        input_fp8, input_inv = cast(input_2d.contiguous(), torch.float8_e4m3fn)
        weight_fp8, weight_inv = cast(weight.contiguous(), torch.float8_e4m3fn)
        ctx.save_for_backward(input_fp8, input_inv, weight_fp8, weight_inv)

        # output = input @ weight.T
        # input_fp8 is [B, K] contiguous = row-major (good for first arg)
        # weight_fp8 is [N, K] contiguous, so weight_fp8.t() is [K, N] with
        # strides (1, K) = column-major (good for second arg, no copy needed!)
        output = torch._scaled_mm(
            input_fp8,
            weight_fp8.t(),
            scale_a=input_inv,
            scale_b=weight_inv,
            out_dtype=input_2d.dtype,
            # use_fast_accum=True accumulates the dot products in lower precision.
            # Slightly less accurate but measurably faster. Standard practice for
            # the forward pass; we use False in backward for more precise gradients.
            use_fast_accum=True,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        in_fp8, in_inv, w_fp8, w_inv = ctx.saved_tensors

        # === GEMM 1: grad_input = grad_output @ weight ===
        # Shapes: [B, N] @ [N, K] -> [B, K]
        # Gradients use e5m2 (wider range), weights use e4m3 (higher precision)
        go_fp8, go_inv = ctx.cast(grad_output.contiguous(), torch.float8_e5m2)
        # go_fp8 is [B, N] contiguous = row-major, good for first arg
        # w_fp8 is [N, K] contiguous = row-major, need column-major for second arg
        w_col = _to_col_major(w_fp8)
        grad_input = torch._scaled_mm(
            go_fp8,
            w_col,
            scale_a=go_inv,
            scale_b=w_inv,
            out_dtype=grad_output.dtype,
            use_fast_accum=False,
        )

        # === GEMM 2: grad_weight = grad_output.T @ input ===
        # Shapes: [N, B] @ [B, K] -> [N, K]
        # go_fp8 is [B, N] contiguous, we need go.T = [N, B] as first arg.
        # Transposing gives column-major, but first arg needs row-major,
        # so we must call .contiguous() to physically rearrange the memory.
        go_T = go_fp8.t().contiguous()  # [N, B] row-major
        in_col = _to_col_major(in_fp8)    # [B, K] column-major
        grad_weight = torch._scaled_mm(
            go_T,
            in_col,
            scale_a=go_inv,
            scale_b=in_inv,
            out_dtype=grad_output.dtype,
            use_fast_accum=False,
        )

        return grad_input, grad_weight, None


class Float8Linear(nn.Linear):
    """Drop-in nn.Linear replacement that does FP8 compute.

    Weights and biases remain in their original precision (e.g. fp32/bf16).
    Only the matmul is performed in FP8 via the _Float8Matmul autograd function.
    """

    def forward(self, input):
        if input.dtype != torch.bfloat16:
            raise TypeError(f"Float8Linear requires bfloat16 activations, got {input.dtype}")
        # _scaled_mm only works on 2D tensors, so flatten batch dimensions
        orig_shape = input.shape
        input_2d = input.reshape(-1, orig_shape[-1])
        # Weight backward reduces over tokens, which must be aligned for _scaled_mm.
        tokens = input_2d.shape[0]
        padding = (-tokens) % 16
        if padding and torch.is_grad_enabled() and (input.requires_grad or self.weight.requires_grad):
            input_2d = torch.nn.functional.pad(input_2d, (0, 0, 0, padding))
        output = _Float8Matmul.apply(input_2d, self.weight, getattr(self, "cast_fp8", _to_fp8))
        if padding:
            output = output[:tokens]
        output = output.reshape(*orig_shape[:-1], output.shape[-1])
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output


    @classmethod
    def from_float(cls, mod):
        """Create Float8Linear from nn.Linear, sharing the same weight and bias.

        Uses meta device to avoid allocating a temporary weight tensor — we
        create the module shell on meta (shapes/dtypes only, no memory), then
        point .weight and .bias to the original module's parameters.
        """
        with torch.device("meta"):
            new_mod = cls(mod.in_features, mod.out_features, bias=False)
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
        return new_mod


def compare_float8_linear(layer, activations):
    """Compare one real activation batch with BF16 Linear and FP8 GEMMs.

    Relative error uses a 1e-3 denominator floor. Quantiles use at most 4096
    evenly spaced values so diagnostics remain bounded for large layers.
    """
    if not isinstance(layer, Float8Linear):
        raise TypeError("layer must be a converted Float8Linear")
    if activations.dtype != torch.bfloat16:
        raise TypeError("activations must be bfloat16")
    if activations.ndim != 2 or activations.shape[1] != layer.in_features:
        raise ValueError("activations must have shape (rows, layer.in_features)")

    def metrics(actual, reference):
        a, b = actual.detach().flatten(), reference.detach().flatten()
        nonfinite = int((~(torch.isfinite(a) & torch.isfinite(b))).sum().item())
        stride = max(1, (a.numel() + 4095) // 4096)
        a, b = a[::stride].double(), b[::stride].double()
        diff = (a - b).abs()
        relative = diff / b.abs().clamp_min(1e-3)
        actual_norm, reference_norm = a.norm().item(), b.norm().item()
        difference_norm = diff.norm().item()
        rms_relative = (difference_norm / reference_norm if reference_norm
                        else 0.0 if not difference_norm else None)
        cosine = (F.cosine_similarity(a, b, dim=0, eps=0).item() if actual_norm and reference_norm
                  else float(actual_norm == reference_norm))
        return {
            "sample_max_abs_error": diff.max().item(),
            "sample_p95_abs_error": torch.quantile(diff, 0.95).item(),
            "sample_max_relative_error": relative.max().item(),
            "sample_p95_relative_error": torch.quantile(relative, 0.95).item(),
            "nonfinite_count": nonfinite,
            "nonfinite": nonfinite,
            "rms_relative": rms_relative,
            "cosine": cosine,
            "sampled_elements": a.numel(),
        }

    def saturation_ratio(value):
        flat = value.detach().flatten()
        stride = max(1, (flat.numel() + 4095) // 4096)
        sample = flat[::stride].float()
        maximum = torch.finfo(torch.float8_e4m3fn).max
        scale = maximum / value.detach().float().abs().max().clamp_min(EPS)
        return ((sample * scale).abs() >= maximum).float().mean().item()

    with torch.enable_grad():
        x = activations.detach().requires_grad_()
        weight = layer.weight.detach().requires_grad_()
        reference_output = F.linear(x, weight.to(x.dtype))
        if layer.bias is not None:
            reference_output = reference_output + layer.bias.detach().to(reference_output.dtype)
        fp8_output = _Float8Matmul.apply(x, weight, getattr(layer, "cast_fp8", _to_fp8))
        if layer.bias is not None:
            fp8_output = fp8_output + layer.bias.detach().to(fp8_output.dtype)
        # Compare both backwards with the same nonzero upstream gradient.
        generator = torch.Generator(device=x.device).manual_seed(1730)
        grad = torch.randn(reference_output.shape, device=x.device, dtype=x.dtype, generator=generator)
        fp8_grad_x, fp8_grad_weight = torch.autograd.grad(fp8_output, (x, weight), grad)
        reference_grad_x, reference_grad_weight = torch.autograd.grad(
            reference_output, (x, weight), grad,
        )
    return {
        "forward": metrics(fp8_output, reference_output),
        "grad_input": metrics(fp8_grad_x, reference_grad_x),
        "grad_weight": metrics(fp8_grad_weight, reference_grad_weight),
        "e4m3_activation_scale": tensorwise_scale_diagnostics(x, torch.float8_e4m3fn),
        "e4m3_weight_scale": tensorwise_scale_diagnostics(weight, torch.float8_e4m3fn),
        "e5m2_output_gradient_scale": tensorwise_scale_diagnostics(
            grad, torch.float8_e5m2),
        "sampled_activation_saturation_ratio": saturation_ratio(x),
        "sampled_weight_saturation_ratio": saturation_ratio(weight),
        "sampled_rows": x.shape[0],
        "reference_dtype": str(x.dtype),
    }


def preflight_float8_training(module, device, compute_dtype):
    """Exercise every converted Linear shape's FP8 forward/backward on each rank.

    The probe uses real weights and a bounded 16-row activation. It does not
    change model parameters or accumulate gradients on them. A CUDA kernel
    failure may poison the process, so it must propagate immediately rather
    than enter a distributed collective from the failed rank.
    """
    device = torch.device(device)
    layers = [(name, layer) for name, layer in module.named_modules() if isinstance(layer, Float8Linear)]
    checked_shapes = []
    diagnostics = {}
    if device.type != "cuda":
        raise RuntimeError(f"FP8 training requires CUDA, got {device}")
    if compute_dtype != torch.bfloat16:
        raise RuntimeError(f"FP8 training requires bfloat16 compute, got {compute_dtype}")
    capability = torch.cuda.get_device_capability(device)
    if capability < (8, 9):
        raise RuntimeError(f"FP8 scaled matmul requires SM 8.9 or newer, got SM {capability[0]}.{capability[1]}")
    if not layers:
        raise RuntimeError("FP8 was requested but no Linear layers were converted")
    generator = torch.Generator(device=device).manual_seed(1729)
    with torch.enable_grad():
        for name, layer in layers:
            shape = (layer.in_features, layer.out_features)
            if shape in checked_shapes:
                continue
            actual_device = torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
            if layer.weight.device != actual_device:
                raise RuntimeError(f"{name} weight is on {layer.weight.device}, expected {actual_device}")
            x = torch.randn((16, shape[0]), device=device, dtype=compute_dtype,
                            generator=generator)
            comparison = compare_float8_linear(layer, x)
            failures = [f"{key}: {failure}" for key in FP8_OUTPUTS
                        for failure in fp8_error_failures(key, comparison[key], STARTUP_FP8_LIMITS)]
            if failures:
                raise RuntimeError(f"{name} failed FP8 numerical preflight: {', '.join(failures)}")
            diagnostics[name] = comparison
            checked_shapes.append(shape)
    return {"converted_layers": len(layers), "checked_shapes": checked_shapes,
            "device": str(device), "compute_dtype": str(compute_dtype),
            "diagnostics": diagnostics, "activation_source": "synthetic normal",
            "reference": "bf16", "thresholds": STARTUP_FP8_LIMITS}


class Float8LinearConfig:
    """Minimal config matching torchao's API. Only tensorwise recipe is supported."""

    @staticmethod
    def from_recipe_name(recipe_name):
        if recipe_name != "tensorwise":
            raise ValueError(
                f"Only 'tensorwise' recipe is supported, got '{recipe_name}'. "
                f"Rowwise/axiswise recipes require the full torchao library."
            )
        return Float8LinearConfig()


def convert_to_float8_training(module, *, config=None, module_filter_fn=None):
    """Replace nn.Linear layers with Float8Linear throughout a module.

    Walks the module tree in post-order (children before parents) and swaps
    each nn.Linear that passes the optional filter. The new Float8Linear shares
    the original weight and bias tensors — no copies, no extra memory.

    Args:
        module: Root module to convert.
        config: Float8LinearConfig (accepted for API compat, only tensorwise supported).
        module_filter_fn: Optional filter(module, fqn) -> bool. Only matching Linears
            are converted. Common use: skip layers with dims not divisible by 16
            (hardware requirement for FP8 matmuls on H100).
    """
    def _convert(mod, prefix=""):
        for name, child in mod.named_children():
            fqn = f"{prefix}.{name}" if prefix else name
            _convert(child, fqn)
            if owns_linear_weight(child) and not isinstance(child, Float8Linear):
                if module_filter_fn is None or module_filter_fn(child, fqn):
                    setattr(mod, name, Float8Linear.from_float(child))

    _convert(module)
    return module


def owns_linear_weight(module):
    """A replacement may register a weight only when the original Linear owns it."""
    return isinstance(module, nn.Linear) and module._parameters.get("weight") is not None
