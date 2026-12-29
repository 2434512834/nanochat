"""
A nice and efficient mixed AdamW/Muon Combined Optimizer.
Usually the embeddings and scalars go into AdamW, and the matrix parameters go into Muon.
The same class handles both single GPU and distributed training: when there is no
multi-rank process group, the communication ops are simply skipped and every rank
(i.e. the only rank) owns all of the parameters.

Adapted from: https://github.com/KellerJordan/modded-nanogpt
Further contributions from @karpathy and @chrisjmccormick.
"""

import math
from collections import defaultdict
from ctypes import c_float
from functools import lru_cache, wraps
from types import FunctionType

import torch
import torch.distributed as dist
from torch import Tensor
from nanochat.common import COMPUTE_DTYPE
from nanochat.optimizer_state import validate_master, validate_moment
from nanochat.training_routes.decay import safe_decay_product

# -----------------------------------------------------------------------------
"""
Good old AdamW optimizer, fused kernel.
https://arxiv.org/abs/1711.05101
"""

def _lerp_weight(target: Tensor, weight: Tensor):
    """Use the scalar overload for a host coefficient on eager CUDA (torch 2.5)."""
    if not torch.compiler.is_compiling() and target.is_cuda and weight.device.type == "cpu" and weight.ndim == 0:
        return weight.item()
    return weight


# Allow eager execution when many parameter shapes exhaust Dynamo's
# specialization cache in a long-lived training process.
@torch.compile(dynamic=False, fullgraph=False)
def adamw_step_fused(
    p: Tensor,              # (32768, 768) - parameter tensor
    grad: Tensor,           # (32768, 768) - gradient, same shape as p
    exp_avg: Tensor,        # (32768, 768) - first moment, same shape as p
    exp_avg_sq: Tensor,     # (32768, 768) - second moment, same shape as p
    step_t: Tensor,         # () - 0-D CPU tensor, step count
    lr_t: Tensor,           # () - 0-D CPU tensor, learning rate
    beta1_t: Tensor,        # () - 0-D CPU tensor, beta1
    beta2_t: Tensor,        # () - 0-D CPU tensor, beta2
    eps_t: Tensor,          # () - 0-D CPU tensor, epsilon
    wd_t: Tensor,           # () - 0-D CPU tensor, weight decay
    *, norm_checked: bool = False,
) -> None:
    """
    Fused AdamW step: weight_decay -> momentum_update -> bias_correction -> param_update
    All in one compiled graph to eliminate Python overhead between ops.
    The 0-D CPU tensors avoid recompilation when hyperparameter values change.
    """
    # Some params (wte) are stored in bf16, so do the math in fp32 and
    # cast back at the end. MPS errors on mixed-dtype ops (CUDA promotes them), and
    # scalar arithmetic like 1 - beta2 loses all precision in bf16. compile fuses the casts.
    p32 = p.float()
    exp_avg32 = exp_avg.float()
    exp_avg_sq32 = exp_avg_sq.float()
    grad32 = grad.float()
    # A standalone call must satisfy the same FP32 square bound as step().
    # Production already checked every reduced gradient before any updates.
    if not norm_checked and not torch.isfinite(grad32.norm().square()):
        raise NonFiniteGradientError("AdamW squared gradient norm is not finite in FP32")
    # Weight decay (decoupled, applied before the update)
    p32.mul_(1 - lr_t * wd_t)
    # Update running averages (lerp_ is cleaner and fuses well)
    exp_avg32.lerp_(grad32, _lerp_weight(exp_avg32, 1 - beta1_t))
    exp_avg_sq32.lerp_(grad32.square(), _lerp_weight(exp_avg_sq32, 1 - beta2_t))
    # Bias corrections
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    # Compute update and apply
    denom = (exp_avg_sq32 / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    update = exp_avg32 / denom
    if not torch.compiler.is_compiling() and step_size.device.type == "cpu":
        # Preserve eager add_'s fused rounding for the host scalar.
        p32.add_(update, alpha=-float(step_size))
    else:
        # Keep the coefficient in the graph without a device scalar read.
        p32.sub_(update * step_size)
    # Write back (no-ops in the common case where everything is already fp32)
    p.copy_(p32)
    exp_avg.copy_(exp_avg32)
    exp_avg_sq.copy_(exp_avg_sq32)

# -----------------------------------------------------------------------------
"""
Muon optimizer adapted and simplified from modded-nanogpt.
https://github.com/KellerJordan/modded-nanogpt

Background:
Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
zero even beyond the point where the iteration no longer converges all the way to one everywhere
on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
performance at all relative to UV^T, where USV^T = G is the SVD.

Here, an alternative to Newton-Schulz iteration with potentially better convergence properties:
Polar Express Sign Method for orthogonalization.
https://arxiv.org/pdf/2505.16932
by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.

NorMuon variance reduction: per-neuron/column adaptive learning rate that normalizes
update scales after orthogonalization (Muon's output has non-uniform scales across neurons).
https://arxiv.org/pdf/2510.05491

Two more (very) slight and optional improvements:
1) MuonEq row equilibration: rescale each row to the mean row norm so the spectrum
entering orthogonalization is better conditioned (https://arxiv.org/abs/2603.28254)
2) Muon+ renormalization: snap the Frobenius norm to sqrt(min(m, n)), the norm of an exactly
semi-orthogonal matrix, correcting for under-convergence of the polar iteration (https://arxiv.org/abs/2602.21545)

Some of the changes in nanochat implementation:
- Uses a simpler, more general approach to parameter grouping and stacking
- Uses a single fused kernel for the momentum -> polar_express -> variance_reduction -> update step
- Makes no assumptions about model architecture (e.g. that attention weights are fused into QKVO format)
"""

# Coefficients for Polar Express (computed for num_iters=5, safety_factor=2e-2, cushion=2)
# From https://arxiv.org/pdf/2505.16932
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


# Independent minimax schedule, generated by scripts/generate_pe8.py.
polar_express_coeffs_8 = (
    (8.12471766484865, -22.23493087038433, 15.669493810949831),
    (4.026528540727646, -2.7778248154347764, 0.49348118970415955),
    (3.8712655426296996, -2.741123432883039, 0.4997995960419325),
    (3.253352605265299, -2.3449578445647568, 0.4619670395911477),
    (2.2555411960341347, -1.5726454988793424, 0.37932668581748885),
    (1.854217066458234, -1.194860788077915, 0.3412830731166986),
    (1.8382367459344968, -1.1779044686804494, 0.3396492027216688),
    (1.8749999980503391, -1.2499999961006782, 0.3749999980503392),
)


def _ns_steps_error(steps):
    limit = len(polar_express_coeffs)
    if type(steps) is not int or not (1 <= steps <= limit or steps == 8):
        return f"Muon ns_steps must be an integer in [1, {limit}] or 8, got {steps!r}"
    return None


@torch.compile(dynamic=False, fullgraph=False)
def muon_step_fused(
    stacked_grads: Tensor,          # (12, 768, 3072) - stacked gradients
    stacked_params: Tensor,         # (12, 768, 3072) - stacked parameters
    momentum_buffer: Tensor,        # (12, 768, 3072) - first moment buffer
    second_momentum_buffer: Tensor, # (12, 768, 1) or (12, 1, 3072) - factored second moment
    momentum_t: Tensor,             # () - 0-D CPU tensor, momentum coefficient
    lr_t: Tensor,                   # () - 0-D CPU tensor, learning rate
    wd_t: Tensor,                   # () - 0-D CPU tensor, weight decay
    beta2_t: Tensor,                # () - 0-D CPU tensor, beta2 for second moment
    ns_steps: int,                  # 5 - number of Newton-Schulz/Polar Express iterations
    red_dim: int,                   # -1 or -2 - reduction dimension for variance
    use_bf16: bool = False,         # resolved model precision; static compile specialization
    block_rows: int = 0,
) -> None:
    """
    Fused Muon step: momentum -> polar_express -> variance_reduction -> cautious_update
    All in one compiled graph to eliminate Python overhead between ops.
    Some of the constants are 0-D CPU tensors to avoid recompilation when values change.
    """

    if error := _ns_steps_error(ns_steps):
        raise ValueError(error)
    X = _prepare_muon(stacked_grads, momentum_buffer, momentum_t, use_bf16, block_rows)
    X = _polar_iterations(X, ns_steps)
    # Cast back to the param dtype (MPS errors on the mixed-dtype ops below when X is bf16)
    g = X.reshape_as(stacked_params).to(stacked_params.dtype)

    g = _scale_muon(g, second_momentum_buffer, beta2_t, red_dim)
    _apply_muon(g, stacked_params, lr_t, wd_t)


def _prepare_muon(stacked_grads, momentum_buffer, momentum_t, use_bf16, block_rows, *, reuse_work=False):
    # Nesterov momentum
    # Form the complement before casting: BF16 rounds 0.999 to exactly 1.
    contribution = (1 - momentum_t).to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, _lerp_weight(momentum_buffer, contribution))
    if stacked_grads.dtype == torch.bfloat16:
        g = torch.lerp(momentum_buffer, stacked_grads, _lerp_weight(stacked_grads, contribution),
                       out=stacked_grads)
    else:
        momentum = momentum_t.to(stacked_grads.dtype)
        g = stacked_grads.lerp_(momentum_buffer, _lerp_weight(stacked_grads, momentum))

    # Cast to BF16 for speed when available.
    X = g.bfloat16() if use_bf16 else g

    # MuonEq row equilibration: rescale each row to the mean row norm so the spectrum entering orthogonalization is better conditioned
    if reuse_work:
        # X has already rounded to BF16. The private FP32 stack can hold
        # exactly that rounded input for both norms, without another cast buffer.
        g.copy_(X)
        target = g.norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
        row_norm = g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        X.mul_((target / row_norm).to(X.dtype))
    else:
        target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
        row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        X = X * (target / row_norm).to(X.dtype)

    # Polar Express orthogonalization: replace each update with the nearest orthogonal matrix
    if block_rows:
        X = X.reshape(-1, block_rows, X.size(-1))
    denominator = X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6
    return X.div_(denominator) if reuse_work else X / denominator


def _polar_iterations(X, ns_steps, *, fused=False, factored=False):
    coeffs = polar_express_coeffs_8 if ns_steps == 8 else polar_express_coeffs[:ns_steps]
    # Block FP32 projections can change the sign of a near-zero update
    # (and thus the cautious decay mask). Factor A(bI+cA) so the two
    # terms combine inside the GEMM instead of rounding A² separately.
    if factored:
        eye = torch.eye(min(X.shape[-2:]), device=X.device, dtype=X.dtype)
    if X.size(-2) > X.size(-1): # Tall matrix
        for a, b, c in coeffs:
            A = X.mT @ X
            B = A @ (b * eye + c * A) if factored else b * A + c * (A @ A)
            X = torch.baddbmm(X, X, B, beta=a) if fused else a * X + X @ B
    else: # Wide matrix (original math)
        for a, b, c in coeffs:
            A = X @ X.mT
            B = A @ (b * eye + c * A) if factored else b * A + c * (A @ A)
            X = torch.baddbmm(X, B, X, beta=a) if fused else a * X + B @ X
    return X


def _scale_muon(g, second_momentum_buffer, beta2_t, red_dim, *, reuse_work=False):
    # Muon+ renormalization: snap Frobenius norm to sqrt(min(m, n))
    target_norm = min(g.size(-2), g.size(-1)) ** 0.5
    current_norm = g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    factor = (target_norm / current_norm).to(g.dtype)
    # Only the staged update owns a disposable stack. Its original polar
    # output is dead after normalization. Keep all reduction shapes unchanged.
    g = g.mul_(factor) if reuse_work else g * factor

    # Variance reduction
    contribution = (1 - beta2_t).to(second_momentum_buffer.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype),
                                 _lerp_weight(second_momentum_buffer, contribution))
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    return g * final_scale.to(g.dtype)


def _apply_muon(g, stacked_params, lr_t, wd_t):
    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


def _muon_graph(fn, *, dynamic):
    """Keep exact reduction shapes in separate, bounded compile families."""
    def argument_key(value):
        if not isinstance(value, Tensor):
            return type(value), value
        shape = tuple(value.shape)
        if dynamic and shape:
            # Only the stack dimension is variable. Dynamo may still need a
            # separate graph for a singleton or empty stack.
            shape = (None if shape[0] > 1 else shape[0], *shape[1:])
        return value.device, value.dtype, shape, value.stride(), value.requires_grad

    @lru_cache(maxsize=32)
    def compile_family(signature):
        # Dynamo counts frame specializations per code object. An optimizer
        # stage must not spend the budget of unrelated shapes and policies.
        clone = FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__,
                             fn.__defaults__, fn.__closure__)
        clone.__kwdefaults__ = fn.__kwdefaults__
        return torch.compile(clone, dynamic=dynamic, fullgraph=True)

    @wraps(fn)
    def run(*args, **kwargs):
        precision = (torch.get_float32_matmul_precision(), torch.get_deterministic_debug_mode(),
                     torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
                     torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"),
                     torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"))
        signature = (tuple(map(argument_key, args)),
                     tuple(sorted((name, argument_key(value)) for name, value in kwargs.items())),
                     precision)
        return compile_family(signature)(*args, **kwargs)

    return run


# These reductions always see a full parameter group. Specialize both on
# its shape so a fresh process cannot choose different reduction arithmetic
# from a process that has already seen the other projection shapes.
def _prepare_fp32(work, momentum, momentum_t, block_rows, use_bf16, chunked=False):
    reuse = not torch.compiler.is_compiling() and chunked and use_bf16
    work.copy_(_prepare_muon(work, momentum, momentum_t, use_bf16, block_rows, reuse_work=reuse).view_as(work))


def _scale_fp32(work, variance, beta2_t, red_dim, chunked=False):
    reuse = not torch.compiler.is_compiling() and chunked
    work.copy_(_scale_muon(work, variance, beta2_t, red_dim, reuse_work=reuse))


# Specializing on each tail length can exhaust the compilation cache and
# mix eager and compiled arithmetic within one step. Only GEMMs and the
# pointwise parameter update see a variable batch dimension.
def _polar_batched(x, ns_steps, *, factored=False):
    # Fuse the residual addition into GEMM to avoid a rounded a*x temporary.
    return _polar_iterations(x, ns_steps, fused=x.dtype == torch.float32, factored=factored)


def _polar_with_precision(operand, ns_steps, *, factored=False):
    # A preceding inference load may have enabled TF32 globally. The FP32
    # Newton-Schulz iterations need full mantissas even under that policy.
    if not operand.is_cuda or operand.dtype != torch.float32:
        return _polar_batched(operand, ns_steps)
    options = {"factored": True} if factored else {}
    previous = torch.get_float32_matmul_precision()
    if previous == "highest":
        return _polar_batched(operand, ns_steps, **options)
    try:
        torch.set_float32_matmul_precision("highest")
        return _polar_batched(operand, ns_steps, **options)
    finally:
        torch.set_float32_matmul_precision(previous)


_prepare_fp32 = _muon_graph(_prepare_fp32, dynamic=False)
_scale_fp32 = _muon_graph(_scale_fp32, dynamic=False)
_polar_batched = _muon_graph(_polar_batched, dynamic=True)
_apply_fp32 = _muon_graph(_apply_muon, dynamic=True)


def _staged_fp32_update(work, params, momentum, variance, momentum_t, lr_t, wd_t, beta2_t,
                         ns_steps, red_dim, block_rows, limit, use_bf16):
    """Keep CUDA reduction shapes identical to the full FP32 reference.

    work is the private, clipped gradient stack. Reuse it between passes so
    neither the polar iterates nor the parameter stack need full-group storage.
    """
    if error := _ns_steps_error(ns_steps):
        raise ValueError(error)
    _prepare_fp32(work, momentum, momentum_t, block_rows, use_bf16, limit < len(params))
    # Highly rectangular projections can switch CUDA batched GEMM algorithms
    # with batch size, even when the input norms are identical. Preserve the
    # reference batch for their polar iteration. Parameter stacking stays
    # bounded by limit, including for these groups.
    rows, cols = block_rows or work.size(-2), work.size(-1)
    polar_limit = len(work) if max(rows, cols) >= 8 * min(rows, cols) else limit
    for part in work.split(polar_limit):
        x = part.view(-1, block_rows, work.size(-1)) if block_rows else part
        # Preserve batched GEMM for a singleton tail, without duplicating state.
        padded = x.size(0) == 1 and work.size(0) > 1
        # BF16 normalization results are exactly representable in FP32 work.
        # A view carries guards on the full gradient stack (_base), while a
        # padded tail has no base. Detach the no-grad operand without copying
        # so the compiled polynomial specializes only on its actual input.
        operand = x.bfloat16() if use_bf16 else x.detach()
        result = _polar_with_precision(torch.cat((operand, operand)) if padded else operand, ns_steps,
                                       factored=bool(block_rows) and not use_bf16)
        x.copy_(result[:len(x)])
        del result, operand

    _scale_fp32(work, variance, beta2_t, red_dim, limit < len(params))
    for start in range(0, len(params), limit):
        part = slice(start, start + limit)
        stacked = torch.stack(params[part])
        _apply_fp32(work[part].detach(), stacked, lr_t, wd_t)
        work[part].copy_(stacked)
        del stacked

# -----------------------------------------------------------------------------

class _PreservedStateTensor:
    """Keep an optimizer state tensor out of PyTorch's parameter-dtype cast on load."""

    __slots__ = ("tensor",)

    def __init__(self, tensor: Tensor):
        self.tensor = tensor


class NonFiniteGradientError(RuntimeError):
    """A reduced gradient or its global FP32 norm is not finite."""


def _coefficient_error(group):
    """Check the actual FP32 coefficients without allocating device scalars."""
    try:
        if group["kind"] == "adamw":
            if group.get("state_dtype", "param") not in ("param", "float32"):
                return "AdamW state_dtype must be 'param' or 'float32'"
            if not isinstance(group["betas"], (tuple, list)):
                return "Invalid AdamW betas"
            b1, b2 = (c_float(beta).value for beta in group["betas"])
            eps = c_float(group["eps"]).value
            if not (0 <= b1 < 1 and 0 <= b2 < 1 and 0 < eps < math.inf):
                return "Invalid AdamW betas or epsilon after FP32 conversion"
            if c_float(group["lr"]).value / (1 - b1) > torch.finfo(torch.float32).max:
                return "AdamW bias-corrected learning rate overflows FP32"
        else:
            if type(group.get("use_bf16")) is not bool:
                return "Missing or invalid Muon precision policy"
            if not (0 <= group["momentum"] <= 1 and 0 <= group["beta2"] <= 1):
                return "Invalid Muon momentum or beta2"
            # An explicit 1 can disable the corresponding moment. Never
            # silently turn a positive gradient contribution into that policy.
            for key in ("momentum", "beta2"):
                if group[key] < 1 and c_float(group[key]).value == 1:
                    return f"Invalid Muon {key}: rounds to 1 in FP32"
    except (KeyError, TypeError, ValueError, OverflowError):
        return "Invalid optimizer coefficients"
    return None


class MuonAdamW(torch.optim.Optimizer):
    """
    Combined optimizer: Muon for 2D matrix params, AdamW for others.

    AdamW - Fused AdamW optimizer step.

    Muon - MomentUm Orthogonalized by Newton-schulz
    https://kellerjordan.github.io/posts/muon/

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - The Muon optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.

    The same class covers single GPU and distributed training. In the distributed setting
    (a multi-rank process group is initialized), gradients are synchronized here in the
    optimizer (nanochat does not use DDP) and optimizer states are sharded across ranks
    (ZeRO-2 style). On a single rank, all communication is skipped and the rank owns all
    parameters, so the sharded code paths degenerate to plain full-tensor updates.
    Locally normalized objectives average gradients. The shared stages use
    `sum_gradients` for objectives already divided by the global target count.

    Design Goals:
    - Launch gradient communication asynchronously, then validate all reduced
      gradients before any parameter or optimizer-state update
    - Minimize memory by sharding optimizer states across ranks (ZeRO-2 style)
    - Measure the global reduced gradient norm, with optional clipping

    Communication Pattern:
    All ranks follow the same sequence so one invalid late group cannot leave
    earlier groups partially updated:

        Phase 0: Validate every gradient's presence and layout across ranks
        Phase 1: Launch all async reduce_scatter/all_reduce operations
        Phase 2: Wait for all reductions, check finite values and global norm,
                 then optionally clip the reduced update buffers
        Phase 3: Compute updates and launch parameter gathers
        Phase 4: Wait for gathers and copy Muon parameters back

    An error after Phase 3 begins can leave a partial update. The training
    process must stop and resume from a committed checkpoint in that case.

    AdamW Communication (ZeRO-2 style):
    - ReduceScatter the gradient and AllGather the updated parameter for each
      sharded tensor. Each rank owns the corresponding moments and FP32 master.
    - BASE/SFT shard tensors of at least 1024 elements across divisible rows.
      Shared stages can split a contiguous tensor into equal flat slices when
      the row count is indivisible, including smaller PPO critic weights.
    - AllReduce the gradient for replicated tensors, including small
      parameters and indivisible shared-stage tensors.

    Muon Communication (stacked + chunked):
    - All params in a Muon group must have the same shape (caller's responsibility).
    - Stack all K params into a single (K, *shape) tensor for efficient comm.
    - Divide K params across N ranks: each rank "owns" ceil(K/N) params.
    - reduce_scatter the stacked grads so each rank gets its chunk.
    - Each rank computes Muon update only for params it owns.
    - all_gather the updated params back to all ranks.
    - Optimizer state (momentum_buffer, second_momentum_buffer) is sharded by chunk.
    - Padding: if K doesn't divide evenly, we zero-pad to (ceil(K/N) * N) for comm,
      then ignore the padding when copying back.

    Buffer Reuse:
    - For Muon, we allocate stacked_grads for reduce_scatter input, then reuse the
      same buffer as the output for all_gather (stacked_params). This saves memory
      since we don't need both buffers simultaneously.

    Arguments:
        param_groups: List of dicts, each containing:
            - 'params': List of parameters
            - 'kind': 'adamw' or 'muon'
            - For AdamW groups: 'lr', 'betas', 'eps', 'weight_decay', and optional
              'state_dtype' ('param' or 'float32')
            - For Muon groups: 'lr', 'momentum', 'ns_steps', 'beta2', 'weight_decay'
    """
    def __init__(self, param_groups: list[dict], *, distributed: bool = True):
        super().__init__(param_groups, defaults={})
        self.distributed = distributed
        # The shared stages normalize losses by the global target count.
        # BASE/SFT use locally normalized losses and average by default.
        self.sum_gradients = False
        for group in self.param_groups:
            if group["kind"] == "muon":
                if type(group["use_bf16"]) is not bool:
                    raise ValueError("Muon precision policy must be boolean")
                if error := _ns_steps_error(group.get("ns_steps")):
                    raise ValueError(error)
            if group["kind"] == "adamw" and group.get("state_dtype", "param") not in ("param", "float32"):
                raise ValueError("AdamW state_dtype must be 'param' or 'float32'")
        self.muon_update_chunk = 0
        # 0-D CPU tensors to avoid torch.compile recompilation when values change
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self.max_grad_norm: float | None = None
        self.last_step_stats: dict | None = None

    def add_param_group(self, param_group: dict) -> None:
        # Optimizer.__init__ also registers its groups here. Resolve the same
        # default for later additions, before any step or checkpoint export.
        if isinstance(param_group, dict) and param_group.get("kind") == "muon":
            param_group.setdefault("use_bf16", COMPUTE_DTYPE == torch.bfloat16)
        super().add_param_group(param_group)

    def set_gradient_policy(self, max_grad_norm: float | None = None) -> None:
        """Monitor the global reduced gradient, optionally clipping its L2 norm.

        The policy is set by the training run, not saved in parameter groups:
        loading an optimizer checkpoint must not silently change it.
        """
        if max_grad_norm is not None:
            if isinstance(max_grad_norm, bool):
                raise ValueError("max_grad_norm must be a positive finite number or None")
            try:
                max_grad_norm = float(max_grad_norm)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("max_grad_norm must be a positive finite number or None") from error
            if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
                raise ValueError("max_grad_norm must be a positive finite number or None")
        self.max_grad_norm = max_grad_norm

    @staticmethod
    def _muon_effective_lr(lr, shape):
        return lr * max(1.0, shape[-2] / shape[-1]) ** 0.5

    @classmethod
    def _rate_error(cls, group, first):
        muon = group["kind"] == "muon"
        dtype = first.dtype if muon else torch.float32
        try:
            lr, decay = group["lr"], group["weight_decay"]
            if muon:
                lr = cls._muon_effective_lr(lr, first.shape)
            limit = min(torch.finfo(torch.float32).max, torch.finfo(dtype).max)
            tiny = max(torch.finfo(torch.float32).tiny, torch.finfo(dtype).tiny)
            if ((lr == 0 or tiny <= lr <= limit) and 0 <= decay <= limit
                    and safe_decay_product(lr, decay, bf16=dtype == torch.bfloat16)):
                return None
        except (KeyError, TypeError, ValueError, OverflowError, IndexError, ZeroDivisionError):
            pass
        return (f"invalid learning rate or weight decay for {dtype}; use zero or a normal "
                "positive learning rate and effective lr * decay < 1 after rounding")

    def _validate_step_inputs(self, world_size: int) -> None:
        """Reject invalid step inputs on all ranks before reductions or state changes."""
        # Parameter metadata can change without add_param_group or a change
        # in world size. Check it during the existing gradient traversal.
        local_error = None
        if type(self.muon_update_chunk) is not int or (self.muon_update_chunk != 0 and self.muon_update_chunk < 2):
            local_error = "muon_update_chunk must be zero or at least two"
        elif self.muon_update_chunk and world_size != 1:
            local_error = "Chunked Muon updates require a single rank"
        seen = set()
        for index, group in enumerate(self.param_groups):
            kind = group.get("kind")
            params = group["params"]
            if kind not in ("adamw", "muon") or not params:
                local_error = local_error or f"Invalid optimizer group kind or empty group: {kind!r}"
                continue
            first = params[0]
            if kind == "muon" and (first.ndim != 2 or not first.numel()):
                local_error = local_error or "Muon optimizer groups require nonempty matrices"
                continue
            if kind == "muon":
                local_error = local_error or _ns_steps_error(group.get("ns_steps"))
                rows = group.get("block_rows", 0)
                if type(rows) is not int or rows < 0 or (rows and first.shape[0] % rows):
                    local_error = local_error or "Muon block_rows must evenly divide each matrix"
            if error := self._rate_error(group, first):
                local_error = local_error or f"Optimizer group {index} ({kind}) has an {error}"
            local_error = local_error or _coefficient_error(group)
            for p in params:
                if p in seen:
                    local_error = local_error or "Duplicate optimizer parameter"
                seen.add(p)
                if p.dtype == torch.float16:
                    local_error = local_error or "FP16 optimizer parameters are unsupported"
                grad = p.grad
                if grad is None:
                    local_error = local_error or "Optimizer parameter is missing its gradient"
                    continue
                if (grad.layout != torch.strided or grad.shape != p.shape or
                        grad.device != p.device or grad.dtype != p.dtype):
                    local_error = local_error or "Optimizer gradient layout, shape, device or dtype does not match its parameter"
                if (kind == "adamw" and not self.sum_gradients and world_size > 1
                        and p.numel() >= 1024 and p.shape[0] % world_size):
                    local_error = local_error or "AdamW sharded parameter first dimension must be divisible by world_size"
                if kind == "muon" and (p.shape != first.shape or p.dtype != first.dtype or p.device != first.device):
                    local_error = local_error or "Muon group parameters must share shape, dtype and device"
        if world_size > 1:
            # An empty first group must still participate in the error vote.
            device = next((p.device for group in self.param_groups for p in group["params"]), None)
            if device is None:
                device = torch.device("cuda" if dist.get_backend() == "nccl" else "cpu")
            bad = torch.tensor(int(local_error is not None), device=device, dtype=torch.int32)
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bad.item():
                raise ValueError(local_error or "A peer rank has an invalid optimizer gradient or hyperparameter")
        elif local_error is not None:
            raise ValueError(local_error)

    @staticmethod
    def _wait_for_reductions(groups: list[dict], reduce_infos: list[dict]) -> None:
        """Finish every gradient collective before any update can begin."""
        for group, info in zip(groups, reduce_infos):
            if group["kind"] == "adamw":
                for pinfo in info["param_infos"].values():
                    if pinfo["future"] is not None:
                        pinfo["future"].wait()
                        pinfo.pop("reduce_input", None)
            elif info["future"] is not None:
                info["future"].wait()

    @staticmethod
    def _waitable(work):
        """Use a Future when available; Gloo reduce-scatter only exposes Work.wait."""
        try:
            return work.get_future()
        except RuntimeError as error:
            if "getFuture not implemented" not in str(error):
                raise
            return work

    def _check_and_clip_reduced_gradients(
        self, reduce_infos: list[dict], rank: int, world_size: int,
    ) -> dict:
        """Check all update inputs, then measure and optionally clip the true global norm."""
        device = self.param_groups[0]["params"][0].device
        by_device = defaultdict(list)
        replicas = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group["kind"] == "adamw":
                for p in group["params"]:
                    pinfo = info["param_infos"][p]
                    # Count replicated AdamW gradients only on rank zero.
                    grad = pinfo["grad_slice"]
                    target = replicas if rank != 0 and pinfo["is_small"] else by_device[grad.device]
                    target.append(grad)
            else:
                chunk_size = info["chunk_size"]
                start = 0 if group.get("expert_local") else rank * chunk_size
                num_owned = min(chunk_size, max(0, len(group["params"]) - start))
                # Padded Muon rows are communication-only and never updated.
                if num_owned:
                    grad = info["grad_chunk"][:num_owned]
                    by_device[grad.device].append(grad)

        # Each foreach/stack must stay on one device. Counted gradients come
        # first in each bucket, followed by replicas that only vote on finiteness.
        counted = {key: len(grads) for key, grads in by_device.items()}
        for grad in replicas:
            by_device[grad.device].append(grad)
        local_norm_sq = None
        for key, grads in by_device.items():
            num_counted = counted.get(key, 0)
            # Long CPU vector_norm reductions lose small squares in FP32.
            # Round each norm back before squaring so overflow rejection and
            # the all-reduce dtype stay FP32, including on padding-only ranks.
            accumulation = torch.float64 if key.type == "cpu" else torch.float32
            norms = torch.stack(torch._foreach_norm(grads, 2, dtype=accumulation)).float()
            partial = norms[:num_counted].square().sum()
            if num_counted < len(grads):
                # Propagate bad replicas through the same SUM as the norm.
                # Finite replicas still participate in clipping below.
                partial.masked_fill_(~norms[num_counted:].isfinite().all(), float("inf"))
            partial = partial.to(device)
            local_norm_sq = partial if local_norm_sq is None else local_norm_sq + partial
        if local_norm_sq is None:
            # A rank with only padding must still participate in the collective.
            local_norm_sq = torch.zeros((), device=device, dtype=torch.float32)
        if world_size > 1:
            dist.all_reduce(local_norm_sq, op=dist.ReduceOp.SUM)
        global_norm = local_norm_sq.sqrt().item()
        if not math.isfinite(global_norm):
            raise NonFiniteGradientError("The global FP32 gradient norm is not finite")
        coefficient = 1.0
        if self.max_grad_norm is not None and global_norm > self.max_grad_norm:
            coefficient = self.max_grad_norm / global_norm
            # A positive Python float can become zero in the FP32 multiply
            # (including flush-to-zero kernels). Fail before touching any slice.
            if coefficient < torch.finfo(torch.float32).tiny:
                raise ValueError("Gradient clip coefficient underflows normal FP32; increase max_grad_norm")
            for grads in by_device.values():
                for grad in grads:
                    grad.mul_(coefficient)
        return {
            "global_grad_norm": global_norm,
            "clip_coefficient": coefficient,
            "clipped": coefficient < 1.0,
        }

    def load_state_dict(
        self, state_dict: dict, *, allow_muon_precision_change: bool = False,
        allow_muon_ns_steps_change: bool = False, require_initialized: bool = False,
        synchronize: bool = False,
    ) -> None:
        """Restore FP32 AdamW moments without PyTorch downcasting them to BF16.

        PyTorch 2.9 casts floating optimizer state to the parameter dtype while
        loading. A wrapper keeps the saved FP32 tensors out of that conversion;
        after the usual parameter/group mapping, we move them to the parameter
        device without changing their dtype. Restoring from an already cast
        tensor would irreversibly lose its low bits.

        A warm start may change Muon's compute precision while reusing its
        momentum. Exact resumes must keep the saved compute policy.
        Pass require_initialized=True after a successful update to require
        complete state. AdamW step counts are local to each parameter: groups
        added later and partial warm starts can have different moment ages.
        Set synchronize=True for all-rank preflight after a coordinated shard read.
        Low-precision AdamW masters must round to the already loaded local weights.
        Set allow_muon_ns_steps_change=True to adopt a different valid
        iteration count from the checkpoint instead of rejecting the mismatch.
        """
        from contextlib import nullcontext
        from nanochat.checkpoint_manager import optimizer_restore_guard

        with optimizer_restore_guard("MuonAdamW preflight") if synchronize else nullcontext():
            wrapped_state, resolved_muon_policies, preserved_params = self._prepare_restore(
                state_dict, allow_muon_precision_change, allow_muon_ns_steps_change, require_initialized,
            )
        # Give the standard loader its usual parameter/group mapping and hooks.
        # _PreservedStateTensor is deliberately neither a Tensor nor Iterable,
        # so its FP32 payload is not passed through PyTorch's dtype cast.
        super().load_state_dict({**state_dict, "state": wrapped_state})
        for current_group, use_bf16 in zip(self.param_groups, resolved_muon_policies):
            if use_bf16 is not None:
                # Explicit warm starts retain the destination compute precision.
                current_group["use_bf16"] = use_bf16
        for param in preserved_params:
            state = self.state[param]
            for key, value in state.items():
                if isinstance(value, _PreservedStateTensor):
                    state[key] = value.tensor

    def _prepare_restore(self, state_dict, allow_muon_precision_change,
                         allow_muon_ns_steps_change, require_initialized):
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError("Optimizer parameter group count does not match checkpoint")
        world_size = dist.get_world_size() if self.distributed and dist.is_available() and dist.is_initialized() else 1
        wrapped_state = dict(state_dict["state"])
        # PyTorch maps IDs with dict(zip(...)), silently overwriting duplicate
        # keys. Check every slot, including non-owner rows in Muon stacks.
        seen_ids = set()
        state_owners = set()
        for group in saved_groups:
            for offset, saved_id in enumerate(group["params"]):
                if type(saved_id) is not int or saved_id < 0:
                    raise ValueError("Invalid optimizer checkpoint parameter ID")
                if saved_id in seen_ids:
                    raise ValueError("Duplicate optimizer checkpoint parameter ID")
                seen_ids.add(saved_id)
                if group.get("kind") == "adamw" or offset == 0:
                    state_owners.add(saved_id)
        for saved_id, state in wrapped_state.items():
            if type(saved_id) is not int or saved_id not in state_owners or not isinstance(state, dict):
                raise ValueError("Invalid optimizer checkpoint state or parameter ID")
        preserved_params = []
        resolved_muon_policies = [
            group["use_bf16"] if group["kind"] == "muon" else None
            for group in self.param_groups
        ]
        for index, (current_group, saved_group) in enumerate(zip(self.param_groups, saved_groups)):
            if current_group["kind"] != saved_group.get("kind"):
                raise ValueError("Optimizer parameter group kind does not match checkpoint")
            if current_group.get("matrix", False) is not saved_group.get("matrix", False):
                raise ValueError("Optimizer matrix group role does not match checkpoint")
            if error := _coefficient_error(saved_group):
                raise ValueError(f"Invalid optimizer checkpoint group {index}: {error}")
            if current_group["kind"] == "muon":
                if "ns_steps" not in saved_group:
                    raise ValueError(f"Muon checkpoint group {index} is missing ns_steps")
                if saved_group.get("block_rows", 0) != current_group.get("block_rows", 0):
                    raise ValueError(f"Muon group {index} block_rows mismatch")
                saved_steps = saved_group["ns_steps"]
                if error := _ns_steps_error(saved_steps):
                    raise ValueError(f"Checkpoint group {index}: {error}")
                current_steps = current_group.get("ns_steps")
                if error := _ns_steps_error(current_steps):
                    raise ValueError(f"Current group {index}: {error}")
                if saved_steps != current_steps and not allow_muon_ns_steps_change:
                    raise ValueError(
                        f"Muon group {index} ns_steps mismatch: checkpoint={saved_steps}, current={current_steps}. "
                        "Pass allow_muon_ns_steps_change=True to adopt the checkpoint value."
                    )
                saved_bf16 = saved_group.get("use_bf16")
                if type(saved_bf16) is not bool:
                    raise ValueError("Missing or invalid checkpoint Muon precision policy")
                if current_group["use_bf16"] != saved_bf16 and not allow_muon_precision_change:
                    raise ValueError("Optimizer Muon precision policy does not match checkpoint")
            current_policy = current_group.get("state_dtype", "param")
            saved_policy = saved_group.get("state_dtype", "param")
            if current_policy != saved_policy:
                raise ValueError("Optimizer AdamW state dtype policy does not match checkpoint")
            if current_group.get("shard_small", False) != saved_group.get("shard_small", False):
                raise ValueError("Optimizer AdamW small-parameter sharding policy does not match checkpoint")
            current_params, saved_ids = current_group["params"], saved_group["params"]
            if len(current_params) != len(saved_ids):
                raise ValueError("Optimizer parameter group size does not match checkpoint")
            if current_params and (error := self._rate_error(saved_group, current_params[0])):
                raise ValueError(f"Optimizer checkpoint group {index} has an {error}")
            if current_group["kind"] == "muon":
                if not current_params:
                    raise ValueError("Empty Muon checkpoint group")
                rows, cols = current_params[0].shape
                if current_group.get("expert_local", False) != saved_group.get("expert_local", False):
                    raise ValueError("Expert ownership changed across optimizer restore")
                owners = 1 if current_group.get("expert_local") else world_size
                chunk = (len(current_params) + owners - 1) // owners
                buffers = wrapped_state.get(saved_ids[0], {})
                # Validate shapes before the standard loader mutates state.
                for key, expected in (
                    ("momentum_buffer", (chunk, rows, cols)),
                    ("second_momentum_buffer", (chunk, rows, 1) if rows >= cols else (chunk, 1, cols)),
                ):
                    if key in buffers and (not isinstance(buffers[key], Tensor) or buffers[key].shape != expected):
                        raise ValueError(f"Muon checkpoint has invalid {key} shape, expected {expected}")
                continue
            for param, saved_id in zip(current_params, saved_ids):
                saved_param_state = state_dict["state"].get(saved_id)
                if not saved_param_state:
                    continue
                shard_shape = self._adamw_shard_shape(param, current_group, world_size)
                expected_shape = param.shape if shard_shape is None else shard_shape
                for key in ("exp_avg", "exp_avg_sq"):
                    value = saved_param_state.get(key)
                    if not isinstance(value, Tensor) or value.shape != expected_shape:
                        raise ValueError(f"AdamW checkpoint has invalid {key} shape")
                    if saved_policy == "float32" and value.dtype != torch.float32:
                        raise ValueError(f"FP32 AdamW checkpoint requires FP32 {key}")
                low_precision = param.dtype == torch.bfloat16
                master = validate_master(saved_param_state)
                if master is not None:
                    if saved_param_state["master_dtype"] != param.dtype or not torch.isfinite(master).all():
                        raise ValueError(f"Invalid FP32 master in group {index}, parameter {saved_id}")
                    local = param.detach()
                    if shard_shape is not None:
                        local = self._adamw_collective_view(local, shard_shape, world_size)
                        local = local.narrow(0, dist.get_rank() * shard_shape[0], shard_shape[0])
                    if not torch.equal(master.to(local), local):
                        raise ValueError(f"FP32 master differs from model in group {index}, parameter {saved_id}")
                elif low_precision:
                    raise ValueError(f"Missing FP32 master in group {index}, parameter {saved_id}")
                if saved_policy == "float32" or master is not None:
                    slot = wrapped_state[saved_id] = dict(saved_param_state)
                    names = ["exp_avg", "exp_avg_sq"] if saved_policy == "float32" else []
                    if master is not None:
                        names.append("master_weight")
                    for key in names:
                        slot[key] = _PreservedStateTensor(slot[key].detach().to(param.device, copy=True))
                    preserved_params.append(param)

        # Validate supplied moments before changing live state.
        if require_initialized or state_dict["state"]:
            storages = set()
            for group_id, (group, current) in enumerate(zip(saved_groups, self.param_groups, strict=True)):
                muon = group["kind"] == "muon"
                ids = group["params"][:1] if muon else group["params"]
                for index, param in zip(ids, current["params"]):
                    if not require_initialized and index not in state_dict["state"]:
                        continue
                    state = state_dict["state"].get(index, {})
                    if not muon:
                        step = state.get("step")
                        if type(step) is not int or not 1 <= step < torch.finfo(torch.float32).max:
                            raise ValueError("Invalid or missing AdamW checkpoint step")
                    keys = (("momentum_buffer", "second_momentum_buffer") if muon
                            else ("exp_avg", "exp_avg_sq"))
                    # PyTorch casts to the destination parameter dtype except for
                    # the explicitly preserved FP32 AdamW moments. A finite
                    # checkpoint value can become Inf in the narrower dtype.
                    dtype = param.dtype if muon or group.get("state_dtype") != "float32" else torch.float32
                    for key in keys:
                        moment = state.get(key)
                        try:
                            validate_moment(moment, key, dtype)
                        except ValueError as error:
                            source = getattr(moment, "dtype", None)
                            raise ValueError(f"{error}, group {group_id}, parameter {index}, "
                                             f"{source} -> {dtype} on {param.device}") from error
                        # In-place moment updates must never write another slot.
                        # FP32-preserved moments already get independent copies.
                        if muon or group.get("state_dtype") != "float32":
                            storage = (moment.device, moment.untyped_storage().data_ptr())
                            if storage in storages or not moment.is_contiguous():
                                wrapped_state[index] = {
                                    **wrapped_state[index], key: moment.clone(memory_format=torch.contiguous_format)
                                }
                            storages.add(storage)

        return wrapped_state, resolved_muon_policies, preserved_params

    def _adamw_shard_shape(self, param: Tensor, group: dict, world_size: int) -> tuple | None:
        if world_size == 1 or not param.ndim:
            return None
        minimum = world_size if group.get("shard_small", False) else 1024
        if param.numel() < minimum or (self.sum_gradients and not param.is_contiguous()):
            return None
        if param.shape[0] % world_size == 0:
            return (param.shape[0] // world_size, *param.shape[1:])
        # A critic row or odd-sized leading axis can have evenly divisible storage.
        if self.sum_gradients and param.numel() % world_size == 0:
            return (param.numel() // world_size,)
        return None

    @staticmethod
    def _adamw_collective_view(tensor: Tensor, shard_shape: tuple, world_size: int) -> Tensor:
        return tensor.view(shard_shape[0] * world_size, *shard_shape[1:])

    def _reduction_op(self):
        return dist.ReduceOp.SUM if self.sum_gradients or dist.get_backend() == "gloo" else dist.ReduceOp.AVG

    def _reduce_adamw(self, group: dict, world_size: int) -> dict:
        """Launch async reduce ops for AdamW group. Returns info dict with per-param infos."""
        param_infos = {}
        for p in group['params']:
            grad = p.grad
            if world_size == 1:
                # Single rank: no communication, update the full param in place
                param_infos[p] = dict(future=None, grad_slice=grad, is_small=True)
                continue
            # Collectives operate in storage order, which may differ across ranks.
            grad = grad.contiguous()
            shard_shape = self._adamw_shard_shape(p, group, world_size)
            if shard_shape is None:
                # Replicated parameters need only one gradient collective.
                future = self._waitable(dist.all_reduce(grad, op=self._reduction_op(), async_op=True))
                param_infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                grad = self._adamw_collective_view(grad, shard_shape, world_size)
                grad_slice = grad.new_empty(shard_shape)
                future = self._waitable(dist.reduce_scatter_tensor(
                    grad_slice, grad, op=self._reduction_op(), async_op=True))
                param_infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False, reduce_input=grad)
        return dict(param_infos=param_infos)

    def _reduce_muon(self, group: dict, world_size: int) -> dict:
        """Launch async reduce op for Muon group. Returns info dict."""
        params = group['params']
        if world_size == 1:
            # Single rank: this rank owns all params, the stacked grads are the "chunk"
            grad_chunk = torch.stack([p.grad for p in params])
            return dict(future=None, grad_chunk=grad_chunk, stacked_grads=None, chunk_size=len(params))
        chunk_size = (len(params) + world_size - 1) // world_size
        padded_num_params = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        # Step preflight checked every grad's shape, dtype and device. Stack
        # directly into the collective input, keeping p.grad independent.
        grads = [p.grad for p in params]
        if len(params) == padded_num_params:
            stacked_grads = torch.stack(grads)
        else:
            stacked_grads = torch.empty(padded_num_params, *shape, dtype=dtype, device=device)
            torch.stack(grads, out=stacked_grads[:len(params)])
            stacked_grads[len(params):].zero_()

        # Reduce_scatter to get this rank's chunk
        grad_chunk = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        future = self._waitable(dist.reduce_scatter_tensor(
            grad_chunk, stacked_grads, op=self._reduction_op(), async_op=True))

        return dict(future=future, grad_chunk=grad_chunk, stacked_grads=stacked_grads, chunk_size=chunk_size)

    def _compute_adamw(self, group: dict, info: dict, gather_list: list, rank: int, world_size: int) -> None:
        """Compute AdamW updates after all reductions and checks, then launch gathers."""
        param_infos = info['param_infos']
        for p in group['params']:
            pinfo = param_infos[p]
            grad_slice = pinfo['grad_slice']
            state = self.state[p]

            # For small params, operate on full param; for large, operate on slice
            if pinfo['is_small']:
                p_slice = p
            else:
                full = self._adamw_collective_view(p, grad_slice.shape, world_size)
                rank_size = grad_slice.shape[0]
                p_slice = full.narrow(0, rank * rank_size, rank_size)

            # State init
            if not state:
                state['step'] = 0
                state_dtype = torch.float32 if group.get('state_dtype', 'param') == 'float32' else p_slice.dtype
                state['exp_avg'] = torch.zeros_like(p_slice, dtype=state_dtype)
                state['exp_avg_sq'] = torch.zeros_like(p_slice, dtype=state_dtype)
            # Keep the fractional update across steps. For sharded AdamW the
            # master belongs only to this rank's slice, like its moments.
            if p_slice.dtype == torch.bfloat16 and 'master_weight' not in state:
                state['master_weight'] = p_slice.detach().float()
                state['master_version'] = 1
                state['master_dtype'] = p_slice.dtype
            state['step'] += 1

            # Fill 0-D tensors and run fused kernel
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            # Avoid compiling a separate CPU graph per parameter shape.
            adam_step = adamw_step_fused
            if p_slice.device.type == "cpu":
                adam_step = getattr(adam_step, "__wrapped__", adam_step)
            weight = state.get('master_weight', p_slice)
            adam_step(
                weight, grad_slice, state['exp_avg'], state['exp_avg_sq'],
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
                norm_checked=True,
            )

            if weight is not p_slice:
                p_slice.copy_(weight)

            # Large params need all_gather
            if not pinfo['is_small']:
                future = self._waitable(dist.all_gather_into_tensor(full, p_slice, async_op=True))
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int) -> None:
        """Compute Muon updates after all reductions and checks, then launch gather."""
        params = group['params']
        chunk_size = info['chunk_size']
        grad_chunk = info['grad_chunk']
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        # How many params does this rank own?
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))

        # Get or create group-level state
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        stacked_owned = None
        if num_owned > 0:
            # Fill 0-D tensors and run fused kernel
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(self._muon_effective_lr(group["lr"], shape))
            self._muon_wd_t.fill_(group["weight_decay"])
            use_bf16 = group["use_bf16"]
            # Full and chunked FP32 must use identical reduction and fusion
            # boundaries. Distributed and expert-local updates retain the fused path.
            fp32_cuda = (device.type == "cuda" and dtype == torch.float32
                         and info["stacked_grads"] is None
                         and not group.get("expert_local"))
            if fp32_cuda:
                _staged_fp32_update(
                    grad_chunk, params, state["momentum_buffer"], state["second_momentum_buffer"],
                    self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                    group["ns_steps"], red_dim, group.get("block_rows", 0), self.muon_update_chunk or num_owned, use_bf16,
                )
                gather_list.append(dict(future=None, stacked_params=grad_chunk, params=params))
                return
            muon_step = muon_step_fused
            if device.type == "cpu":
                muon_step = getattr(muon_step, "__wrapped__", muon_step)
            # The single-rank reduction owns a private stack, independent of p.grad.
            # Stage updates there after the global norm check, preserving deferred
            # copy-back and the original momentum layout. Never split a matrix.
            limit = self.muon_update_chunk
            for start in range(0, num_owned, limit or num_owned):
                stop = min(start + limit, num_owned) if limit else num_owned
                part = slice(start, stop)
                stacked_owned = torch.stack(params[start_idx + start:start_idx + stop])
                work_grad = grad_chunk[part]
                momentum = state["momentum_buffer"][part]
                variance = state["second_momentum_buffer"][part]
                # A singleton tail can switch CUDA from batched GEMM to GEMM.
                # Keep the original batched arithmetic for the final matrix,
                # discarding the second independent lane after the update.
                pad = limit > 1 and num_owned > 1 and stop - start == 1
                if pad:
                    work_grad, stacked_owned, momentum, variance = (
                        torch.cat((t, t)) for t in (work_grad, stacked_owned, momentum, variance))
                muon_step(
                    work_grad, stacked_owned, momentum, variance,
                    self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                    group["ns_steps"], red_dim,
                    use_bf16,
                    group.get("block_rows", 0),
                )
                if pad:
                    state["momentum_buffer"][part].copy_(momentum[:1])
                    state["second_momentum_buffer"][part].copy_(variance[:1])
                    stacked_owned = stacked_owned[:1]
                if limit:
                    grad_chunk[part].copy_(stacked_owned)
                    stacked_owned = grad_chunk

        if info['stacked_grads'] is None:
            # Single rank: no gather needed, the updated stack maps directly onto the params
            gather_list.append(dict(future=None, stacked_params=stacked_owned, params=params))
            return

        # A full owner already has a contiguous stack. For a partial or empty
        # owner, the private reduced gradient is now free for padded staging.
        if num_owned == chunk_size:
            updated_params = stacked_owned
        else:
            updated_params = grad_chunk
            if num_owned:
                updated_params[:num_owned].copy_(stacked_owned)
            updated_params[num_owned:].zero_()

        # The reduction was waited before clipping. Release its references and
        # keep the separate gather input alive until _finish_gathers waits.
        info["future"] = info["grad_chunk"] = None
        stacked_params = info["stacked_grads"]
        future = self._waitable(dist.all_gather_into_tensor(stacked_params, updated_params, async_op=True))
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params,
                                gather_input=updated_params))

    def _finish_gathers(self, gather_list: list) -> None:
        """Wait for all gathers and copy Muon params back."""
        for info in gather_list:
            if info["future"] is not None:
                info["future"].wait()
            if info["params"] is not None:
                # Muon: copy from stacked buffer back to individual params
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))

    @torch.no_grad()
    def step(self, closure=None, *, pre_update=None):
        self.last_step_stats = None
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # On a single rank (no multi-rank process group), all communication is skipped
        if self.distributed and dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

        # Phase 0: reject incompatible gradients or hyperparameters on every rank.
        self._validate_step_inputs(world_size)

        # Phase 1: launch all async reduce ops
        reduce_infos: list[dict] = []
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'muon':
                if group.get("expert_local"):
                    # Reverse All-to-All summed contributions from all data ranks.
                    info = self._reduce_muon(group, 1)
                    if not self.sum_gradients:
                        info["grad_chunk"].div_(world_size)
                    reduce_infos.append(info)
                else:
                    reduce_infos.append(self._reduce_muon(group, world_size))
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 2: finish every reduction and check the actual update inputs.
        # No model parameter or optimizer state has changed at this point.
        self._wait_for_reductions(self.param_groups, reduce_infos)
        if world_size > 1 and not self.sum_gradients and dist.get_backend() == "gloo":
            for group, info in zip(self.param_groups, reduce_infos):
                if group.get("expert_local"):
                    continue
                if group["kind"] == "muon":
                    info["grad_chunk"].div_(world_size)
                else:
                    for item in info["param_infos"].values():
                        item["grad_slice"].div_(world_size)
        stats = self._check_and_clip_reduced_gradients(reduce_infos, rank, world_size)
        if pre_update is not None:
            pre_update(stats["global_grad_norm"])

        # Phase 3: compute updates and launch gathers.
        gather_list: list[dict] = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw':
                self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group['kind'] == 'muon':
                self._compute_muon(group, info, gather_list, 0 if group.get("expert_local") else rank)
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 4: wait for gathers, copy back.
        self._finish_gathers(gather_list)
        self.last_step_stats = stats
        return loss
