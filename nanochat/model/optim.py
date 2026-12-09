"""
A nice and efficient mixed AdamW/Muon Combined Optimizer.
Usually the embeddings and scalars go into AdamW, and the matrix parameters go into Muon.
The same class handles both single GPU and distributed training: when there is no
multi-rank process group, the communication ops are simply skipped and every rank
(i.e. the only rank) owns all of the parameters.

Adapted from: https://github.com/KellerJordan/modded-nanogpt
Further contributions from @karpathy and @chrisjmccormick.
"""

import torch
import torch.distributed as dist
from torch import Tensor

from nanochat.common import COMPUTE_DTYPE
from nanochat.runtime.training_runtime import require_consistent_gradients

# -----------------------------------------------------------------------------
"""
Good old AdamW optimizer, fused kernel.
https://arxiv.org/abs/1711.05101
"""


def adamw_step_fused(
    p: Tensor,  # (32768, 768) - parameter tensor
    grad: Tensor,  # (32768, 768) - gradient, same shape as p
    exp_avg: Tensor,  # (32768, 768) - first moment, same shape as p
    exp_avg_sq: Tensor,  # (32768, 768) - second moment, same shape as p
    step_t: Tensor,  # () - 0-D CPU tensor, step count
    lr_t: Tensor,  # () - 0-D CPU tensor, learning rate
    beta1_t: Tensor,  # () - 0-D CPU tensor, beta1
    beta2_t: Tensor,  # () - 0-D CPU tensor, beta2
    eps_t: Tensor,  # () - 0-D CPU tensor, epsilon
    wd_t: Tensor,  # () - 0-D CPU tensor, weight decay
) -> None:
    """
    Fused AdamW step: weight_decay -> momentum_update -> bias_correction -> param_update
    All in one compiled graph to eliminate Python overhead between ops.
    The 0-D CPU tensors avoid recompilation when hyperparameter values change.
    """
    # Token embeddings may be stored in bf16, so do the math in fp32 and
    # cast back at the end. MPS errors on mixed-dtype ops (CUDA promotes them), and
    # scalar arithmetic like 1 - beta2 loses all precision in bf16. compile fuses the casts.
    p32 = p.float()
    exp_avg32 = exp_avg.float()
    exp_avg_sq32 = exp_avg_sq.float()
    grad32 = grad.float()
    # Weight decay (decoupled, applied before the update)
    p32.mul_(1 - lr_t * wd_t)
    # Form the weighted contributions before squaring or adding them.
    # Subtracting two large, opposite-sign values can overflow inside lerp.
    exp_avg32.mul_(beta1_t).add_(grad32 * (1 - beta1_t))
    scaled_grad = grad32 * (1 - beta2_t).sqrt()
    exp_avg_sq32.mul_(beta2_t).addcmul_(scaled_grad, scaled_grad)
    # Bias corrections
    bias1 = 1 - beta1_t**step_t
    bias2 = 1 - beta2_t**step_t
    # Compute update and apply
    denom = exp_avg_sq32.sqrt() / bias2.sqrt() + eps_t
    step_size = lr_t / bias1
    p32.add_(exp_avg32 / denom, alpha=-step_size)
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

Optional NorMuon variance reduction: per-neuron/column adaptive learning rate that normalizes
update scales after orthogonalization (Muon's output has non-uniform scales across neurons).
https://arxiv.org/pdf/2510.05491

All extensions below are independently opt-in; baseline Muon does not stack them:
1) MuonEq row equilibration: rescale each row to the mean row norm so the spectrum
entering orthogonalization is better conditioned (https://arxiv.org/abs/2603.28254)
2) global Frobenius renormalization: snap the norm to sqrt(min(m, n)). This is
not labeled Muon+ because that published method uses different row/column scaling.

Some of the changes in nanochat implementation:
- Uses a simpler, more general approach to parameter grouping and stacking
- Uses a single fused kernel with static branches for opted-in extensions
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


def muon_step_fused(
    stacked_grads: Tensor,  # (12, 768, 3072) - stacked gradients
    stacked_params: Tensor,  # (12, 768, 3072) - stacked parameters
    momentum_buffer: Tensor,  # (12, 768, 3072) - first moment buffer
    second_momentum_buffer: Tensor,  # factored second moment, or empty when the extension is disabled
    momentum_t: Tensor,  # () - 0-D CPU tensor, momentum coefficient
    lr_t: Tensor,  # () - 0-D CPU tensor, learning rate
    wd_t: Tensor,  # () - 0-D CPU tensor, weight decay
    beta2_t: Tensor,  # () - 0-D CPU tensor, beta2 for second moment
    ns_steps: int,  # 5 - number of Newton-Schulz/Polar Express iterations
    red_dim: int,  # -1 or -2 - reduction dimension for variance
    use_polar_express: bool,
    use_equilibration: bool,
    use_frobenius_norm: bool,
    use_variance_reduction: bool,
    use_cautious_decay: bool,
) -> None:
    """
    Fused Muon step with independently selected orthogonalization and extensions.
    All in one compiled graph to eliminate Python overhead between ops.
    Some of the constants are 0-D CPU tensors to avoid recompilation when values change.
    """

    # Nesterov momentum
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.mul_(momentum).add_(stacked_grads * (1 - momentum))
    g = stacked_grads.mul_(1 - momentum).add_(momentum_buffer * momentum)

    # Bound the norm's squared intermediates before any low-precision cast.
    # Scaling the additive epsilon by the same factor preserves the formula.
    scale = g.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1)
    scaled = g / scale
    X = scaled.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else scaled
    epsilon = (1e-6 / scale).to(X.dtype)

    if use_equilibration:
        # Experimental MuonEq-style row equilibration.
        target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
        row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(
            (1e-6 / scale.float()).clamp_min(torch.finfo(torch.float32).tiny)
        )
        # Normalize the row before applying the target norm. The combined
        # factor can overflow when an otherwise valid matrix has a zero row.
        X = ((X / row_norm) * target).to(X.dtype)

    # Orthogonalize the update. Baseline Muon uses the stable quintic
    # Newton--Schulz iteration; Polar Express is an explicit acceleration trial.
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + epsilon)
    coeffs = (
        polar_express_coeffs[:ns_steps]
        if use_polar_express
        else [(3.4445, -4.7750, 2.0315)] * ns_steps
    )
    if g.size(-2) > g.size(-1):  # Tall matrix
        for a, b, c in coeffs:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:  # Wide matrix (original math)
        for a, b, c in coeffs:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    # Cast back to the param dtype (MPS errors on the mixed-dtype ops below when X is bf16)
    g = X.to(stacked_params.dtype)

    if use_frobenius_norm:
        # Experimental global Frobenius normalization. Do not call this
        # "Muon+": published Muon+ uses different row/column scaling.
        target_norm = min(g.size(-2), g.size(-1)) ** 0.5
        current_norm = g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        g = g * (target_norm / current_norm).to(g.dtype)

    if use_variance_reduction:
        beta2 = beta2_t.to(g.dtype)
        v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
        red_dim_size = g.size(red_dim)
        v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
        v_norm = v_norm_sq.sqrt()
        second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
        step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
        scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
        v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
        final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
        g = g * final_scale.to(g.dtype)

    # Standard decoupled decay is the baseline. Cautious masked decay remains
    # available only as an explicit research extension.
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    if use_cautious_decay:
        mask = (g * stacked_params) >= 0
        stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)
    else:
        stacked_params.mul_(1 - lr * wd)
        stacked_params.sub_(lr * g)


# -----------------------------------------------------------------------------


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

    Design Goals:
    - Overlap communication with computation (async ops)
    - Minimize memory by sharding optimizer states across ranks (ZeRO-2 style)
    - Batch small tensors into single comm ops where possible

    Communication Pattern (3-phase async):
    We use a 3-phase structure to maximize overlap between communication and compute:

        Phase 1: Launch all async reduce ops
            - Kick off all reduce_scatter/all_reduce operations
            - Don't wait - let them run in background while we continue

        Phase 2: Wait for reduces, compute updates, launch gathers
            - For each group: wait for its reduce, compute the update, launch gather
            - By processing groups in order, earlier gathers run while later computes happen

        Phase 3: Wait for gathers, copy back
            - Wait for all gathers to complete
            - Copy updated params back to original tensors (Muon only)

    AdamW Communication (ZeRO-2 style):
    - Small params (<1024 elements): all_reduce gradients, update full param on each rank.
      Optimizer state is replicated but these params are tiny (scalars, biases).
    - Large params: reduce_scatter gradients so each rank gets 1/N of the grad, update
      only that slice, then all_gather the updated slices. Optimizer state (exp_avg,
      exp_avg_sq) is sharded - each rank only stores state for its slice.
      Requires param.shape[0] divisible by world_size.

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
            - For AdamW groups: 'lr', 'betas', 'eps', 'weight_decay'
            - For Muon groups: 'lr', 'momentum', 'ns_steps', 'beta2', 'weight_decay'
    """

    def __init__(self, param_groups: list[dict], *, compile_step: bool = True):
        if not isinstance(compile_step, bool):
            raise TypeError("compile_step must be a bool")
        super().__init__(param_groups, defaults={})
        self.compile_step = compile_step
        if compile_step:
            self._adamw_step = torch.compile(adamw_step_fused, dynamic=False, fullgraph=True)
            self._muon_step = torch.compile(muon_step_fused, dynamic=False, fullgraph=True)
        else:
            # Do not even construct a torch.compile wrapper on the eager path:
            # --no-compile must cover both model and optimizer update kernels.
            self._adamw_step = adamw_step_fused
            self._muon_step = muon_step_fused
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

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore optimizer state while keeping AdamW moments in fp32."""
        super().load_state_dict(state_dict)
        # PyTorch's restore may round saved FP32 moments to the parameter dtype.
        # Read the original saved values before that rounding can affect resume.
        for group, saved_group in zip(self.param_groups, state_dict["param_groups"], strict=True):
            if group.get("kind") != "adamw":
                continue
            for p, saved_id in zip(group["params"], saved_group["params"], strict=True):
                state = self.state.get(p)
                if not state:
                    continue
                saved_state = state_dict["state"].get(saved_id, {})
                for key in ("exp_avg", "exp_avg_sq"):
                    value = state.get(key)
                    if isinstance(value, Tensor) and value.dtype != torch.float32:
                        state[key] = saved_state[key].to(device=p.device, dtype=torch.float32, copy=True)

    def _reduce_adamw(
        self,
        group: dict,
        rank: int,
        world_size: int,
        gradients_are_synchronized: bool,
    ) -> dict:
        """Prepare AdamW gradient shards, reducing only when the caller has not already done so."""
        param_infos = {}
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            if world_size == 1:
                # Single rank: no communication, update the full param in place
                param_infos[p] = dict(future=None, grad_slice=grad, is_small=True)
            elif p.numel() < 1024:
                # Small params: all_reduce (no scatter/gather needed)
                future = (
                    None
                    if gradients_are_synchronized
                    else dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                )
                param_infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                # Large params: reduce_scatter
                if grad.shape[0] % world_size:
                    raise ValueError(
                        "AdamW reduce_scatter requires gradient shape[0] "
                        f"({grad.shape[0]}) divisible by world_size ({world_size})"
                    )
                rank_size = grad.shape[0] // world_size
                if gradients_are_synchronized:
                    grad_slice = grad[rank * rank_size : (rank + 1) * rank_size]
                    future = None
                else:
                    grad_slice = torch.empty_like(grad[:rank_size])
                    future = dist.reduce_scatter_tensor(
                        grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True
                    ).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=param_infos)

    def _reduce_muon(
        self,
        group: dict,
        rank: int,
        world_size: int,
        gradients_are_synchronized: bool,
    ) -> dict:
        """Prepare a fixed-layout Muon chunk, reducing only unsynchronized gradients."""
        params = group["params"]
        if not params:
            return dict(skip=True)

        # Parameter indices, ownership, and optimizer-state slots must not depend
        # on which gradients happen to be present on this step. Compacting the
        # active parameters would silently attach momentum from one parameter to
        # another as the active set changes.
        chunk_size = (len(params) + world_size - 1) // world_size
        padded_num_params = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))
        active_slots = [
            slot for slot in range(num_owned) if params[start_idx + slot].grad is not None
        ]

        if world_size == 1:
            # Keep the full group layout even though only active slots will be
            # passed through the update kernel.
            if len(active_slots) == chunk_size:
                grad_chunk = torch.stack([param.grad for param in params])
            else:
                grad_chunk = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
                for slot in active_slots:
                    grad_chunk[slot].copy_(params[slot].grad)
            return dict(
                future=None,
                grad_chunk=grad_chunk,
                stacked_grads=None,
                chunk_size=chunk_size,
                active_slots=active_slots,
            )

        stacked_grads = torch.empty(padded_num_params, *shape, dtype=dtype, device=device)
        grad_chunk = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if gradients_are_synchronized:
            # Gradients have already been averaged for global-norm clipping. Select the
            # shard owned by this rank and reserve stacked_grads for the parameter gather.
            if active_slots and len(active_slots) == num_owned:
                torch.stack(
                    [params[start_idx + slot].grad for slot in active_slots],
                    out=grad_chunk[:num_owned],
                )
            else:
                for slot in active_slots:
                    grad_chunk[slot].copy_(params[start_idx + slot].grad)
            future = None
        else:
            # A missing gradient contributes zero to the reduction but remains in
            # its fixed parameter slot. Gradient presence is expected to agree
            # across ranks, just like the surrounding collective call sequence.
            if all(param.grad is not None for param in params):
                torch.stack([param.grad for param in params], out=stacked_grads[: len(params)])
                if len(params) < padded_num_params:
                    stacked_grads[len(params) :].zero_()
            else:
                stacked_grads.zero_()
                for param_idx, param in enumerate(params):
                    if param.grad is not None:
                        stacked_grads[param_idx].copy_(param.grad)
            future = dist.reduce_scatter_tensor(
                grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True
            ).get_future()

        return dict(
            future=future,
            grad_chunk=grad_chunk,
            stacked_grads=stacked_grads,
            chunk_size=chunk_size,
            active_slots=active_slots,
        )

    def _compute_adamw(
        self, group: dict, info: dict, gather_list: list, rank: int, world_size: int
    ) -> None:
        """Wait for reduce, compute AdamW updates, launch gathers for large params."""
        param_infos = info["param_infos"]
        for p in group["params"]:
            if p not in param_infos:
                continue
            pinfo = param_infos[p]
            if pinfo["future"] is not None:
                pinfo["future"].wait()
            grad_slice = pinfo["grad_slice"]
            state = self.state[p]

            # For small params, operate on full param; for large, operate on slice
            if pinfo["is_small"]:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size : (rank + 1) * rank_size]

            # State init
            if not state:
                state["step"] = 0
                # Low-precision parameters still need fp32 master moments. The
                # fused kernel already performs its update math in fp32.
                state["exp_avg"] = torch.zeros_like(p_slice, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p_slice, dtype=torch.float32)
            state["step"] += 1

            # Fill 0-D tensors and run fused kernel
            self._adamw_step_t.fill_(state["step"])
            self._adamw_lr_t.fill_(group["lr"])
            self._adamw_beta1_t.fill_(group["betas"][0])
            self._adamw_beta2_t.fill_(group["betas"][1])
            self._adamw_eps_t.fill_(group["eps"])
            self._adamw_wd_t.fill_(group["weight_decay"])
            self._adamw_step(
                p_slice,
                grad_slice,
                state["exp_avg"],
                state["exp_avg_sq"],
                self._adamw_step_t,
                self._adamw_lr_t,
                self._adamw_beta1_t,
                self._adamw_beta2_t,
                self._adamw_eps_t,
                self._adamw_wd_t,
            )

            # Large params need all_gather
            if not pinfo["is_small"]:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int) -> None:
        """Wait for reduce, compute Muon updates, launch gather."""
        if info.get("skip", False):
            return
        if info["future"] is not None:
            info["future"].wait()
        params = group["params"]
        chunk_size = info["chunk_size"]
        grad_chunk = info["grad_chunk"]
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        # How many params does this rank own?
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))
        owned_params = [params[start_idx + i] for i in range(num_owned)]
        active_slots = info["active_slots"]

        use_variance_reduction = bool(group.get("use_variance_reduction", False))
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        stacked_active = None
        active_index = None
        active_params = [owned_params[slot] for slot in active_slots]
        if active_slots:
            # Group-level state has a deterministic host and fixed local slots.
            # This preserves the legacy state-dict layout when every parameter
            # has a gradient while making intermittent grad=None steps safe.
            misplaced_state = [
                param_idx
                for param_idx, param in enumerate(params[1:], start=1)
                if any(
                    key in self.state.get(param, {})
                    for key in ("momentum_buffer", "second_momentum_buffer")
                )
            ]
            if misplaced_state:
                raise RuntimeError(
                    "Muon state was loaded from a compacted partial-gradient layout "
                    f"on non-host parameter indices {misplaced_state}; the original slot "
                    "mapping is ambiguous, so restart without that optimizer state"
                )
            state = self.state[params[0]]
            momentum_shape = (chunk_size, *shape)
            momentum_buffer = state.get("momentum_buffer")
            if momentum_buffer is None:
                momentum_buffer = torch.zeros(momentum_shape, dtype=dtype, device=device)
                state["momentum_buffer"] = momentum_buffer
            elif tuple(momentum_buffer.shape) != momentum_shape:
                raise RuntimeError(
                    "Muon momentum state is incompatible with the fixed parameter layout: "
                    f"expected {momentum_shape}, got {tuple(momentum_buffer.shape)}"
                )

            second_momentum_buffer = state.get("second_momentum_buffer")
            if use_variance_reduction:
                second_shape = (
                    (chunk_size, shape[-2], 1)
                    if shape[-2] >= shape[-1]
                    else (chunk_size, 1, shape[-1])
                )
                if second_momentum_buffer is None:
                    second_momentum_buffer = torch.zeros(second_shape, dtype=dtype, device=device)
                    state["second_momentum_buffer"] = second_momentum_buffer
                elif tuple(second_momentum_buffer.shape) != second_shape:
                    raise RuntimeError(
                        "Muon second-moment state is incompatible with the fixed parameter layout: "
                        f"expected {second_shape}, got {tuple(second_momentum_buffer.shape)}"
                    )

            stacked_active = torch.stack(active_params)
            if len(active_slots) == num_owned:
                # Preserve the zero-copy all-grad fast path used by ordinary training.
                active_grads = grad_chunk[:num_owned]
                active_momentum = momentum_buffer[:num_owned]
                if second_momentum_buffer is None:
                    active_second_momentum = torch.empty(0, dtype=dtype, device=device)
                else:
                    active_second_momentum = second_momentum_buffer[:num_owned]
            else:
                active_index = torch.tensor(active_slots, dtype=torch.long, device=device)
                active_grads = grad_chunk.index_select(0, active_index)
                active_momentum = momentum_buffer.index_select(0, active_index)
                if second_momentum_buffer is None:
                    active_second_momentum = torch.empty(0, dtype=dtype, device=device)
                else:
                    active_second_momentum = second_momentum_buffer.index_select(0, active_index)

            # Fill 0-D tensors and run fused kernel
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            self._muon_step(
                active_grads,
                stacked_active,
                active_momentum,
                active_second_momentum,
                self._muon_momentum_t,
                self._muon_lr_t,
                self._muon_wd_t,
                self._muon_beta2_t,
                group["ns_steps"],
                red_dim,
                bool(group.get("use_polar_express", False)),
                bool(group.get("use_equilibration", False)),
                bool(group.get("use_frobenius_norm", False)),
                use_variance_reduction,
                bool(group.get("use_cautious_decay", False)),
            )
            if active_index is not None:
                momentum_buffer.index_copy_(0, active_index, active_momentum)
                if use_variance_reduction:
                    assert second_momentum_buffer is not None
                    second_momentum_buffer.index_copy_(0, active_index, active_second_momentum)

        if info["stacked_grads"] is None:
            # Single rank: copy only parameters that were actually updated.
            if stacked_active is not None:
                gather_list.append(
                    dict(
                        future=None,
                        stacked_params=stacked_active,
                        params=active_params,
                    )
                )
            return

        # Build the input buffer for all_gather
        updated_params = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        if num_owned > 0:
            if stacked_active is not None and active_index is None:
                updated_params[:num_owned].copy_(stacked_active)
            else:
                updated_params[:num_owned].copy_(torch.stack(owned_params))
            if stacked_active is not None and active_index is not None:
                updated_params.index_copy_(0, active_index, stacked_active)
        if num_owned < chunk_size:
            updated_params[num_owned:].zero_()

        # Reuse stacked_grads buffer for all_gather output
        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(
            stacked_params, updated_params, async_op=True
        ).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    def _finish_gathers(self, gather_list: list) -> None:
        """Wait for all gathers and copy Muon params back."""
        for info in gather_list:
            if info["future"] is not None:
                info["future"].wait()
            if info["params"] is not None and info["stacked_params"] is not None:
                # Muon: copy from stacked buffer back to individual params
                torch._foreach_copy_(
                    info["params"], list(info["stacked_params"][: len(info["params"])].unbind(0))
                )

    @torch.no_grad()
    def step(self, *, gradients_are_synchronized: bool = False):
        """
        Apply one optimizer step.

        Set ``gradients_are_synchronized`` only when every rank already holds the
        same averaged gradients (for example, after synchronization for global
        gradient clipping). This prevents a second all-reduce/reduce-scatter.
        """
        # On a single rank (no multi-rank process group), all communication is skipped
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

        if world_size > 1:
            parameters = [parameter for group in self.param_groups for parameter in group["params"]]
            if parameters:
                require_consistent_gradients(
                    [p.grad for p in parameters], device=parameters[0].device, world_size=world_size,
                )

        # Phase 1: launch all async reduce ops
        reduce_infos: list[dict] = []
        for group in self.param_groups:
            if group["kind"] == "adamw":
                reduce_infos.append(
                    self._reduce_adamw(group, rank, world_size, gradients_are_synchronized)
                )
            elif group["kind"] == "muon":
                reduce_infos.append(
                    self._reduce_muon(group, rank, world_size, gradients_are_synchronized)
                )
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 2: wait for reduces, compute updates, launch gathers
        gather_list: list[dict] = []
        for group, info in zip(self.param_groups, reduce_infos, strict=False):
            if group["kind"] == "adamw":
                self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group["kind"] == "muon":
                self._compute_muon(group, info, gather_list, rank)
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 3: wait for gathers, copy back
        self._finish_gathers(gather_list)
