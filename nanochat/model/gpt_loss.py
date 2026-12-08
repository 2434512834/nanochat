"""Loss configuration and memory-aware language-model loss implementations."""

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class LossOptions:
    implementation: str = "full"
    reduction: str = "mean"
    chunk_size: int = 1024
    ignore_index: int = -1
    label_smoothing: float = 0.0
    z_loss_coeff: float = 0.0
    z_loss_clamp: float = 20.0

    def __post_init__(self):
        self.validate()

    def validate(self):
        if self.implementation not in {
            "full",
            "valid_only",
            "chunked",
            "chunked_valid_only",
            "liger_fused",
        }:
            raise ValueError(f"unsupported loss implementation: {self.implementation!r}")
        if self.reduction not in {"mean", "sum", "none"}:
            raise ValueError("loss reduction must be 'mean', 'sum', or 'none'")
        if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int):
            raise TypeError("loss chunk size must be a positive integer")
        if self.chunk_size <= 0:
            raise ValueError("loss chunk size must be a positive integer")
        if isinstance(self.ignore_index, bool) or not isinstance(self.ignore_index, int):
            raise TypeError("ignore_index must be an integer")
        for name, value in (
            ("label_smoothing", self.label_smoothing),
            ("z_loss_coeff", self.z_loss_coeff),
            ("z_loss_clamp", self.z_loss_clamp),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite float")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= float(self.label_smoothing) < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        if float(self.z_loss_coeff) < 0.0:
            raise ValueError("z_loss_coeff must be non-negative")
        if float(self.z_loss_clamp) <= 0.0:
            raise ValueError("z_loss_clamp must be positive")
        return self


def _reduce(losses, valid, reduction, weights=None):
    if weights is not None:
        if weights.shape != losses.shape:
            raise ValueError(
                f"weights must match valid loss shape {tuple(losses.shape)}, got {tuple(weights.shape)}"
            )
        losses = losses.float() * weights.to(dtype=torch.float32)
    else:
        losses = losses.float()
    if reduction == "none":
        full_loss = losses.new_zeros(valid.shape)
        full_loss[valid] = losses
        return full_loss
    if reduction == "sum":
        return losses.sum() * 0.0 if losses.numel() == 0 else losses.sum()
    total_loss = losses.sum(dtype=torch.float32)
    denominator = (
        valid.sum().to(dtype=torch.float32)
        if weights is None
        else weights.sum(dtype=torch.float32)
    )
    mean_loss = total_loss / torch.where(denominator > 0, denominator, 1.0)
    zero_loss = total_loss * 0.0
    return torch.where(denominator > 0, mean_loss, zero_loss)


def _prepare_loss_modifiers(targets, options, loss_mask=None, token_weights=None):
    valid = targets != options.ignore_index
    if loss_mask is not None:
        if not isinstance(loss_mask, torch.Tensor):
            raise TypeError("loss_mask must be a tensor or None")
        if loss_mask.shape != targets.shape:
            raise ValueError(
                f"loss_mask must match targets shape {tuple(targets.shape)}, got {tuple(loss_mask.shape)}"
            )
        if loss_mask.device != targets.device:
            raise ValueError("loss_mask and targets must be on the same device")
        if loss_mask.dtype != torch.bool:
            raise TypeError("loss_mask must have dtype torch.bool")
        valid = valid & loss_mask
    weights = None
    if token_weights is not None:
        if not isinstance(token_weights, torch.Tensor):
            raise TypeError("token_weights must be a tensor or None")
        if token_weights.shape != targets.shape:
            raise ValueError(
                "token_weights must match targets shape "
                f"{tuple(targets.shape)}, got {tuple(token_weights.shape)}"
            )
        if token_weights.device != targets.device:
            raise ValueError("token_weights and targets must be on the same device")
        if not token_weights.is_floating_point():
            token_weights = token_weights.float()
        weights_valid = (torch.isfinite(token_weights) & (token_weights >= 0)).all()
        if token_weights.device.type == "cuda":
            torch._assert_async(weights_valid, "token_weights must be finite and non-negative")
        elif not bool(weights_valid):
            raise ValueError("token_weights must be finite and non-negative")
        valid = valid & (token_weights > 0)
        weights = token_weights.reshape(-1)
    return valid, weights


def _unreduced_loss(logits, targets, options):
    if targets.dtype != torch.long:
        raise TypeError(f"targets must contain int64 class indices, got {targets.dtype}")
    if logits.ndim != 2:
        raise ValueError(f"logits must be rank-2 (tokens, vocab), got {tuple(logits.shape)}")
    if targets.ndim != 1:
        raise ValueError(f"targets must be rank-1 after flattening, got {tuple(targets.shape)}")
    if logits.size(0) != targets.numel():
        raise ValueError(
            "logits and targets token dimensions must match: "
            f"got {logits.size(0)} logits rows for {targets.numel()} targets"
        )
    if options.z_loss_coeff:
        valid = targets != options.ignore_index
        valid_logits = logits[valid]
        valid_targets = targets[valid]
        valid_losses = F.cross_entropy(
            valid_logits,
            valid_targets,
            reduction="none",
            label_smoothing=float(options.label_smoothing),
        )
        # Evaluate both CE and z-loss only on supervised rows. Besides avoiding
        # NaN * 0, this prevents an ignored row with non-finite logits from
        # leaking NaN gradients through cross-entropy internals.
        valid_z = valid_logits.float().logsumexp(dim=-1)
        valid_z_losses = _bounded_z_loss(
            valid_z, float(options.z_loss_clamp), float(options.z_loss_coeff),
        ).to(valid_losses.dtype)
        valid_losses = valid_losses + valid_z_losses
        losses = valid_losses.new_zeros(targets.shape)
        losses[valid] = valid_losses
        return losses

    losses = F.cross_entropy(
        logits,
        targets,
        ignore_index=options.ignore_index,
        reduction="none",
        label_smoothing=float(options.label_smoothing),
    )
    return losses


def _bounded_z_loss(log_z, clamp, coefficient):
    """Compute the coefficient-weighted quadratic with a linear tail."""
    limits = torch.finfo(log_z.dtype)
    if log_z.device.type != "mps" and not all(
        limits.tiny <= scale <= limits.max
        for scale in (clamp, coefficient, clamp * coefficient)
    ):
        # Unusual regularization settings can underflow the scaled clamp
        # even though the weighted loss itself is large enough to represent.
        log_z = log_z.double()
    abs_z = log_z.abs()
    bounded = abs_z.clamp_max(clamp)
    # Apply the coefficient before products with large logits, and only
    # square the bounded part to keep inactive-branch gradients finite.
    scaled = coefficient * bounded
    return scaled * bounded + 2.0 * (scaled * (abs_z - bounded))


def _chunked_loss(project, flat_hidden, flat_targets, options, training, *, valid, flat_weights):
    valid_only = options.implementation == "chunked_valid_only"
    loss_hidden = flat_hidden[valid] if valid_only else flat_hidden
    loss_targets = flat_targets[valid] if valid_only else flat_targets
    loss_valid = valid[valid] if valid_only else valid
    loss_weights = (
        None
        if flat_weights is None
        else flat_weights[valid] if valid_only else flat_weights
    )

    def project_chunk(chunk_hidden, chunk_targets):
        if not valid_only:
            chunk_hidden = chunk_hidden.masked_fill((chunk_targets == options.ignore_index)[:, None], 0)
        return _unreduced_loss(
            project(chunk_hidden, upcast=True),
            chunk_targets,
            options,
        )

    if loss_targets.numel() == 0:
        return _reduce(project_chunk(loss_hidden, loss_targets), valid, options.reduction, loss_weights)

    if options.reduction != "none":
        total_loss = flat_hidden.new_zeros((), dtype=torch.float32)
        total_count = flat_hidden.new_zeros((), dtype=torch.float32)
    else:
        losses = []
    for start in range(0, loss_targets.numel(), options.chunk_size):
        chunk_hidden = loss_hidden[start : start + options.chunk_size]
        chunk_targets = loss_targets[start : start + options.chunk_size]
        if training and torch.is_grad_enabled():
            chunk = checkpoint(
                project_chunk,
                chunk_hidden,
                chunk_targets,
                use_reentrant=False,
            )
        else:
            chunk = project_chunk(chunk_hidden, chunk_targets)
        if options.reduction == "none":
            losses.append(chunk)
        else:
            chunk_valid = loss_valid[start : start + options.chunk_size]
            valid_chunk_losses = chunk[chunk_valid]
            valid_chunk_weights = (
                None
                if loss_weights is None
                else loss_weights[start : start + options.chunk_size][chunk_valid]
            )
            if valid_chunk_weights is not None:
                valid_chunk_losses = valid_chunk_losses * valid_chunk_weights.to(
                    dtype=valid_chunk_losses.dtype
                )
            total_loss = total_loss + valid_chunk_losses.sum(dtype=torch.float32)
            total_count = total_count + (
                valid_chunk_losses.new_tensor(valid_chunk_losses.numel(), dtype=torch.float32)
                if valid_chunk_weights is None
                else valid_chunk_weights.sum().float()
            )
    if options.reduction != "none":
        if options.reduction == "sum":
            return total_loss
        return torch.where(
            total_count > 0,
            total_loss / torch.where(total_count > 0, total_count, 1.0),
            total_loss * 0.0,
        )
    token_losses = torch.cat(losses)
    valid_losses = token_losses[loss_valid]
    valid_weights = None if loss_weights is None else loss_weights[loss_valid]
    return _reduce(valid_losses, valid, "none", valid_weights)


def compute_language_model_loss(
    project,
    hidden,
    targets,
    options,
    *,
    training,
    linear_weight=None,
    linear_bias=None,
    loss_mask=None,
    token_weights=None,
    fused_preproject=None,
):
    """Compute configured CE loss using ``project`` as the vocabulary head."""
    if targets.dtype != torch.long:
        raise TypeError(f"targets must contain int64 class indices, got {targets.dtype}")
    if hidden.ndim != 3:
        raise ValueError(f"hidden must have shape (batch, tokens, channels), got {tuple(hidden.shape)}")
    if targets.shape != hidden.shape[:2]:
        raise ValueError(
            "targets must match hidden batch/token dimensions: "
            f"got targets {tuple(targets.shape)} for hidden {tuple(hidden.shape)}"
        )
    if loss_mask is not None and loss_mask.shape != targets.shape:
        raise ValueError(
            f"loss_mask must match targets shape {tuple(targets.shape)}, got {tuple(loss_mask.shape)}"
        )
    if token_weights is not None and token_weights.shape != targets.shape:
        raise ValueError(
            "token_weights must match targets shape "
            f"{tuple(targets.shape)}, got {tuple(token_weights.shape)}"
        )
    flat_targets = targets.reshape(-1)
    flat_loss_mask = None if loss_mask is None else loss_mask.reshape(-1)
    flat_token_weights = None if token_weights is None else token_weights.reshape(-1)
    valid, flat_weights = _prepare_loss_modifiers(
        flat_targets,
        options,
        loss_mask=flat_loss_mask,
        token_weights=flat_token_weights,
    )

    if options.implementation == "liger_fused":
        # Liger 0.8.0 computes a single LM-head weight gradient in forward.
        # Its unreduced backward cannot apply distinct upstream token weights
        # to that aggregate. Use native chunked CE whenever that is required.
        if flat_weights is not None or options.reduction == "none":
            options = replace(options, implementation="chunked_valid_only")
        else:
            return _liger_fused_linear_cross_entropy(
                hidden, targets, options, valid,
                linear_weight=linear_weight,
                linear_bias=linear_bias,
                preproject=fused_preproject,
            )

    if flat_loss_mask is not None or flat_weights is not None:
        flat_targets = flat_targets.masked_fill(~valid, options.ignore_index)

    flat_hidden = hidden.reshape(-1, hidden.size(-1))
    if options.implementation in {"chunked", "chunked_valid_only"}:
        return _chunked_loss(
            project,
            flat_hidden,
            flat_targets,
            options,
            training,
            valid=valid,
            flat_weights=flat_weights,
        )

    if options.implementation == "valid_only":
        logits = project(flat_hidden[valid], upcast=True)
        losses = _unreduced_loss(logits, flat_targets[valid], options)
    else:
        # CE masking alone does not stop zero gradients from multiplying
        # NaN/Inf activations in the LM-head weight gradient.
        logits = project(flat_hidden.masked_fill(~valid[:, None], 0), upcast=True)
        all_losses = _unreduced_loss(logits, flat_targets, options)
        if flat_weights is None and not options.z_loss_coeff:
            # Cross-entropy has already zeroed ignored rows. Reduce directly
            # without compacting valid rows or scattering the result back.
            if options.reduction == "none":
                return all_losses.float()
            return _reduce(all_losses, valid, options.reduction)
        losses = all_losses[valid]
    valid_weights = None if flat_weights is None else flat_weights[valid]
    return _reduce(losses, valid, options.reduction, valid_weights)


def _liger_fused_linear_cross_entropy(
    hidden,
    targets,
    options,
    valid,
    *,
    linear_weight=None,
    linear_bias=None,
    preproject=None,
):
    if float(options.label_smoothing) != 0.0 or float(options.z_loss_coeff) != 0.0:
        raise ValueError("liger_fused does not support label_smoothing or z_loss_coeff")
    if linear_weight is None:
        raise ValueError("liger_fused requires the LM-head weight")
    if linear_bias is not None:
        raise ValueError("liger_fused currently requires lm_head_bias=False")
    flat_hidden = hidden.reshape(-1, hidden.size(-1))
    flat_targets = targets.reshape(-1)
    loss_hidden = flat_hidden[valid]
    loss_targets = flat_targets[valid]
    if preproject is not None:
        loss_hidden = preproject(loss_hidden)
    loss_weight = (
        linear_weight
        if linear_weight.dtype == loss_hidden.dtype
        else linear_weight.to(dtype=loss_hidden.dtype)
    )
    if loss_targets.numel() == 0:
        # Keep zero gradients connected to both the hidden states and LM head.
        empty = F.linear(loss_hidden, loss_weight).float().sum(dim=-1)
        return _reduce(empty, valid, options.reduction)
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    except ImportError as exc:
        raise ImportError(
            "loss_impl='liger_fused' requires the optional package 'liger-kernel'"
        ) from exc
    loss_fn = LigerFusedLinearCrossEntropyLoss(
        ignore_index=options.ignore_index,
        reduction=options.reduction,
    )
    # liger-kernel==0.8.0 defines forward(lin_weight, _input, target, bias=None).
    # Do not retry on a broad TypeError: a TypeError raised inside the Triton
    # implementation is a real kernel failure and must remain visible.
    loss = loss_fn(loss_weight, loss_hidden, loss_targets)
    if loss.ndim != 0:
        raise RuntimeError("Liger fused CE did not return a scalar for the requested reduction")
    return loss.float()
