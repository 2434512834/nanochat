"""Small, testable helpers for KL-regularized on-policy objectives."""

import math

import torch

from nanochat.protocol.chatml import DIRECT_ASSISTANT_PREFILL_CONTRACT

RL_GENERATION_SAMPLING_SCHEMA = "nanochat.rl_generation_sampling.v3"


def validate_reward_model_weight(reward_source, reward_model_weight):
    """Validate that every declared RM reward source has a non-zero contribution."""
    if reward_source not in {"verifier", "reward_model", "hybrid"}:
        raise ValueError("reward_source is unsupported")
    if (
        isinstance(reward_model_weight, bool)
        or not isinstance(reward_model_weight, (int, float))
        or not math.isfinite(float(reward_model_weight))
        or float(reward_model_weight) < 0.0
    ):
        raise ValueError("reward_model_weight must be finite and non-negative")
    reward_model_weight = float(reward_model_weight)
    if reward_source in {"reward_model", "hybrid"} and reward_model_weight <= 0.0:
        raise ValueError(
            "reward_model_weight must be positive when reward_source uses a reward model"
        )
    return reward_model_weight


def build_rl_generation_sampling_contract(
    *,
    phase,
    temperature,
    top_k,
    num_samples,
    device_batch_size,
    max_new_tokens,
    include_terminal_tokens,
    seed_identity,
):
    """Return the immutable generation contract for RL rollout or evaluation."""
    if phase not in {"train", "eval"}:
        raise ValueError("phase must be 'train' or 'eval'")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) < 0.0
    ):
        raise ValueError("temperature must be finite and non-negative")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    for name, value in (
        ("num_samples", num_samples),
        ("device_batch_size", device_batch_size),
        ("max_new_tokens", max_new_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(include_terminal_tokens, bool):
        raise TypeError("include_terminal_tokens must be boolean")
    if not isinstance(seed_identity, str) or not seed_identity:
        raise ValueError("seed_identity must be non-empty text")
    return {
        "schema": RL_GENERATION_SAMPLING_SCHEMA,
        "prompt_template": DIRECT_ASSISTANT_PREFILL_CONTRACT,
        "phase": phase,
        "temperature": float(temperature),
        "top_k": int(top_k),
        "num_samples": int(num_samples),
        "device_batch_size": int(device_batch_size),
        "max_new_tokens": int(max_new_tokens),
        "include_terminal_tokens": include_terminal_tokens,
        "seed_identity": seed_identity,
    }


def update_best_pass1_state(
    score,
    completed_updates,
    *,
    best_score=None,
    best_step=None,
):
    """Return the deterministic held-out pass@1 selection state.

    Step zero is a real candidate: it is the source-policy baseline evaluated
    before the first optimizer update. Keeping that candidate prevents a worse
    first update from being published as the best policy merely because no
    post-update checkpoint existed yet.
    """
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(float(score))
        or not 0.0 <= float(score) <= 1.0
    ):
        raise ValueError("score must be finite and in [0, 1]")
    if (
        isinstance(completed_updates, bool)
        or not isinstance(completed_updates, int)
        or completed_updates < 0
    ):
        raise ValueError("completed_updates must be a non-negative integer")
    if (best_score is None) != (best_step is None):
        raise ValueError("best_score and best_step must both be set or both be null")
    if best_score is not None:
        if (
            isinstance(best_score, bool)
            or not isinstance(best_score, (int, float))
            or not math.isfinite(float(best_score))
            or not 0.0 <= float(best_score) <= 1.0
        ):
            raise ValueError("best_score must be finite and in [0, 1]")
        if (
            isinstance(best_step, bool)
            or not isinstance(best_step, int)
            or best_step < 0
            or best_step > completed_updates
        ):
            raise ValueError(
                "best_step must be a non-negative integer no greater than completed_updates"
            )
        if float(score) <= float(best_score):
            return float(best_score), best_step, False
    return float(score), completed_updates, True


def add_process_token_credits(advantages, process_token_credits):
    if process_token_credits is None:
        return advantages
    return advantages.unsqueeze(-1) + process_token_credits


def _policy_advantage_columns(advantages, token_shape):
    if advantages.shape == token_shape[:1]:
        return advantages.unsqueeze(-1)
    if advantages.shape == token_shape:
        return advantages
    raise ValueError("advantages must have shape (batch,) or (batch, time)")


def has_effective_policy_signal(advantages, valid_mask):
    """Return whether a rollout slice can contribute policy-gradient signal.

    A sequence with no valid response token cannot contribute to the objective,
    even if its advantage is non-zero.  Exact zero is intentional here: equal
    rewards with no KL term produce exactly zero centered advantages, while a
    non-zero KL adjustment must still be allowed to train.
    """
    if valid_mask.ndim != 2:
        raise ValueError("valid_mask must have shape (batch, time)")
    if valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must be boolean")
    columns = _policy_advantage_columns(advantages, valid_mask.shape)
    return bool(torch.any((columns != 0) & valid_mask).item())


def kl_regularized_advantages(advantages, logp, reference_logp, valid_mask, kl_coef):
    """Apply sampled policy/reference log-ratio as a reward penalty.

    The log-ratio is detached and folded into the policy-gradient advantage.
    This produces the score-function gradient for a KL-regularized objective.
    Directly adding ``logp - reference_logp`` to the loss does not: the
    reference term is constant and the expected gradient of sampled ``logp``
    alone is zero.
    """
    if advantages.ndim != 1:
        raise ValueError("advantages must be a 1D tensor")
    if logp.shape != reference_logp.shape or logp.shape != valid_mask.shape:
        raise ValueError("logp, reference_logp, and valid_mask must have matching shapes")
    if logp.ndim != 2 or logp.shape[0] != advantages.shape[0]:
        raise ValueError("logp must have shape (batch, time) matching advantages")
    if kl_coef < 0:
        raise ValueError("kl_coef must be non-negative")
    if valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must be boolean")

    log_ratio = (logp.detach() - reference_logp.detach()).masked_fill(~valid_mask, 0)
    valid_per_sequence = valid_mask.sum(dim=-1)
    sequence_log_ratio = log_ratio.sum(dim=-1) / valid_per_sequence.clamp(min=1)
    regularized = advantages - kl_coef * sequence_log_ratio
    sampled_token_log_ratio = log_ratio.sum() / valid_per_sequence.sum().clamp(min=1)
    return regularized, sampled_token_log_ratio


def token_level_approximate_kl(logp, reference_logp, valid_mask):
    """Return a non-negative per-token estimate of ``KL(policy || reference)``.

    The sampled log-ratio used in the policy reward is legitimately signed.
    Diagnostics and adaptive controllers instead use the non-negative ``k3``
    estimator ``exp(-log_ratio) - 1 + log_ratio``.
    """
    if logp.shape != reference_logp.shape or logp.shape != valid_mask.shape:
        raise ValueError("logp, reference_logp, and valid_mask must have matching shapes")
    if logp.ndim != 2:
        raise ValueError("logp must have shape (batch, time)")
    if valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must be boolean")
    log_ratio = (logp.detach().float() - reference_logp.detach().float()).masked_fill(~valid_mask, 0)
    per_token = torch.expm1(-log_ratio) + log_ratio
    # Roundoff near equality can produce tiny negative values even though the
    # estimator is mathematically non-negative.
    per_token = per_token.clamp_min(0.0)
    return per_token.sum() / valid_mask.sum().clamp(min=1)


def token_level_policy_gradient_sum(logp, advantages, valid_mask):
    """Return the unnormalized token-level policy objective and token count.

    Keeping the numerator unnormalized lets callers split a rollout group into
    arbitrary micro-batches, accumulate gradients, and divide exactly once by
    the global number of sampled response tokens. Averaging each micro-batch
    separately would overweight short or final partial batches.
    """
    if logp.ndim != 2:
        raise ValueError("logp must have shape (batch, time)")
    if valid_mask.shape != logp.shape:
        raise ValueError("valid_mask must match logp shape")
    if valid_mask.dtype != torch.bool:
        raise TypeError("valid_mask must be boolean")
    invalid = ~valid_mask
    safe_logp = logp.masked_fill(invalid, 0)
    safe_advantages = _policy_advantage_columns(advantages, logp.shape).masked_fill(invalid, 0)
    objective_sum = (safe_logp * safe_advantages).sum()
    return objective_sum, valid_mask.sum()


def normalize_group_advantages(rewards, *, mode="center"):
    """Return group-relative advantages for samples from one prompt."""
    if rewards.ndim != 1:
        raise ValueError("rewards must be a 1D tensor")
    if rewards.numel() < 1:
        raise ValueError("rewards must be non-empty")
    if mode not in {"center", "zscore"}:
        raise ValueError("advantage normalization mode must be center or zscore")
    advantages = rewards - rewards.mean()
    if mode == "zscore":
        scale = rewards.std(unbiased=False).clamp(min=1e-6)
        advantages = advantages / scale
    return advantages


def normalize_rewards(rewards, *, mode="none", eps=1e-6):
    """Normalize scalar rewards inside one sampled prompt group."""
    if rewards.ndim != 1:
        raise ValueError("rewards must be a 1D tensor")
    if rewards.numel() < 1:
        raise ValueError("rewards must be non-empty")
    if mode not in {"none", "center", "zscore"}:
        raise ValueError("reward normalization mode must be none, center or zscore")
    if eps <= 0:
        raise ValueError("eps must be positive")
    normalized = rewards
    if mode in {"center", "zscore"}:
        normalized = normalized - normalized.mean()
    if mode == "zscore":
        normalized = normalized / rewards.std(unbiased=False).clamp(min=eps)
    return normalized


def adaptive_kl_update(
    kl_coef,
    measured_kl,
    *,
    target_kl,
    horizon,
    batch_multiplier=1.0,
    min_coef=0.0,
    max_coef=10.0,
):
    """Proportional KL controller used after each on-policy update."""
    values = {
        "kl_coef": kl_coef,
        "measured_kl": measured_kl,
        "target_kl": target_kl,
        "batch_multiplier": batch_multiplier,
        "min_coef": min_coef,
        "max_coef": max_coef,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric")
        if not torch.isfinite(torch.tensor(float(value))):
            raise ValueError(f"{name} must be finite")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if target_kl <= 0:
        raise ValueError("target_kl must be positive")
    if min_coef < 0 or max_coef < min_coef:
        raise ValueError("KL coefficient bounds are invalid")
    if kl_coef <= 0:
        return float(min(max(kl_coef, min_coef), max_coef))
    proportional_error = float(measured_kl) / float(target_kl) - 1.0
    clipped_error = max(-0.2, min(0.2, proportional_error))
    multiplier = torch.exp(
        torch.tensor(clipped_error * float(batch_multiplier) / float(horizon))
    ).item()
    updated = float(kl_coef) * float(multiplier)
    return max(float(min_coef), min(float(max_coef), updated))


def value_loss(values, returns):
    """Return the plain one-pass value-function regression loss."""
    if values.ndim != 1 or returns.shape != values.shape:
        raise ValueError("values and returns must have matching shape (batch,)")
    return 0.5 * (values - returns).pow(2).mean()


def returns_and_advantages_from_values(rewards, values, *, mode="center"):
    """Build one-step returns and normalized advantages for sequence rewards."""
    if rewards.ndim != 1 or values.shape != rewards.shape:
        raise ValueError("rewards and values must have matching shape (batch,)")
    returns = rewards.detach()
    advantages = returns - values.detach()
    if mode == "center":
        advantages = advantages - advantages.mean()
    elif mode == "zscore":
        advantages = advantages - advantages.mean()
        advantages = advantages / advantages.std(unbiased=False).clamp(min=1e-6)
    else:
        raise ValueError("advantage normalization mode must be center or zscore")
    return returns, advantages


@torch.no_grad()
def scale_gradients_for_token_mean(
    parameters, global_valid_tokens, *, world_size=1, local_loss_divisor=1
):
    """Scale local loss-sum gradients for a later cross-rank mean reduction.

    ``MuonAdamW`` averages gradients across ranks. Multiplying each rank's local
    numerator by ``world_size / global_valid_tokens`` before that reduction
    yields one true global token mean, even when ranks generated different
    response lengths. If backward divided the local loss sum by a fixed
    constant, include that divisor in the scale to cancel it.
    """
    if isinstance(global_valid_tokens, torch.Tensor):
        if global_valid_tokens.numel() != 1:
            raise ValueError("global_valid_tokens must be a scalar")
        token_count = int(global_valid_tokens.item())
    elif isinstance(global_valid_tokens, int) and not isinstance(global_valid_tokens, bool):
        token_count = global_valid_tokens
    else:
        raise TypeError("global_valid_tokens must be an integer or scalar tensor")
    if token_count <= 0:
        raise ValueError("global_valid_tokens must be positive")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if (
        isinstance(local_loss_divisor, bool)
        or not isinstance(local_loss_divisor, int)
        or local_loss_divisor < 1
    ):
        raise ValueError("local_loss_divisor must be a positive integer")

    scale = (world_size * local_loss_divisor) / token_count
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.mul_(scale)
    return scale
