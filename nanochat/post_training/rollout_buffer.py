"""Detached rollout storage for one-pass on-policy updates."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RolloutBatch:
    inputs: torch.Tensor
    targets: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    valid_mask: torch.Tensor
    returns: torch.Tensor | None = None
    sampling_logprobs: torch.Tensor | None = None
    process_token_credits: torch.Tensor | None = None

    def __post_init__(self):
        if self.inputs.ndim != 2 or self.targets.shape != self.inputs.shape:
            raise ValueError("inputs and targets must have matching shape (batch, time)")
        if self.inputs.shape[0] < 1 or self.inputs.shape[1] < 1:
            raise ValueError("rollout batches must have non-empty batch and time dimensions")
        integer_dtypes = {torch.int32, torch.int64}
        if self.inputs.dtype not in integer_dtypes or self.targets.dtype not in integer_dtypes:
            raise ValueError("inputs and targets must use int32 or int64")
        batch = self.inputs.shape[0]
        for name in ("rewards", "advantages"):
            value = getattr(self, name)
            if value.ndim != 1 or value.shape[0] != batch:
                raise ValueError(f"{name} must have shape (batch,)")
            if not value.is_floating_point():
                raise ValueError(f"{name} must be floating point")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain only finite values")
        if self.valid_mask.shape != self.inputs.shape or self.valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be boolean and match inputs shape")
        if not torch.equal(self.valid_mask, self.targets >= 0):
            raise ValueError("valid_mask must exactly match targets >= 0")
        if self.returns is not None and (self.returns.ndim != 1 or self.returns.shape[0] != batch):
            raise ValueError("returns must have shape (batch,)")
        if self.returns is not None and not self.returns.is_floating_point():
            raise ValueError("returns must be floating point")
        if self.returns is not None and not torch.isfinite(self.returns).all():
            raise ValueError("returns must contain only finite values")
        # RL checks finiteness collectively before stepping the optimizer.
        if self.sampling_logprobs is not None and (
            self.sampling_logprobs.shape != self.targets.shape
            or not self.sampling_logprobs.is_floating_point()
        ):
            raise ValueError("sampling_logprobs must be floating point and match targets shape")
        if self.process_token_credits is not None and (
            self.process_token_credits.shape != self.targets.shape
            or not self.process_token_credits.is_floating_point()
            or not torch.isfinite(self.process_token_credits).all()
        ):
            raise ValueError("process_token_credits must be finite floating point and match targets shape")
        tensors = {
            "inputs": self.inputs,
            "targets": self.targets,
            "rewards": self.rewards,
            "advantages": self.advantages,
            "valid_mask": self.valid_mask,
            "returns": self.returns,
            "sampling_logprobs": self.sampling_logprobs,
            "process_token_credits": self.process_token_credits,
        }
        devices = {value.device for value in tensors.values() if value is not None}
        if len(devices) != 1:
            raise ValueError("all rollout tensors must be on the same device")
        attached = [
            name for name, value in tensors.items() if value is not None and value.requires_grad
        ]
        if attached:
            raise ValueError(f"rollout tensors must be detached; requires_grad={attached}")

    @property
    def size(self):
        return self.inputs.shape[0]

    def slice(self, start, stop):
        return RolloutBatch(
            inputs=self.inputs[start:stop],
            targets=self.targets[start:stop],
            rewards=self.rewards[start:stop],
            advantages=self.advantages[start:stop],
            valid_mask=self.valid_mask[start:stop],
            returns=None if self.returns is None else self.returns[start:stop],
            sampling_logprobs=(
                None if self.sampling_logprobs is None else self.sampling_logprobs[start:stop]
            ),
            process_token_credits=(
                None if self.process_token_credits is None else self.process_token_credits[start:stop]
            ),
        )


class RolloutBuffer:
    def __init__(self):
        self._batches = []

    def append(self, batch):
        if not isinstance(batch, RolloutBatch):
            raise TypeError("batch must be RolloutBatch")
        if self._batches:
            reference = self._batches[0]
            for name in (
                "inputs",
                "targets",
                "rewards",
                "advantages",
                "valid_mask",
                "returns",
                "sampling_logprobs",
                "process_token_credits",
            ):
                reference_value = getattr(reference, name)
                value = getattr(batch, name)
                if (reference_value is None) != (value is None):
                    raise ValueError(f"rollout {name} must be present for every batch or none")
                if value is not None and (
                    value.dtype != reference_value.dtype or value.device != reference_value.device
                ):
                    raise ValueError(f"rollout {name} dtype/device must match prior batches")
        self._batches.append(batch)

    def __len__(self):
        return sum(batch.size for batch in self._batches)

    def __bool__(self):
        return bool(self._batches)

    def as_batch(self):
        if not self._batches:
            raise ValueError("rollout buffer is empty")
        if len(self._batches) == 1:
            return self._batches[0]
        max_time = max(batch.inputs.shape[1] for batch in self._batches)

        def right_pad(tensor, fill_value):
            pad_width = max_time - tensor.shape[1]
            if pad_width == 0:
                return tensor
            padding = tensor.new_full(
                (tensor.shape[0], pad_width),
                fill_value,
            )
            return torch.cat((tensor, padding), dim=1)

        optional_returns = [batch.returns for batch in self._batches]
        if any(value is None for value in optional_returns) and any(
            value is not None for value in optional_returns
        ):
            raise ValueError("rollout returns must be present for every batch or none")
        return RolloutBatch(
            inputs=torch.cat(
                [right_pad(batch.inputs, 0) for batch in self._batches],
                dim=0,
            ),
            targets=torch.cat(
                [right_pad(batch.targets, -1) for batch in self._batches],
                dim=0,
            ),
            rewards=torch.cat([batch.rewards for batch in self._batches], dim=0),
            advantages=torch.cat([batch.advantages for batch in self._batches], dim=0),
            valid_mask=torch.cat(
                [right_pad(batch.valid_mask, False) for batch in self._batches],
                dim=0,
            ),
            sampling_logprobs=(
                None
                if self._batches[0].sampling_logprobs is None
                else torch.cat([right_pad(batch.sampling_logprobs, 0.0) for batch in self._batches])
            ),
            process_token_credits=(
                None
                if self._batches[0].process_token_credits is None
                else torch.cat([right_pad(batch.process_token_credits, 0.0) for batch in self._batches])
            ),
            returns=(
                None
                if any(value is None for value in optional_returns)
                else torch.cat(optional_returns, dim=0)
            ),
        )

    def minibatches(self, batch_size):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        batch = self.as_batch()
        for start in range(0, batch.size, batch_size):
            yield batch.slice(start, min(start + batch_size, batch.size))


__all__ = ["RolloutBatch", "RolloutBuffer"]
