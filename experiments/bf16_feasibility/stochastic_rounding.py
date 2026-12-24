"""Unbiased binary32-to-bfloat16 rounding within the finite BF16 range."""

import torch


def stochastic_round(value, generator, *, validate=True, stats=False):
    """Round adjacent BF16 endpoints using the 16 discarded binary32 bits.

    An out-of-range value has no finite unbiased BF16 representation.
    Exact values are preserved, including signed zero. The generator belongs
    to the optimizer and advances independently of data sampling.
    """
    if value.dtype != torch.float32:
        raise TypeError("stochastic_round expects float32 input")
    valid = torch.isfinite(value) & (value.abs() <= torch.finfo(torch.bfloat16).max)
    if validate and not bool(valid.all()):
        raise ValueError("Value is outside the finite BF16 range")
    bits = value.contiguous().view(torch.int32)
    remainder = bits & 65535
    random_bits = torch.randint(65536, bits.shape, device=bits.device,
                                dtype=torch.int32, generator=generator)
    farther = random_bits < remainder
    bf16_bits = (bits >> 16) + farther.to(torch.int32)
    rounded = bf16_bits.to(torch.int16).view(torch.bfloat16)
    rounded = torch.where(valid, rounded, torch.nan)
    if not stats:
        return rounded
    counts = torch.stack(((remainder != 0).sum(), farther.sum(),
                          remainder.sum(), (~valid).sum()))
    return rounded, counts
