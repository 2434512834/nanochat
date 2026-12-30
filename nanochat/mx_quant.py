"""MXFP4 packing and MXFP8 activation simulation for post-training quantization.

These helpers are inference-only. Training uses ordinary floating-point FFNs.
"""

import torch
from torch.nn import functional as F


BLOCK_SIZE = 32
FP4_LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)
FP4_MIDPOINTS = (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)


def _scaled_blocks(values, max_element_exponent):
    width = values.size(-1)
    blocks = F.pad(values.float(), (0, -width % BLOCK_SIZE)).unflatten(-1, (-1, BLOCK_SIZE))
    peak = blocks.abs().amax(-1, keepdim=True)
    _, exponent = torch.frexp(peak)
    exponent = (exponent - 1 - max_element_exponent).clamp(-127, 127)
    exponent = torch.where(peak == 0, -127, exponent)
    scale = torch.exp2(exponent.float())
    exponent = torch.where(peak.isfinite(), exponent, 128)
    return blocks / scale, (exponent + 127).to(torch.uint8)


def _restore(blocks, scales, width, dtype):
    scale = torch.exp2(scales.float() - 127)
    scale = torch.where(scales == 255, torch.nan, scale)
    limit = min(torch.finfo(dtype).max, torch.finfo(torch.float32).max)
    return (blocks * scale).clamp(-limit, limit).flatten(-2)[..., :width].to(dtype)


def _fp4_codes(blocks):
    magnitudes = blocks.abs()
    midpoints = magnitudes.new_tensor(FP4_MIDPOINTS)
    lower = torch.bucketize(magnitudes, midpoints)
    tie = magnitudes == midpoints[lower.clamp_max(len(FP4_MIDPOINTS) - 1)]
    magnitude_codes = lower + (tie & (lower.remainder(2) == 1))
    return magnitude_codes.to(torch.uint8) | (blocks.signbit().to(torch.uint8) << 3)


def _fp4_values(codes):
    magnitudes = torch.tensor(FP4_LEVELS, dtype=torch.float32, device=codes.device)[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -magnitudes, magnitudes)


def pack_fp4(weight):
    blocks, scales = _scaled_blocks(weight, 2)
    codes = _fp4_codes(blocks)
    return codes[..., ::2] | (codes[..., 1::2] << 4), scales


def unpack_fp4(packed, scales, width, dtype):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return _restore(_fp4_values(codes), scales, width, dtype)


def quantize_fp8_activation(values):
    """Round activations for an inference-only MXFP8 PTQ projection."""
    blocks, scales = _scaled_blocks(values, 8)
    codes = blocks.clamp(-448, 448).to(torch.float8_e4m3fn)
    return _restore(codes.float(), scales, values.size(-1), values.dtype)
