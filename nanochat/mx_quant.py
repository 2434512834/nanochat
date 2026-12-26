"""Reference microscaling for FFN training and packed-weight inference."""

import torch
from torch import nn
from torch.nn import functional as F

from nanochat.attention_common import Linear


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


class _FakeMX(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weight):
        if weight:
            packed, scales = pack_fp4(values)
            return unpack_fp4(packed, scales, values.size(-1), values.dtype)
        blocks, scales = _scaled_blocks(values, 8)
        codes = blocks.clamp(-448, 448).to(torch.float8_e4m3fn)
        return _restore(codes.float(), scales, values.size(-1), values.dtype)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


class MXLinear(Linear):
    def forward(self, x):
        inputs = _FakeMX.apply(x, False)
        weights = _FakeMX.apply(self.weight, True).to(dtype=x.dtype)
        return F.linear(inputs, weights)


class PackedMXLinear(nn.Module):
    """Stores two E2M1 values per byte and one E8M0 scale per block."""

    def __init__(self, projection, *, tile_rows=0):
        super().__init__()
        if type(tile_rows) is not int or tile_rows < 0:
            raise ValueError("tile_rows must be a nonnegative integer")
        self.tile_rows = tile_rows
        self.in_features = projection.in_features
        self.out_features = projection.out_features
        packed, scales = pack_fp4(projection.weight.detach())
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)

    def forward(self, x):
        inputs = _FakeMX.apply(x, False)
        if self.tile_rows:
            # Bound transient dequantization to one output tile in inference mode.
            parts = []
            for i in range(0, self.out_features, self.tile_rows):
                rows = slice(i, i + self.tile_rows)
                weights = unpack_fp4(self.packed[rows], self.scales[rows], self.in_features, torch.float32).to(x.dtype)
                parts.append(F.linear(inputs, weights))
            return torch.cat(parts, dim=-1)
        weights = unpack_fp4(self.packed, self.scales, self.in_features, torch.float32).to(x.dtype)
        return F.linear(inputs, weights)


def enable_ffn_quantization(model):
    """Start QAT from existing FFN master weights while preserving checkpoint keys."""
    from nanochat.gpt import MLP

    for module in model.modules():
        if not isinstance(module, MLP):
            continue
        for name in ("c_fc", "c_gate", "c_proj"):
            projection = getattr(module, name)
            if type(projection) is not Linear:
                continue
            with torch.device("meta"):
                quantized = MXLinear(projection.in_features, projection.out_features, bias=False)
            quantized.weight = projection.weight
            setattr(module, name, quantized)


def pack_inference_weights(model, *, tile_rows=0):
    """Replace FFN projections on a freshly loaded inference model."""
    if model.training:
        raise ValueError("Packing MX weights requires an eval model")
    paths = [name for name, projection in model.named_modules() if isinstance(projection, MXLinear)]
    for path in paths:
        parent, _, name = path.rpartition(".")
        module = model.get_submodule(parent)
        setattr(module, name, PackedMXLinear(getattr(module, name), tile_rows=tile_rows))
    return paths
