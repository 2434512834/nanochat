"""Last-axis groups. Two's complement signed nibbles, low nibble first."""

import torch
import torch.nn.functional as F
from nanochat.mx_quant import pack_fp4, unpack_fp4

NF4 = (
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.39491749,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.07958030,
    0.16093020,
    0.24611230,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
)
FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}


def pack4(q):
    if q.dtype != torch.uint8 or (q > 15).any():
        raise ValueError("Expected nibble codes")
    q = F.pad(q, (0, q.size(-1) % 2))
    return q[..., ::2] | (q[..., 1::2] << 4)


def unpack4(x, width):
    return torch.stack((x & 15, x >> 4), -1).flatten(-2)[..., :width]


def groups(x, c):
    x = x.reshape(-1, x.shape[-1])
    if c.granularity == "tensor":
        return x.reshape(1, 1, -1)
    width = {"channel": x.shape[-1], "group": c.group_size, "block": c.block_size}[
        c.granularity
    ]
    return F.pad(x, (0, -x.shape[-1] % width)).unflatten(-1, (-1, width))


def limits(c):
    if c.weight_dtype in FP8:
        bound = torch.finfo(FP8[c.weight_dtype]).max
    else:
        bound = {"nf4": 1, "int4": 7, "int8": 127}[c.weight_dtype]
    return (-bound, bound) if c.symmetric else (0, 2 * bound + 1)


def parameters(g, c, ratio=1.0):
    lo, hi = limits(c)
    if c.symmetric:
        scale = g.abs().amax(-1, True) * ratio / hi
        zero = None
    else:
        low = g.amin(-1, True).clamp_max(0) * ratio
        scale = (g.amax(-1, True).clamp_min(0) * ratio - low) / hi
        zero = (
            (-low / scale.masked_fill(scale == 0, 1))
            .round()
            .clamp(lo, hi)
            .to(torch.uint8)
        )
    scale = (
        scale.masked_fill(scale == 0, 1)
        .float()
        .clamp_min(torch.finfo(torch.float32).tiny)
    )
    return scale, zero


def normalized(g, c, scale, zero):
    lo, hi = limits(c)
    v = (g / scale + (0 if zero is None else zero)).clamp(lo, hi)
    if c.weight_dtype in FP8:
        return v.to(FP8[c.weight_dtype]).view(torch.uint8)
    if c.weight_dtype == "nf4":
        table = v.new_tensor(NF4)
        return torch.bucketize(v.contiguous(), (table[1:] + table[:-1]) / 2).byte()
    return v.round().to(torch.int8 if c.symmetric else torch.uint8)


def levels(q, c):
    if c.weight_dtype in FP8:
        return q.view(FP8[c.weight_dtype]).float()
    if c.weight_dtype == "nf4":
        return torch.tensor(NF4, device=q.device)[q.long()]
    return q.float()


def encode(x, c, fixed=None):
    if (
        x.ndim < 1
        or not x.numel()
        or not x.is_floating_point()
        or not torch.isfinite(x.float()).all()
    ):
        raise ValueError("Expected nonempty finite FP32-range inputs")
    if c.weight_dtype == "mx_fp4":
        if fixed is not None:
            raise ValueError("No external MX scales")
        q, s = pack_fp4(x)
        return q, s, None
    g = groups(x, c).double()
    if fixed is not None:
        s, z = fixed
        if (
            s.shape != g.shape[:-1] + (1,)
            or not torch.isfinite(s).all()
            or (s <= 0).any()
            or (z is None) != c.symmetric
            or (
                z is not None
                and (
                    z.shape != s.shape
                    or z.dtype != torch.uint8
                    or (z > limits(c)[1]).any()
                )
            )
        ):
            raise ValueError("Invalid frozen quantization parameters")
    else:
        s, z = parameters(g, c)
        if c.calibration_method == "percentile":
            peak = g.abs().amax(-1, True)
            s, z = parameters(
                g,
                c,
                torch.quantile(g.abs(), 0.999, dim=-1, keepdim=True)
                / peak.masked_fill(peak == 0, 1),
            )
        elif c.calibration_method == "mse":
            best = torch.full_like(s, torch.inf, dtype=torch.float64)
            for r in (1.0, 0.98, 0.95, 0.9, 0.85, 0.8):
                a, b = parameters(g, c, r)
                recon = (
                    levels(normalized(g, c, a, b), c).double() - (0 if b is None else b)
                ) * a
                err = (recon - g).square().mean(-1, True)
                take = err < best
                s = torch.where(take, a, s)
                if b is not None:
                    z = torch.where(take, b, z)
                best = torch.minimum(best, err)
    q = normalized(g, c, s, z)
    q = (
        q.flatten(1)[:, : x.shape[-1]]
        if c.granularity != "tensor"
        else q.reshape(-1, x.shape[-1])
    )
    q = q.reshape(x.shape)
    if c.weight_dtype in ("int4", "nf4"):
        q = pack4(q.byte() & 15)
    return q, s, z


def decode(q, s, z, width, c, dtype=torch.float32):
    if c.weight_dtype == "mx_fp4":
        return unpack_fp4(q, s, width, dtype)
    if c.weight_dtype in ("int4", "nf4"):
        q = unpack4(q, width)
        if c.weight_dtype == "int4" and c.symmetric:
            q = (q.to(torch.int8) << 4) >> 4
    v = groups(levels(q, c), c)
    w = (v if z is None else v - z) * s
    w = (
        w.reshape_as(q)
        if c.granularity == "tensor"
        else w.flatten(1)[:, :width].reshape_as(q)
    )
    bound = torch.finfo(dtype).max
    return w.clamp(-bound, bound).to(dtype)


def activation(x):
    if not x.is_floating_point() or not x.float().isfinite().all():
        raise ValueError("Nonfinite activation")
    s = (x.float().abs().amax(-1, True) / 127).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    return (x.float() / s).round().clamp(-127, 127).to(torch.int8), s
