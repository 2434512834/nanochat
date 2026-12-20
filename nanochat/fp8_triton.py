"""Optional fused tensorwise FP8 conversion for CUDA."""
import torch
import triton
import triton.language as tl


@triton.jit
def _max_abs(X, Max, size, BLOCK: tl.constexpr):
    ids = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + ids, mask=ids < size, other=0.).to(tl.float32)
    v = tl.abs(x)
    # Propagate nonfinite values into the scaling computation.
    v = tl.where(x != x, float("inf"), v)
    tl.atomic_max(Max, tl.max(v, axis=0), sem="relaxed")


@triton.jit
def _cast(X, Max, Y, Inv, size, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ids = pid*BLOCK + tl.arange(0, BLOCK)
    amax = tl.load(Max).to(tl.float64)
    scale = (LIMIT / tl.maximum(amax, 1e-12)).to(tl.float32)
    x = tl.load(X + ids, mask=ids < size, other=0.).to(tl.float32)
    # Avoid the intermediate FP16 truncation of Triton's default FP8 cast.
    if LIMIT == 448.:
        packed = tl.inline_asm_elementwise(
            "{ .reg .b16 a,b; cvt.rn.satfinite.e4m3x2.f32 a,$2,$1; cvt.rn.satfinite.e4m3x2.f32 b,$4,$3; mov.b32 $0,{a,b}; }",
            constraints="=r,f,f,f,f", args=[x*scale], dtype=tl.uint8, is_pure=True, pack=4)
    else:
        packed = tl.inline_asm_elementwise(
            "{ .reg .b16 a,b; cvt.rn.satfinite.e5m2x2.f32 a,$2,$1; cvt.rn.satfinite.e5m2x2.f32 b,$4,$3; mov.b32 $0,{a,b}; }",
            constraints="=r,f,f,f,f", args=[x*scale], dtype=tl.uint8, is_pure=True, pack=4)
    tl.store(Y + ids, packed, mask=ids < size)
    if pid == 0:
        tl.store(Inv, tl.div_rn(1., scale))


@torch.no_grad()
def cast_fp8(x, dtype):
    if not x.is_cuda or dtype not in (torch.float8_e4m3fn, torch.float8_e5m2) or not x.numel():
        raise ValueError("Expected nonempty CUDA input and E4M3FN or E5M2 output")
    if torch.version.hip or torch.cuda.get_device_capability(x.device) < (8, 9):
        raise RuntimeError("Direct FP8 conversion requires NVIDIA SM89 or newer")
    x = x.contiguous()
    y = torch.empty_like(x, dtype=dtype)
    maximum = torch.zeros((), device=x.device, dtype=torch.float32)
    inv = torch.empty_like(maximum)
    size = x.numel()
    with torch.cuda.device(x.device):
        _max_abs[(triton.cdiv(size, 4096),)](x, maximum, size, BLOCK=4096)
        _cast[(triton.cdiv(size, 2048),)](x, maximum, y.view(torch.uint8), inv, size, torch.finfo(dtype).max, BLOCK=2048)
    return y, inv
