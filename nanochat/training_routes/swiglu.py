"""BF16 SwiGLU for contiguous training activations. Preserve the eager rounding points."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _divide(x, y):
    # Triton's div_rn emits div.rn.ftz, losing valid BF16 subnormals.
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", constraints="=f,f,f",
                                     args=[x, y], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _swiglu(Gate, Value, Output, Grad, DGate, DValue, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    g = tl.load(Gate + i, valid, 0.).to(tl.float32)
    v = tl.load(Value + i, valid, 0.).to(tl.float32)
    denominator = 1. + libdevice.exp(-g)
    # F.silu(gate) is stored in BF16 before MulBackward saves it.
    activated = _divide(g, denominator).to(tl.bfloat16).to(tl.float32)
    if Grad is None:
        tl.store(Output + i, activated * v, valid)
    else:
        dy = tl.load(Grad + i, valid, 0.).to(tl.float32)
        # The upstream multiplication rounds once before silu_backward.
        upstream = (dy * v).to(tl.bfloat16).to(tl.float32)
        sig = _divide(tl.full((BLOCK,), 1., tl.float32), denominator)
        dg = (upstream * sig) * (1. + g * (1. - sig))
        tl.store(DGate + i, dg, valid)
        tl.store(DValue + i, dy * activated, valid)


class FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, value):
        ctx.save_for_backward(gate, value)
        out = torch.empty_like(gate)
        n = gate.numel()
        with torch.cuda.device(gate.device):
            _swiglu[(triton.cdiv(n, 1024),)](gate, value, out, None, None, None, n, 1024)
        return out

    @staticmethod
    def backward(ctx, grad):
        gate, value = ctx.saved_tensors
        if torch.is_grad_enabled():
            return (torch.ops.aten.silu_backward.default(grad * value, gate),
                    grad * torch.nn.functional.silu(gate))
        dg, dv = torch.empty_like(gate), torch.empty_like(value)
        n = gate.numel()
        with torch.cuda.device(gate.device):
            _swiglu[(triton.cdiv(n, 1024),)](gate, value, None, grad.contiguous(), dg, dv, n, 1024)
        return dg, dv
