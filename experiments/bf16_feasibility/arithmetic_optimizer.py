"""Single-GPU Muon/AdamW with BF16 tensor arithmetic at every update boundary."""

import math

import torch
from nanochat.optim import polar_express_coeffs, polar_express_coeffs_8


def bf16_add(a, b, generator=None, measure=False):
    """Nearest or stochastic addition with no floating tensor wider than BF16.

    TwoSum recovers the discarded residual using BF16 add/subtract. Its ratio
    to the adjacent BF16 interval sets a probability on a 24-bit integer grid.
    SR applies to additions; products, divisions and reductions round normally.
    """
    assert a.dtype == b.dtype == torch.bfloat16
    near = a + b
    if generator is None:
        return near, None

    recovered_b = near - a
    residual = (a - (near - recovered_b)) + (b - recovered_b)
    direction = torch.where(residual > 0, near.new_full((), torch.inf),
                            near.new_full((), -torch.inf))
    neighbor = torch.nextafter(near, direction)
    difference = torch.where(residual == 0, torch.ones_like(near), (neighbor - near).abs())
    probability = (residual.abs() / difference).clamp_(0, 1)
    threshold = (probability * (1 << 24)).to(torch.int32)
    sample = torch.randint(1 << 24, near.shape, dtype=torch.int32,
                           device=near.device, generator=generator)
    toward_neighbor = sample < threshold
    result = torch.where(toward_neighbor, neighbor, near)
    invalid = ~torch.isfinite(near) | ((residual != 0) & ~torch.isfinite(neighbor))
    result = torch.where(invalid, near.new_full((), torch.nan), result)
    if not measure:
        return result, None
    return result, torch.stack(((residual != 0).sum(), toward_neighbor.sum(),
                                threshold.sum() >> 8, invalid.sum()))


class BF16OptimizerBase(torch.optim.Optimizer):
    """Common stochastic-rounding state and group dispatch for BF16 experiments."""
    def __init__(self, groups, sr, seed):
        super().__init__(groups, {})
        self.sr = sr
        self.generator = torch.Generator(device=self.param_groups[0]["params"][0].device)
        self.generator.manual_seed(seed)
        self.measure_sr = False
        self.sr_counts = None
        self.valid = None

    @torch.no_grad()
    def step(self):
        device = self.param_groups[0]["params"][0].device
        self.valid = torch.ones((), dtype=torch.bool, device=device)
        if self.measure_sr:
            self.sr_counts = torch.zeros(4, dtype=torch.int64, device=device)
        for group in self.param_groups:
            if group["kind"] == "adamw":
                self._adam(group)
            else:
                self._muon(group)


class BF16ArithmeticMuonAdamW(BF16OptimizerBase):
    """All floating optimizer tensors are BF16. Library accumulators may be wider."""

    def state_dict(self):
        return super().state_dict() | {"sr_rng": self.generator.get_state(),
                                      "sr": self.sr, "arithmetic": "bf16"}

    def load_state_dict(self, state_dict):
        state_dict = dict(state_dict)
        if state_dict.pop("arithmetic") != "bf16" or state_dict.pop("sr") != self.sr:
            raise ValueError("Cannot resume with a different update or rounding policy")
        self.generator.set_state(state_dict.pop("sr_rng").cpu())
        super().load_state_dict(state_dict)

    def _add(self, a, b):
        value, counts = bf16_add(a, b, self.generator if self.sr else None, self.measure_sr)
        if counts is not None:
            self.sr_counts = self.sr_counts + counts
        return value

    def _write(self, target, value):
        assert target.dtype == value.dtype == torch.bfloat16
        target.copy_(value)
        self.valid = self.valid & torch.isfinite(value).all()

    def _adam(self, group):
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
            state["step"] += 1
            b1, b2 = group["betas"]
            b1, b2, lr, wd, eps = p.new_tensor((b1, b2, group["lr"], group["weight_decay"], group["eps"])).unbind()
            m = self._add(state["exp_avg"] * b1, p.grad * (1 - b1))
            v = self._add(state["exp_avg_sq"] * b2, p.grad.square() * (1 - b2))
            bias1 = 1 - b1.pow(state["step"])
            bias2 = 1 - b2.pow(state["step"])
            scaled_lr = lr / bias1
            direction = m / ((v / bias2).sqrt() + eps)
            decayed = self._add(p, -(p * lr * wd))
            self._write(p, self._add(decayed, -(direction * scaled_lr)))
            self._write(state["exp_avg"], m)
            self._write(state["exp_avg_sq"], v)

    def _muon(self, group):
        params = group["params"]
        if all(p.grad is None for p in params):
            return
        if any(p.grad is None for p in params):
            raise ValueError("Muon group has missing gradients")
        weights = torch.stack(params)
        grads = torch.stack([p.grad for p in params])
        rows, cols = weights.shape[-2:]
        red_dim = -1 if rows >= cols else -2
        state = self.state[params[0]]
        if not state:
            state["momentum_buffer"] = torch.zeros_like(weights)
            state["second_momentum_buffer"] = torch.zeros_like(weights.sum(dim=red_dim, keepdim=True))
        lr_scaled = group["lr"] * math.sqrt(max(1.0, rows / cols))
        momentum, beta2, lr, wd = weights.new_tensor(
            (group["momentum"], group["beta2"], lr_scaled, group["weight_decay"])).unbind()
        first = self._add(state["momentum_buffer"] * momentum, grads * (1 - momentum))
        g = grads * (1 - momentum) + first * momentum
        target = g.norm(dim=(-2, -1), keepdim=True) / math.sqrt(rows)
        x = g * (target / g.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        if group["block_rows"]:
            x = x.reshape(-1, group["block_rows"], cols)
        x = x / (1.01 * x.norm(dim=(-2, -1), keepdim=True) + 1e-6)
        n = group["ns_steps"]
        coeffs = polar_express_coeffs_8 if n == 8 else polar_express_coeffs[:n]
        tall = x.size(-2) > x.size(-1)
        for a, b, c in coeffs:
            gram = x.mT @ x if tall else x @ x.mT
            poly = b * gram + c * (gram @ gram)
            x = a * x + (x @ poly if tall else poly @ x)
        g = x.reshape_as(weights)
        g = g * (math.sqrt(min(rows, cols)) / g.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6))
        v_mean = g.square().mean(dim=red_dim, keepdim=True)
        reduction_size = g.size(red_dim)
        v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * reduction_size).sqrt()
        second = self._add(state["second_momentum_buffer"] * beta2, v_mean * (1 - beta2))
        step_size = second.clamp_min(1e-10).rsqrt()
        scaled_norm = ((v_mean * reduction_size) * step_size.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
        g = g * (step_size * (v_norm / scaled_norm.clamp_min(1e-10)))
        mask = (g * weights) >= 0
        update = lr * g + lr * wd * weights * mask
        values = self._add(weights, -update)
        self._write(state["momentum_buffer"], first)
        self._write(state["second_momentum_buffer"], second)
        for p, value in zip(params, values):
            self._write(p, value)
