"""Experimental BF16 storage adapter for the native Muon and AdamW kernels."""

import math

import torch
from nanochat.optim import adamw_step_fused, muon_step_fused

from .arithmetic_optimizer import BF16ArithmeticMuonAdamW
from .stochastic_rounding import stochastic_round


def _cpu_scalars(*values):
    return [torch.tensor(value, dtype=torch.float32, device="cpu") for value in values]


class BF16MuonAdamW(torch.optim.Optimizer):
    """Invoke native kernels with per-group FP32 scratch and write back to BF16.

    FP32 scratch is scoped to one update and never kept in optimizer state.
    Muon still orthogonalizes in BF16. This adapter is single-GPU only.
    """

    def __init__(self, groups, sr, seed):
        super().__init__(groups, {})
        self.sr = sr
        self.generator = torch.Generator(device=self.param_groups[0]["params"][0].device)
        self.generator.manual_seed(seed)
        self.measure_sr = False
        self.sr_counts = None
        self.valid = None

    def state_dict(self):
        return super().state_dict() | {"sr_rng": self.generator.get_state(), "sr": self.sr}

    def load_state_dict(self, state_dict):
        state_dict = dict(state_dict)
        if state_dict.pop("sr") != self.sr:
            raise ValueError("Cannot resume with a different rounding policy")
        self.generator.set_state(state_dict.pop("sr_rng").cpu())
        super().load_state_dict(state_dict)

    def _write(self, destination, candidate):
        # Check candidate before casting so overflow cannot silently saturate.
        valid = torch.isfinite(candidate).all() & (candidate.abs().amax() <= torch.finfo(torch.bfloat16).max)
        self.valid = self.valid & valid
        if not self.sr:
            destination.copy_(candidate)
        elif self.measure_sr:
            rounded, counts = stochastic_round(candidate, self.generator, validate=False, stats=True)
            self.sr_counts = self.sr_counts + counts
            destination.copy_(rounded)
        else:
            destination.copy_(stochastic_round(candidate, self.generator, validate=False))

    def _adam(self, group):
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
            state["step"] += 1
            weight, first, second = p.float(), state["exp_avg"].float(), state["exp_avg_sq"].float()
            b1, b2 = group["betas"]
            adamw_step_fused(weight, p.grad.float(), first, second, *_cpu_scalars(
                state["step"], group["lr"], b1, b2, group["eps"], group["weight_decay"]))
            self._write(state["exp_avg"], first)
            self._write(state["exp_avg_sq"], second)
            self._write(p, weight)

    def _muon(self, group):
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        if len(params) != len(group["params"]):
            raise ValueError("Muon experiment expects all gradients within a group")
        weights = torch.stack(params).float()
        grads = torch.stack([p.grad for p in params]).float()
        rows, columns = weights.shape[-2:]
        red_dim = -1 if rows >= columns else -2
        state = self.state[params[0]]
        if not state:
            state["momentum_buffer"] = torch.zeros_like(weights, dtype=torch.bfloat16)
            state["second_momentum_buffer"] = torch.zeros_like(
                weights.sum(dim=red_dim, keepdim=True), dtype=torch.bfloat16)
        first = state["momentum_buffer"].float()
        second = state["second_momentum_buffer"].float()
        lr = group["lr"] * math.sqrt(max(1.0, rows / columns))
        muon_step_fused(grads, weights, first, second, *_cpu_scalars(
            group["momentum"], lr, group["weight_decay"], group["beta2"]),
            group["ns_steps"], red_dim, group["use_bf16"], group["block_rows"])
        self._write(state["momentum_buffer"], first)
        self._write(state["second_momentum_buffer"], second)
        for p, w in zip(params, weights):
            self._write(p, w)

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


def make_optimizer(model, cfg, arm):
    native = model.setup_optimizer(**cfg["learning_rates"], weight_decay=cfg["weight_decay"])
    if arm == "A":
        return native
    lr_scale, sr = cfg["arms"][arm]
    groups = [{**g, "lr": g["lr"] * lr_scale} for g in native.param_groups]
    implementation = BF16ArithmeticMuonAdamW if cfg.get("optimizer_arithmetic") == "bf16" else BF16MuonAdamW
    return implementation(groups, sr, cfg["seed"] + 1)
