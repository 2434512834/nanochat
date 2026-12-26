"""Stage optimizers using the same checkpoint and step interfaces."""
import torch

from nanochat.optimizer_state import check_independent_buffers, validate_moment
from .update_watch import watch_updates


def validate_stage_adamw_layout(saved, *, require_initialized=False):
    """Check serialized AdamW slots even when the live parameters are unavailable."""
    groups, state = saved.get("param_groups"), saved.get("state")
    if (not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], dict)
            or not isinstance(groups[0].get("params"), list) or not isinstance(state, dict)):
        raise ValueError("Expected one stage AdamW parameter group and optimizer state")
    ids = groups[0]["params"]
    # Parameters which have never received a gradient legitimately have no slot.
    if (any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids)
            or any(type(i) is not int for i in state) or not set(state).issubset(ids)):
        raise ValueError("Invalid AdamW checkpoint parameter IDs")
    if require_initialized and ids and not state:
        raise ValueError("Empty AdamW checkpoint state after successful updates")
    for index, row in state.items():
        if not isinstance(row, dict):
            raise ValueError(f"Invalid AdamW checkpoint state for parameter {index}")
        step = row.get("step")
        # PyTorch retains the counter's dtype on load and increments it in
        # place. At 2**mantissa_bits, even a finite integer can stop advancing.
        if (not torch.is_tensor(step) or step.ndim or step.layout != torch.strided
                or step.dtype not in (torch.float32, torch.float64)):
            raise ValueError("Invalid AdamW checkpoint step")
        age = step.item()
        if not age.is_integer() or not 1 <= age < (2**24 if step.dtype == torch.float32 else 2**53):
            raise ValueError("Invalid AdamW checkpoint step")
        for key in ("exp_avg", "exp_avg_sq"):
            moment = row.get(key)
            if not torch.is_tensor(moment) or not moment.is_floating_point() or moment.layout != torch.strided:
                raise ValueError(f"Invalid or missing AdamW checkpoint {key} for parameter {index}")
        if row["exp_avg"].shape != row["exp_avg_sq"].shape:
            raise ValueError(f"Invalid AdamW checkpoint moment shapes for parameter {index}")
    check_independent_buffers(state)


def _check_adamw(optimizer, saved):
    validate_stage_adamw_layout(saved)
    group = saved["param_groups"][0]
    # The scheduler changes only the learning rate, never the update rule.
    for key in ("betas", "eps", "weight_decay", "amsgrad", "maximize"):
        if group.get(key) != optimizer.param_groups[0][key]:
            raise ValueError(f"AdamW checkpoint differs in {key}")
    for index, param in zip(group["params"], optimizer.param_groups[0]["params"], strict=True):
        if index not in saved["state"]:
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            moment = saved["state"][index][key]
            validate_moment(moment, key, param.dtype)
            if moment.shape != param.shape:
                raise ValueError(f"Invalid AdamW checkpoint {key} shape")


def stage_adamw(parameters, lr, **kwargs):
    optimizer = torch.optim.AdamW(parameters, lr=lr, **kwargs)
    optimizer.register_load_state_dict_pre_hook(_check_adamw)
    return optimizer


class CPUAdamW:
    """Synchronous FP32 host masters and moments, with gradients clipped on the model device."""
    def __init__(self, parameters, lr):
        self.parameters = list(parameters)
        self.masters = [p.detach().to(device="cpu", dtype=torch.float32, copy=True)
                        for p in self.parameters]
        self.optimizer = stage_adamw(self.masters, lr=lr)

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def zero_grad(self, *, set_to_none):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.parameters:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for master, p in zip(self.masters, self.parameters):
            master.grad = None if p.grad is None else p.grad.detach().to("cpu", torch.float32)
        self.optimizer.step()
        for master, p in zip(self.masters, self.parameters):
            p.copy_(master)

    def state_dict(self):
        state = self.optimizer.state_dict()
        if any(p.dtype != torch.float32 for p in self.parameters):
            state["fp32_masters"] = self.masters
        return state

    def _check_masters(self, state):
        if "fp32_masters" not in state:
            if any(p.dtype != torch.float32 for p in self.parameters):
                raise ValueError("CPUAdamW requires FP32 masters for low-precision parameters")
            return
        saved = state["fp32_masters"]
        if not isinstance(saved, (list, tuple)) or len(saved) != len(self.parameters):
            raise ValueError("CPUAdamW master count differs from the optimizer layout")
        for index, (master, param) in enumerate(zip(saved, self.parameters, strict=True)):
            if (not torch.is_tensor(master) or master.layout != torch.strided
                    or master.dtype != torch.float32 or master.shape != param.shape
                    or not torch.isfinite(master).all()):
                raise ValueError(f"Invalid CPUAdamW FP32 master at parameter {index}")
            # The model was restored first. A master may have more precision,
            # but casting it back must reproduce that parameter's stored value.
            rounded = master.to(device="cpu", dtype=param.dtype)
            if (not torch.equal(rounded, param.detach().cpu())
                    or (param.dtype != torch.float32 and not torch.isfinite(rounded).all())):
                raise ValueError(f"CPUAdamW master does not match model parameter {index}")

    @torch.no_grad()
    def load_state_dict(self, state):
        self._check_masters(state)
        # Do not consume the caller's checkpoint, even when loading fails.
        payload = state.copy()
        # Pure FP32 checkpoints already carry the masters in the model itself.
        masters = payload.pop("fp32_masters", self.parameters)
        self.optimizer.load_state_dict(payload)
        for target, saved in zip(self.masters, masters, strict=True):
            target.copy_(saved)


def make_optimizer(model, args):
    if args.optimizer == "adamw":
        # Base's embedding mode A stores BF16 tables. At post-training LRs,
        # rounding each update back to BF16 can discard almost every change.
        # Keep trainable tables in FP32 on both fresh starts and resume.
        for table in model.modules():
            if isinstance(table, torch.nn.Embedding) and table.weight.requires_grad:
                table.float()
    parameters = (p for p in model.parameters() if p.requires_grad)
    cls = {"adamw": stage_adamw, "cpu-adamw": CPUAdamW}[args.optimizer]
    optimizer = cls(parameters, lr=args.lr)
    watch_updates(optimizer.optimizer if isinstance(optimizer, CPUAdamW) else optimizer)
    return optimizer
