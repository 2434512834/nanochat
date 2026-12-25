"""Stage optimizers using the same checkpoint and step interfaces."""
import torch

from .update_watch import watch_updates


class CPUAdamW:
    """Synchronous FP32 host masters and moments, with gradients clipped on the model device."""
    def __init__(self, parameters, lr):
        self.parameters = list(parameters)
        self.masters = [p.detach().to(device="cpu", dtype=torch.float32, copy=True)
                        for p in self.parameters]
        self.optimizer = torch.optim.AdamW(self.masters, lr=lr)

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

    def load_state_dict(self, state):
        masters = state.pop("fp32_masters", None)
        if masters is not None:
            for target, saved in zip(self.masters, masters, strict=True):
                target.copy_(saved)
        self.optimizer.load_state_dict(state)


def make_optimizer(model, args):
    if args.optimizer == "adamw" and getattr(args, "resume_step", None) is None:
        # Base's embedding mode A stores BF16 tables. At post-training LRs,
        # rounding each update back to BF16 can discard almost every change.
        # The model casts embeddings to compute dtype after the lookup. Keep
        # legacy resume tensors as saved to preserve that run's update policy.
        for table in model.modules():
            if isinstance(table, torch.nn.Embedding) and table.weight.requires_grad:
                table.float()
    parameters = (p for p in model.parameters() if p.requires_grad)
    cls = {"adamw": torch.optim.AdamW, "cpu-adamw": CPUAdamW}[args.optimizer]
    optimizer = cls(parameters, lr=args.lr)
    watch_updates(optimizer.optimizer if isinstance(optimizer, CPUAdamW) else optimizer)
    return optimizer
