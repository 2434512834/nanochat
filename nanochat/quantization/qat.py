"""Stage-local QAT. Persistent master keys stay identical to the unmodified GPT."""

import json
import torch
from torch.nn import functional as F
from nanochat.attention_common import Linear
from . import QuantizationConfig
from .linear import selection
from .codec import encode, decode, activation, limits, groups


class STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, reconstructed, mask):
        ctx.save_for_backward(mask)
        return reconstructed

    @staticmethod
    def backward(ctx, grad):
        if not torch.isfinite(grad).all():
            raise ValueError("Nonfinite STE gradient")
        return grad * ctx.saved_tensors[0], None, None


class FakeLinear(Linear):
    @torch.compiler.disable
    def forward(self, x):
        c = self.policy
        if self.update < c.fake_from:
            return F.linear(x, self.weight.to(x.dtype))
        if torch.compiler.is_compiling():
            raise RuntimeError("QAT compilation not validated")
        w = self.weight
        with torch.no_grad():
            q, s, z = encode(w, c, self.fixed)
            reconstructed = decode(q, s, z, w.size(1), c, w.dtype)
            v = groups(w, c) / s + (0 if z is None else z)
            lo, hi = limits(c)
            mask = (v >= lo - 0.5) & (v <= hi + 0.5)
            mask = (
                mask.reshape_as(w)
                if c.granularity == "tensor"
                else mask.flatten(1)[:, : w.size(1)]
            )
        if c.activation_dtype == "int8":
            if not x.isfinite().all():
                raise ValueError("Nonfinite QAT activation")
            a, scale = activation(x.detach())
            x = STE.apply(
                x, (a.float() * scale).to(x.dtype), torch.ones_like(x, dtype=torch.bool)
            )
        return F.linear(x, STE.apply(w, reconstructed, mask).to(x.dtype))


class Schedule:
    def __init__(self, model, args, mode, world):
        from nanochat.fp8 import Float8Linear, preflight_float8_training

        c = QuantizationConfig.read(args.quant_config)
        if (
            not c.qat_enabled
            or mode not in ("cpt", "distill")
            or world != 1
            or args.parallel != "single"
            or args.ffn_sharding
            or args.cuda_graph != "off"
            or args.recompute != "off"
            or args.continual_config
            or model.config.mx_qat
            or args.attention_backend != "sdpa"
            or model.compute_dtype != getattr(torch, c.compute_dtype)
        ):
            raise ValueError(
                "QAT requires exclusive native single-device CPT/KD, matching precision, SDPA and graphs off"
            )
        self.c = c
        self.layers = {}
        self.observers = {}
        self.completed = 0
        self.config = json.loads(json.dumps(c.document()))
        for name in selection(model, c):
            layer = model.get_submodule(name)
            if layer.weight.dtype != torch.float32:
                raise ValueError("QAT requires FP32 master weights")
            if c.weight_dtype == "e4m3":
                model.set_submodule(name, Float8Linear.from_float(layer))
                continue
            with torch.device("meta"):
                fake = FakeLinear(layer.in_features, layer.out_features, bias=False)
            fake.weight = layer.weight
            fake.policy, fake.fixed, fake.update = c, None, 0
            model.set_submodule(name, fake)
            self.layers[name] = fake
        if c.weight_dtype == "e4m3":
            preflight_float8_training(model, model.get_device(), model.compute_dtype)

    @torch.no_grad()
    def begin(self, step):
        c = self.c
        if step != self.completed + 1:
            raise ValueError("QAT step drift")
        self.completed = step
        for name, m in self.layers.items():
            m.update = step
            if step < c.observe_from:
                continue
            if c.freeze_from and step >= c.freeze_from:
                obs = self.observers[name]
                m.fixed = obs["scale"], obs["zero"]
                continue
            _, s, z = encode(m.weight, c)
            prev = self.observers.get(name)
            if prev is not None:
                s = torch.lerp(s, prev["scale"], c.ema)
            history = [] if prev is None else prev["amax"][-15:]
            self.observers[name] = dict(
                scale=s, zero=z, amax=history + [m.weight.abs().amax().item()]
            )

    def state(self):
        return dict(
            config=self.config, completed=self.completed, observers=self.observers
        )

    def restore(self, state, step):
        if (
            state["config"] != self.config
            or state["completed"] != step
            or set(state["observers"])
            != (set(self.layers) if step >= self.c.observe_from else set())
        ):
            raise ValueError("QAT resume mismatch")
        self.completed = step
        for name, obs in state["observers"].items():
            layer = self.layers[name]
            device = layer.weight.device
            s = obs["scale"].to(device)
            z = obs["zero"].to(device) if obs["zero"] is not None else None
            import math

            count = (
                min(step, self.c.freeze_from - 1 if self.c.freeze_from else step)
                - self.c.observe_from
                + 1
            )
            if (
                s.dtype != torch.float32
                or len(obs["amax"]) != min(count, 16)
                or any(not math.isfinite(v) or v < 0 for v in obs["amax"])
            ):
                raise ValueError("Invalid observer state")
            encode(layer.weight.detach(), self.c, (s, z))
            self.observers[name] = dict(scale=s, zero=z, amax=obs["amax"])
            layer.update = step
            if self.c.freeze_from and step >= self.c.freeze_from:
                layer.fixed = s, z
