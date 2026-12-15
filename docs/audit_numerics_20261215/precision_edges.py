"""Audit-only reproducers for low LR weight rounding and unscaled FP16 input gradients."""

import json
from pathlib import Path
import sys

import torch

from nanochat.gpt import Linear
from nanochat.optim import MuonAdamW


DEVICE = "cuda:0"


def low_lr(weight_dtype, state_dtype):
    w = torch.nn.Parameter(torch.ones(4, device=DEVICE, dtype=weight_dtype))
    optimizer = MuonAdamW([dict(kind="adamw", params=[w], lr=1e-4, weight_decay=0,
                                betas=(0.8, 0.96), eps=1e-10, state_dtype=state_dtype)])
    w.grad = torch.ones_like(w)
    optimizer.step()
    return {"weight_delta": (w.detach().float() - 1).tolist(),
            "moment_dtype": str(optimizer.state[w]["exp_avg"].dtype)}


def tiny_gradient(dtype, scaled):
    layer = Linear(2, 1, bias=False, device=DEVICE, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.fill_(1)
    optimizer = torch.optim.AdamW(layer.parameters())
    x = torch.ones((1, 2), device=DEVICE, dtype=dtype)
    loss = layer(x).float().sum() * 1e-8
    if scaled:
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()
    return layer.weight.grad.tolist()


result = {
    "adamw_lr_1e-4": {"A": low_lr(torch.bfloat16, "param"), "B": low_lr(torch.bfloat16, "float32"),
                     "C": low_lr(torch.float32, "param")},
    "gradient_1e-8": {"fp32_unscaled": tiny_gradient(torch.float32, False),
                      "fp16_unscaled": tiny_gradient(torch.float16, False),
                      "fp16_grad_scaler_unscaled": tiny_gradient(torch.float16, True)},
}
Path(sys.argv[1]).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
