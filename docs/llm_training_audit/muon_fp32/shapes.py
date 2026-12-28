"""Shape-only comparison using synthetic gradients, not full D32 training."""
import json

import torch

from nanochat.optim import MuonAdamW


def compare(rows, cols, bf16):
    torch.manual_seed(42)
    initial = torch.randn(5, rows, cols, device="cuda") * .01
    arms = []
    for chunk in (0, 4):
        params = [torch.nn.Parameter(x.clone()) for x in initial]
        opt = MuonAdamW([dict(kind="muon", params=params, lr=.02, momentum=.95, beta2=.9,
                             ns_steps=5, weight_decay=.1, use_bf16=bf16)])
        opt.muon_update_chunk = chunk
        opt.set_gradient_policy(.01)
        arms.append((params, opt))
    for step in range(3):
        grad = torch.randn_like(initial) * 1e-5
        for params, opt in arms:
            for p, g in zip(params, grad, strict=True):
                p.grad = g
            opt.step()
        a, b = arms
        x, y = a[1].state[a[0][0]], b[1].state[b[0][0]]
        gap = max((u-v).abs().max().item() for u, v in zip(a[0], b[0], strict=True))
        print(json.dumps(dict(shape=[5, rows, cols], bf16=bf16, step=step+1, max_gap=gap)), flush=True)
        torch.testing.assert_close(a[0], b[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    for precision in (False, True):
        for shape in ((2048, 2048), (5504, 2048), (2048, 5504)):
            compare(*shape, precision)
