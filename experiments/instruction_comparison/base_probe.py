"""Single-GPU 500-step BASE diagnostic. Use --track-packed-refs --no-prefetch.

The probe records the full input stream in memory and synchronizes the GPU
for inspection. Use a fresh NANOCHAT_BASE_PROBE_DIR for each run.
"""

import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np
import torch

from nanochat import dataloader
from nanochat.gpt import GPT
from nanochat.optim import MuonAdamW


def main():
    output = Path(os.environ["NANOCHAT_BASE_PROBE_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    load = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit
    original_step = MuonAdamW.step
    original_setup = GPT.setup_optimizer
    names = {}
    updates = 0
    loaded = 0
    sample_x, sample_y, sample_docs = [], [], []
    inputs = []
    targets = []
    with (output / "base_batches.jsonl").open("x", encoding="utf8", buffering=1) as stream:
        def capture(*args, **kwargs):
            nonlocal loaded
            if kwargs.get("split") != "train":
                yield from load(*args, **kwargs)
                return
            for x, y, state, *rest in load(*args, **kwargs):
                a, b = x.cpu().numpy().copy(), y.cpu().numpy().copy()
                inputs.append(a)
                targets.append(b)
                if loaded in (0, 17, 199):
                    sample_x.append(a)
                    sample_y.append(b)
                    sample_docs.append(rest[0].cpu().numpy().copy())
                fields = {k: state[k] for k in ("batch_metrics", "packed_refs", "read_refs", "epoch")}
                stream.write(json.dumps(fields) + "\n")
                loaded += 1
                yield x, y, state, *rest

        def remember(model, *args, **kwargs):
            result = original_setup(model, *args, **kwargs)
            names.update({id(p): n for n, p in model.named_parameters()})
            assert names and all(id(p) in names for group in result.param_groups for p in group["params"])
            assert set(names) == {id(p) for group in result.param_groups for p in group["params"]}
            return result

        def inspect(optimizer, closure=None):
            nonlocal updates
            updates += 1
            if updates not in (1, 32, 500) or torch.cuda.is_current_stream_capturing():
                return original_step(optimizer, closure)
            before = {}
            for group in optimizer.param_groups:
                for param in group["params"]:
                    name = names.get(id(param))
                    if name is not None:
                        grad = param.grad
                        before[name] = (param, param.detach().float().cpu().clone(), {
                            "gradient_present": grad is not None,
                            "gradient_finite": bool(grad.isfinite().all()) if grad is not None else None,
                            "gradient_max": grad.abs().max().item() if grad is not None else None,
                            "lr": float(group["lr"]),
                            "kind": group["kind"],
                        })
            result = original_step(optimizer, closure)
            for name, (param, value, stats) in before.items():
                stats["update_max"] = (param.detach().float().cpu() - value).abs().max().item()
            (output / f"base_update_{updates}.json").write_text(
                json.dumps({k: v[2] for k, v in before.items()}, indent=2), encoding="utf8")
            return result

        dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit = capture
        GPT.setup_optimizer = remember
        MuonAdamW.step = inspect
        original_argv0 = sys.argv[0]
        try:
            sys.argv[0] = "scripts.base_train"
            runpy.run_module("scripts.base_train", run_name="__main__")
        finally:
            sys.argv[0] = original_argv0
            MuonAdamW.step = original_step
            GPT.setup_optimizer = original_setup
            dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit = load
            np.savez_compressed(output / "base_tokens.npz", inputs=inputs, targets=targets,
                                sample_x=sample_x, sample_y=sample_y, sample_docs=sample_docs)


if __name__ == "__main__":
    main()
