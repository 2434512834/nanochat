"""Quantify deviations without relaxing trajectory tests."""
import json
import sys
from pathlib import Path

import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer


def compare(x, y):
    if isinstance(x, torch.Tensor):
        if x.dtype != y.dtype or x.shape != y.shape:
            raise ValueError("different tensor schema")
        return (x.double()-y.double()).abs().max().item() if x.numel() else 0.
    if isinstance(x, dict):
        if x.keys() != y.keys():
            raise ValueError("different schema")
        return max((compare(x[k], y[k]) for k in x), default=0.)
    if isinstance(x, (list, tuple)):
        return max((compare(a, b) for a, b in zip(x, y, strict=True)), default=0.)
    if x == y:
        return 0.
    return abs(x-y)


if __name__ == "__main__":
    dirs = [Path(sys.argv[1])/n for n in ("full", "part")]
    for step in range(1, 5):
        left, right = [load_checkpoint_with_tokenizer(
            folder/"base_checkpoints/trajectory", step, torch.device("cpu"), load_optimizer=True)
            for folder in dirs]
        a, b = [json.loads((folder/f"observed-{step}.json").read_text()) for folder in dirs]
        grads = [torch.load(folder/f"observed-{step}.pt", weights_only=True) for folder in dirs]
        state = left[2]["loop_state"]
        print(json.dumps(dict(step=step, weights=compare(left[0], right[0]), optimizer=compare(left[1], right[1]),
                              gradients=compare(*grads), consumed=a["consumed"] == b["consumed"],
                              nats_delta=abs(a["loss_nats_sum"]-b["loss_nats_sum"]),
                              ce=a["loss_nats_sum"]/a["valid_targets"], bpb=left[2]["val_bpb"],
                              labels=a["valid_targets"], schedule=state["length_state"],
                              rng=state["torch_rng_states"] == right[2]["loop_state"]["torch_rng_states"],
                              loader=left[2]["dataloader"] == right[2]["dataloader"]), allow_nan=False))
