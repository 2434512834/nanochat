"""Replay an actual saved training step twice and compare every persistent tensor."""

import argparse
import json
import os
from pathlib import Path

import torch

from .dataset import batch, load, sha
from .experiment import restore, write_json
from .optimizer import make_optimizer
from .precision import build_model, storage


def verify(cfg, data, output, arm):
    path = output / arm / "latest.pt"
    identity = {"arm": arm, "config": cfg, "data": sha(data / "metadata.json")}
    train, _ = load(data)
    device = torch.device("cuda:0")

    def replay(seed):
        model = build_model(cfg, device, arm == "A")
        optimizer = make_optimizer(model, cfg, arm)
        sampler = torch.Generator().manual_seed(seed)
        step, _ = restore(path, model, optimizer, sampler, identity)
        starts = torch.randint(len(train) - cfg["context"], (cfg["batch"],), generator=sampler)
        x, y = batch(train, starts, cfg["context"], device)
        loss = model(x, y)
        loss.backward()
        optimizer.step()
        persistent = storage(model, optimizer, arm != "A")
        tensors = {f"model.{name}": value.detach().cpu()
                   for name, value in model.state_dict().items()}
        state = optimizer.state_dict()
        for index, values in state["state"].items():
            for key, value in values.items():
                tensors[f"optimizer.{index}.{key}"] = (value.detach().cpu() if isinstance(value, torch.Tensor)
                                                         else torch.tensor(value))
        if "sr_rng" in state:
            tensors["sr_rng"] = state["sr_rng"]
        tensors["sampler_rng"] = sampler.get_state()
        tensors["global_cpu_rng"] = torch.get_rng_state()
        tensors["global_cuda_rng"] = torch.cuda.get_rng_state()
        return step, loss.item(), persistent, tensors

    step, loss, physical, first = replay(123)
    resumed_step, resumed_loss, second_physical, second = replay(999)
    sets_equal = first.keys() == second.keys()
    differences = [name for name in sorted(first.keys() & second.keys())
                   if first[name].dtype != second[name].dtype or not torch.equal(first[name], second[name])]
    passed = (step == resumed_step and loss == resumed_loss and physical == second_physical
              and sets_equal and not differences)
    return {"arm": arm, "passed": passed, "saved_step": step, "replayed_loss": loss,
            "loss_difference": abs(loss - resumed_loss), "tensors_compared": len(first),
            "tensor_key_sets_equal": sets_equal, "different_tensors": differences, "storage": physical}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    config = json.loads(args.config.read_text())
    results = []
    for name in config["arms"]:
        try:
            results.append(verify(config, args.data, args.output, name))
        except Exception as error:
            results.append({"arm": name, "passed": False, "error": str(error)})
        print(json.dumps(results[-1]), flush=True)
    write_json(args.output / "resume_verification.json", results)
    if not all(row["passed"] for row in results):
        raise SystemExit(1)
