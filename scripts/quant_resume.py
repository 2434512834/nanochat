"""Independent-process multi-update CPT audit with exact tensor comparison."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
from nanochat.checkpoint_manager import load_optimizer_checkpoint
from scripts.agent_resume_check import compare
from nanochat.agent.inference import offline


def worker(a):
    import socket

    def forbid(event, args):
        if event in ("socket.connect", "socket.sendto") and args[0].family in (
            socket.AF_INET,
            socket.AF_INET6,
        ):
            raise RuntimeError("Unexpected IP access during QAT")

    sys.addaudithook(forbid)
    from scripts import stage_train as st

    root = a.output / a.worker
    make, create, save = st.make_objective, st.make_optimizer, st.save_checkpoint
    records = []

    def objective(*args, **kwargs):
        fn = make(*args, **kwargs)

        def call(example, *rest, **kw):
            result = fn(example, *rest, **kw)
            if torch.is_grad_enabled():
                records.append((example, result[0].detach().item()))
            return result

        return call

    def optimizer(net, args):
        opt = create(net, args)
        native = getattr(opt, "optimizer", opt)

        def trace(*_):
            gradients = {
                k: v.grad.detach().cpu().clone()
                for k, v in net.named_parameters()
                if v.grad is not None
            }
            if (
                not records
                or not gradients
                or not any(g.any() for g in gradients.values())
            ):
                raise ValueError("Missing input or gradient")
            step = len(list(root.glob("trial*.pt"))) + 1
            root.mkdir(parents=True, exist_ok=True)
            torch.save(
                (list(records), gradients, opt.param_groups[0]["lr"]),
                root / f"trial{step}.pt",
            )
            records.clear()

        native.register_step_pre_hook(trace)
        return opt

    def publish(path, step, *args, **kw):
        save(path, step, *args, **kw)
        if step == a.stop and step < a.steps:
            os._exit(75)

    st.make_objective, st.make_optimizer, st.save_checkpoint = (
        objective,
        optimizer,
        publish,
    )
    flags = []
    if a.recipe == "mx_fp4_qat":
        flags = ["--mx-qat"]
    elif a.recipe != "bf16_baseline":
        flags = ["--quant-config", f"configs/quantization/{a.recipe}.yaml"]
    if a.resume:
        flags.extend(["--resume-step", str(a.resume)])
    sys.argv = [
        "cpt_train",
        "--source-dir",
        str(a.source),
        "--source-step",
        str(a.step),
        "--output-dir",
        str(root),
        "--train",
        "configs/quantization/calibration.jsonl",
        "--validation",
        "configs/quantization/development.jsonl",
        "--device",
        a.device,
        "--steps",
        str(a.steps),
        "--save-every",
        "1",
        "--accumulation-steps",
        "2",
        "--seed",
        "42",
        "--lr",
        "0.0001",
        "--attention-backend",
        "sdpa",
        "--cuda-graph",
        "off",
        "--compute-dtype",
        "bfloat16",
        *flags,
    ]
    st.main("cpt")


def state(path, i):
    def load(name):
        return torch.load(path / name, map_location="cpu", weights_only=True)

    return (
        load(f"model_{i:06d}.pt")["model_state_dict"],
        load_optimizer_checkpoint(path, i, torch.device("cpu")),
        load(f"trial{i}.pt"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument(
        "--recipe",
        choices=["bf16_baseline", "int4_qat", "int8_qat", "mx_fp4_qat", "fp8_training"],
        required=True,
    )
    p.add_argument("--steps", type=int, choices=(4, 20), default=4)
    p.add_argument("--worker", choices=["A", "B", "C"])
    p.add_argument("--stop", type=int)
    p.add_argument("--resume", type=int, default=0)
    a = p.parse_args()
    offline()
    if a.worker:
        return worker(a)
    a.output.mkdir(parents=True)
    paths = (("A", [a.steps]), ("B", [a.steps // 2, a.steps]))
    if a.steps == 4:
        paths += (("C", [1, 2, 4]),)
    for name, stops in paths:
        start = 0
        for end in stops:
            args = [
                sys.executable,
                "-m",
                "scripts.quant_resume",
                *sys.argv[1:],
                "--worker",
                name,
                "--stop",
                str(end),
                "--resume",
                str(start),
            ]
            with (a.output / f"{name}{end}.log").open("xb") as f:
                r = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT)
            if r.returncode != (75 if end < a.steps else 0):
                raise RuntimeError(f"Check {name}{end}.log")
            start = end
        for i in range(1, a.steps + 1):
            compare(state(a.output / "A", i), state(a.output / name, i))
        print(json.dumps([a.device, a.recipe, name, "exact"]), flush=True)


if __name__ == "__main__":
    main()
