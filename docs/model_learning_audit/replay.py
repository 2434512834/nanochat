"""Trace a new run without changing the original optimizer, sampler, schedule or objective."""

import sys
from unittest.mock import patch
import scripts.stage_train as stage
from runner import O, B, Z, load, json, torch
from eos import dataset, score


def replay(flag):
    full = flag == "full"
    source = Z / "dataset"
    name = "replay_" + flag
    _, t = load()
    del _
    val = source / "sft/validation.jsonl"
    stats, rows = dataset(t, val)
    # Systematic 1-in-11 sample. Sorted by prefix length, including long inputs.
    subset = rows[::11]
    make = stage.make_optimizer
    history = []

    def monitor(m, args):
        opt = make(m, args)
        step = 0

        def sample():
            was = m.training
            with torch.random.fork_rng(devices=[0]):
                metrics = score(m, t, subset)["avg"]
            m.train(was)
            history.append(
                dict(step=step, lr=opt.param_groups[0]["lr"], n=len(subset), **metrics)
            )
            print(name, step, metrics["stop_rate"], flush=True)
            (O / (name + ".json")).write_text(json.dumps(history))

        sample()

        def observe(*_):
            nonlocal step
            step += 1
            if step in (
                1,
                2,
                4,
                8,
                16,
                32,
                64,
                128,
                200,
                300,
                400,
                500,
                600,
                700,
                800,
                1000,
                1500,
                2000,
                2500,
                3000,
            ):
                sample()

        opt.register_step_post_hook(observe)
        return opt

    argv = [
        "distill_train",
        "--source-dir",
        str(B),
        "--source-step",
        "20",
        "--output-dir",
        str(O.parent / name),
        "--train",
        str(source / ("sft/train.jsonl" if full else "compact/train.jsonl")),
        "--validation",
        str(val),
        "--cuda-graph",
        "off",
        "--optimizer",
        "adamw",
        "--compute-dtype",
        "float32",
        "--device",
        "cuda",
        "--attention-backend",
        "sdpa",
        "--steps",
        "3000" if full else "800",
        "--lr",
        "0.0004" if full else "0.0002",
        "--accumulation-steps",
        "2",
    ]
    if flag == "exact":
        argv.append("--dsa-exact-short-backward")
    with (
        patch.object(stage, "make_optimizer", monitor),
        patch.object(sys, "argv", argv),
    ):
        stage.main("distill")


if __name__ == "__main__":
    replay(sys.argv[1])
