"""Verify the 64M Zero launchers against an isolated synthetic fixture."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
STAGES = {"base": "base_checkpoints", "sft": "chatsft_checkpoints"}


def instrumented_python(mode, argv):
    import torch

    from nanochat.gpt import GPT
    from nanochat.run_identity import RunRecorder

    trace_path = Path(os.environ["MINIMIND_SMOKE_TRACE"])
    forward, log = GPT.forward, RunRecorder.log
    batches = []

    def observe_forward(self, inputs, targets=None, *args, **kwargs):
        if self.training and torch.is_grad_enabled() and targets is not None:
            digest = hashlib.sha256()
            for tensor in (inputs, targets, kwargs.get("document_ids")):
                if tensor is not None:
                    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            batches.append(digest.hexdigest())
        return forward(self, inputs, targets, *args, **kwargs)

    def observe_event(self, event, *, step=None, **fields):
        result = log(self, event, step=step, **fields)
        if event == "update":
            if not batches:
                raise RuntimeError("No training batches were observed for the update")
            with trace_path.open("a", encoding="utf-8") as trace:
                trace.write(json.dumps({"step": step, "batches": batches}) + "\n")
            batches.clear()
            if mode == "stop-after-update" and step == 1:
                os.kill(os.getpid(), signal.SIGTERM)
        return result

    GPT.forward, RunRecorder.log = observe_forward, observe_event
    if mode == "fail-final-validation":
        from eval import loss_eval

        def fail(*args, **kwargs):
            raise RuntimeError("smoke fixture final validation interruption")

        loss_eval.evaluate_bpb = fail
    elif mode not in ("observe", "stop-after-update"):
        raise ValueError(f"Unknown verification hook: {mode}")
    if argv[:1] != ["-m"] or argv[1] not in ("scripts.base_train", "scripts.chat_sft"):
        raise ValueError("Verification hooks require the native training entry point")
    sys.argv = argv[1:]
    runpy.run_module(argv[1], run_name="__main__")


def launch(args, run, phase, label, *, hook=None, resume=None, expected_exit=0):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("MINIMIND_", "NANOCHAT_")) and key not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")}
    from scripts.minimind_train import stage_command

    env.update(MINIMIND_PROFILE="zero", MINIMIND_ARCHITECTURE=args.architecture,
               NANOCHAT_BASE_DIR=str(args.output / run), NANOCHAT_PREFETCH_BATCHES="2",
               NANOCHAT_STRICT_REPLAY="1", PYTHONHASHSEED="42", PYTHONDONTWRITEBYTECODE="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    env["MINIMIND_SMOKE_TRACE"] = str(args.output / f"{label}-batches.jsonl")
    options = [f"--device-type={args.device}",
               "--attention-backend=sdpa-math", "--execution-mode=eager"]
    if resume is not None:
        options.append(f"--{'resume-from-step' if phase == 'base' else 'resume-step'}={resume}")
        if phase == "base":
            options.append("--prefetch")
    else:
        dtype = "bfloat16" if args.device == "cuda" else "float32"
        options += [f"--compute-dtype={dtype}", "--warmup-steps=2"]
        if phase == "base":
            options += ["--device-batch-size=2", "--total-batch-size=2720", "--eval-tokens=13600", "--prefetch"]
            if args.fp8:
                options.append("--fp8")
        else:
            options += ["--device-batch-size=2", "--total-batch-size=1536", "--eval-tokens=15360",
                        "--min-val-examples=1", "--min-val-targets=1"]
    native = stage_command(phase, args.fixture.resolve(), env, options)
    command = [sys.executable, "-m", "scripts.verify_minimind_64m", "--hook", hook or "observe", *native[1:]]
    log = args.output / f"{label}.log"
    started = time.perf_counter()
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=args.timeout)
    seconds = time.perf_counter() - started
    if result.returncode != expected_exit:
        tail = log.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"{label} exited {result.returncode}, expected {expected_exit}\n{tail}")
    print(f"{label}: exit {result.returncode}, {seconds:.2f}s", flush=True)
    return {"command": command, "seconds": seconds, "log": str(log), "exit": result.returncode}


def checkpoint(root, stage, architecture):
    from scripts.minimind_train import recipe_identity

    family = STAGES[stage]
    _, tag = recipe_identity({"MINIMIND_ARCHITECTURE": architecture}, "zero")
    return root / family / (tag if stage == "base" else f"{tag}-sft")


def final_step(directory):
    return json.loads((directory / "labels.json").read_bytes())["final"]["step"]


def update_records(directory):
    records = []
    for log in directory.rglob("events.jsonl"):
        for line in log.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event["event"] == "update":
                records.append({key: event[key] for key in ("step", "valid_targets", "learning_rates")})
    return sorted(records, key=lambda event: event["step"])


def compare_checkpoints(output, stage, architecture):
    import torch

    continuous = checkpoint(output / "continuous", stage, architecture)
    resumed = checkpoint(output / "resumed", stage, architecture)
    step = final_step(continuous)
    if final_step(resumed) != step:
        raise ValueError(f"{stage} final update differs after resume")
    records = update_records(continuous)
    if records != update_records(resumed) or len(records) != step:
        raise ValueError(f"{stage} target counts or learning rates differ after resume")

    def trace(phase):
        return (output / f"{stage}-{phase}-batches.jsonl").read_text(encoding="utf-8")

    if trace("continuous") != trace("interrupt") + trace("resume"):
        raise ValueError(f"{stage} packed batch sequence differs after resume")

    def equal(left, right):
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(equal(left[key], right[key]) for key in left)
        if isinstance(left, (tuple, list)):
            return len(left) == len(right) and all(equal(x, y) for x, y in zip(left, right))
        if isinstance(left, torch.Tensor):
            return torch.equal(left, right)
        return left == right

    checkpoints = ((f"model_{step:06d}.pt", "model_state_dict"),
                   (f"optim_{step:06d}_rank0.pt", "optimizer_state_dict"))
    for name, state in checkpoints:
        left, right = (torch.load(path / name, weights_only=True, map_location="cpu", mmap=True)[state]
                       for path in (continuous, resumed))
        if not equal(left, right):
            raise ValueError(f"{stage} checkpoint {name} differs after resume")
    return {"updates": step, "valid_targets": sum(record["valid_targets"] for record in records),
            "final_learning_rates": records[-1]["learning_rates"], "bitwise_model_resume": True,
            "bitwise_optimizer_resume": True, "same_packed_batches": True}


def verify_tool_inference(directory, device):
    from nanochat.agent.evaluation import run_episode
    from nanochat.agent.inference import ModelResponder
    from nanochat.agent.protocol import TOOL_ACTION_FORMAT, public_prompt, serialize

    responder = ModelResponder.from_checkpoint(directory, final_step(directory), device=device,
                                               reply_budget=80, episode_budget=160, constrained=True)
    if responder.action_format != TOOL_ACTION_FORMAT:
        raise ValueError("SFT checkpoint did not preserve its tool action format")
    action = {"tool": "read", "path": "report.txt"}
    question = "Read the first line of report.txt and return its number."

    def scripted(history, turn):
        if turn == 0:
            return serialize({"action": action})
        observation = json.loads(history[-1]["content"])
        return serialize({"action": {"tool": "finish", "answer": observation["result"]["data"][0]}})

    control, model = [], []
    for value in ("42", "73"):
        env = {"protocol_version": 2, "action_format": TOOL_ACTION_FORMAT, "interactive": True,
               "tools": ["read"], "files": {"report.txt": value}, "max_steps": 2,
               "goal": {"answer": value, "constraints": {"steps": [
                   {"tool": "read", "arguments": {"path": "report.txt"}},
               ]}}}
        prompt = public_prompt(env, question)
        reference = run_episode(prompt, env, scripted, expected_steps=2)
        if not reference["passed"] or reference["answer"] != value:
            raise ValueError("Scripted policy did not complete the observation-dependent tool test")
        control.append(reference)
        model.append(run_episode(prompt, env, responder))
    return {"scripted": control, "trained_checkpoint": model}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--architecture", choices=("plain", "minimind3"), default="plain")
    parser.add_argument("--fp8", action="store_true", help="Use FP8 for BASE and BF16 for SFT (CUDA only)")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.fp8 and args.device != "cuda":
        parser.error("--fp8 requires CUDA")
    args.fixture, args.output = args.fixture.resolve(), args.output.resolve()
    if json.loads((args.fixture / "fixture-manifest.json").read_bytes())["data_kind"] != "synthetic":
        parser.error("A synthetic fixture from prepare_minimind_smoke is required")
    args.output.mkdir()
    report = {"device": args.device, "architecture": args.architecture, "base_fp8": args.fp8,
              "fixture": str(args.fixture), "stages": {}, "processes": {}}
    runs = report["processes"]
    for stage in STAGES:
        runs[f"{stage}-continuous"] = launch(args, "continuous", stage, f"{stage}-continuous")
        runs[f"{stage}-interrupt"] = launch(args, "resumed", stage, f"{stage}-interrupt",
                                              hook="stop-after-update", expected_exit=130 if stage == "base" else 0)
        interrupted = checkpoint(args.output / "resumed", stage, args.architecture)
        if [record["step"] for record in update_records(interrupted)] != [1]:
            raise ValueError(f"{stage} interruption did not stop at the requested update boundary")
        runs[f"{stage}-resume"] = launch(args, "resumed", stage, f"{stage}-resume", resume=1)
        report["stages"][stage] = compare_checkpoints(args.output, stage, args.architecture)

    runs["base-final-interrupt"] = launch(args, "pending", "base", "base-final-interrupt",
                                          hook="fail-final-validation", expected_exit=1)
    pending = checkpoint(args.output / "pending", "base", args.architecture)
    before = update_records(pending)
    terminal_step = report["stages"]["base"]["updates"]
    if before != update_records(checkpoint(args.output / "continuous", "base", args.architecture)):
        raise ValueError("Terminal validation fixture changed the Base training updates")
    runs["base-final-resume"] = launch(args, "pending", "base", "base-final-resume", resume=terminal_step)
    if update_records(pending) != before or final_step(pending) != terminal_step:
        raise ValueError("Terminal Base resume committed an update or lost its final label")
    report["stages"]["base"]["terminal_resume_new_updates"] = 0
    report["tool_inference"] = verify_tool_inference(
        checkpoint(args.output / "resumed", "sft", args.architecture), args.device,
    )
    with (args.output / "training-verification.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--hook"]:
        instrumented_python(sys.argv[2], sys.argv[3:])
    else:
        main()
