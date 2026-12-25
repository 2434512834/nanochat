"""Read BASE events, or explicitly run one isolated single-rank training attempt."""
import math
import os
import re
import runpy
import shutil
import signal
import sys
from unittest.mock import patch

from nanochat.training_routes.admission import parse_training_row
from . import preflight
from .generation import DTYPES
from .reports import digest, read, save


def number(value, label):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Expected a finite nonnegative number for {label}")
    return value


def examine(row, max_loss=None):
    n = row["valid_targets"]
    if (any(type(row[k]) is not int for k in ("valid_targets", "loss_target_count", "nominal_tokens"))
            or n <= 0 or n != row["loss_target_count"] or n > row["nominal_tokens"]):
        raise ValueError("Invalid supervision count")
    loss = number(row["loss_per_target"], "loss")
    if loss != number(row["loss_nats_sum"], "loss sum") / n:
        raise ValueError("Inconsistent loss denominator")
    if max_loss is not None and loss > max_loss:
        raise ValueError(f"Loss {loss} exceeds --max-loss {max_loss}")
    rates = row["learning_rates"]
    if not isinstance(rates, list) or not rates:
        raise ValueError("Missing learning rates")
    for rate in rates:
        number(rate, "lr")
    stats = row.get("optimizer_stats") or row.get("gradient_stats")
    if stats is not None and not number(stats["global_grad_norm"], "gradient norm"):
        raise ValueError("Vanishing global gradient")
    probe = row.get("parameter_update_probe")
    if probe is not None:
        if probe["all_finite"] is not True or not probe["groups"]:
            raise ValueError("Missing or non-finite update sample")
        changes, seen = [], set()
        for group in probe["groups"]:
            index = group["group_index"]
            if (group["finite"] is not True or type(index) is not int or index < 0 or index in seen
                    or type(group["sampled_values"]) is not int or group["sampled_values"] <= 0):
                raise ValueError("Invalid or duplicate optimizer group sample")
            seen.add(index)
            number(group["parameter_norm"], "parameter norm")
            number(group["update_ratio"], "parameter update ratio")
            changes.append(number(group["update_norm"], "parameter update"))
        if any(rates) and not any(changes):
            raise ValueError("All observed parameter updates are zero despite positive LR")
    for name in ("weights_sha256", "grad_sha256"):
        if name in row and not re.fullmatch("[0-9a-f]{64}", row[name]):
            raise ValueError("Malformed tensor identity")
    if not number(row["step_seconds"], "step duration"):
        raise ValueError("Zero duration")
    return loss


def analyze(path, *, max_loss=None, expected=None):
    """Validate one whole attempt, including a nonzero start after an explicit resume."""
    manifest = read(path.with_name("manifest.json"))
    if (manifest["phase"] != "base" or not manifest["tokenizer_sha256"]
            or not manifest["data_fingerprints"] or not manifest["source_fingerprint"]):
        raise ValueError("Missing BASE evidence binding")
    horizon = manifest["effective_config"]["num_iterations"]
    if expected is not None and horizon != expected:
        raise ValueError(f"Expected {expected} updates in the schedule, found {horizon}")
    start = (manifest.get("source_checkpoint") or {}).get("step", 0)
    step = start
    elapsed = cuda_ms = tokens = nominal = samples = gradients = gpu_steps = 0
    losses = []
    previous = finished = None
    checkpoint = resumed = False
    peak = 0
    with path.open("rb") as stream:
        for seq, raw in enumerate(stream):
            row = parse_training_row(raw)
            if finished or type(row["sequence"]) is not int or row["sequence"] != seq or any(
                    row[k] != manifest[k] for k in ("run_id", "attempt_id", "phase")):
                raise ValueError("Event identity, terminal state or sequence mismatch")
            event = row["event"]
            if (event == "started") != (seq == 0):
                raise ValueError("Missing or repeated start")
            if event == "resumed":
                if (resumed or not start or step != start or row["step"] != start
                        or row["source_checkpoint"] != manifest["source_checkpoint"]["checkpoint_id"]):
                    raise ValueError("Wrong recovery boundary")
                resumed = True
            elif event == "update":
                step += 1
                if type(row["step"]) is not int or row["step"] != step or step > horizon or (start and not resumed):
                    raise ValueError("Gap, replay or budget overrun in committed updates")
                losses.append(examine(row, max_loss))
                if previous and previous == row.get("weights_sha256") and any(row["learning_rates"]):
                    raise ValueError("Unchanged weights after a positive-LR step")
                previous = row.get("weights_sha256")
                samples += int(bool(row.get("parameter_update_probe")))
                gradients += int(bool(row.get("optimizer_stats") or row.get("gradient_stats")))
                tokens += row["valid_targets"]
                nominal += row["nominal_tokens"]
                elapsed += row["step_seconds"]
                if "cuda_ms" in row:
                    gpu_steps += 1
                    cuda_ms += number(row["cuda_ms"], "CUDA time")
                    peak = max(peak, number(row["allocated"], "allocated bytes"))
            elif event == "checkpoint":
                if type(row["step"]) is not int or row["step"] != step:
                    raise ValueError("Checkpoint event at wrong step")
                checkpoint = step == horizon
            elif event == "finished":
                finished = row
    if not losses or not finished or finished["step"] != step or finished["attempt_updates"] != len(losses):
        raise ValueError("Empty, incomplete or inconsistent attempt")
    metrics = dict(initial_step=start, final_step=step, updates=len(losses), first_loss=losses[0],
                   last_loss=losses[-1], max_loss=max(losses), step_seconds_sum=elapsed,
                   supervised_tokens=tokens, nominal_tokens=nominal, update_samples=samples,
                   gradient_samples=gradients, wall_input_tokens_s=nominal / elapsed,
                   wall_supervised_tokens_s=tokens / elapsed, max_observed_allocated_bytes=peak or None)
    if cuda_ms and gpu_steps == len(losses):
        metrics.update(cuda_input_tokens_s=nominal * 1000 / cuda_ms,
                       cuda_supervised_tokens_s=tokens * 1000 / cuda_ms)
    complete = (step == horizon and finished["status"] == "complete" and checkpoint
                and finished["final_evaluation_complete"] is True
                and finished["checkpoint_saved_this_launch"] is True)
    if complete:
        metrics["validation_bpb"] = number(finished["validation_bpb"], "validation BPB")
    status = "PASS" if complete and samples and gradients and not start else "PARTIAL"
    return dict(metrics=metrics, status=status, log=str(path), run_id=manifest["run_id"],
                reason="" if status == "PASS" else "Partial trajectory or missing update/gradient/final evidence")


def restore(previous, target, contract):
    from nanochat.checkpoint_manager import find_last_step
    if read(previous / "stability-contract.json") != contract:
        raise ValueError("Incompatible dataset, tokenizer, training contract, seed or source")
    source = previous / "base_checkpoints/stability"
    step, rejected = find_last_step(source, purpose="resume", return_details=True)
    if not 0 < step < contract["train_steps"]:
        raise ValueError("No intermediate recoverable update")
    meta = read(source / f"meta_{step:06d}.json")
    if meta["optimizer_ranks"] != [0] or meta["tokenizer"]["sha256"] != contract["tokenizer"]:
        raise ValueError("Checkpoint topology or tokenizer mismatch")
    (target / "tokenizers").mkdir(parents=True)
    for name in (f"meta_{step:06d}.json", f"model_{step:06d}.pt", f"optim_{step:06d}_rank0.pt",
                 f"tokenizers/{contract['tokenizer']}.json"):
        shutil.copyfile(source / name, target / name)
    if find_last_step(target, purpose="resume") != step:
        raise ValueError("Copied checkpoint could not be verified")
    save(target.parent.parent / "recovery.json", dict(step=step, rejected=rejected,
                                                     checkpoint_id=meta["checkpoint_id"]))
    return step


def launch(ctx, checks):
    from nanochat.checkpoint_manager import find_last_step
    from nanochat.run_identity import RunRecorder

    directory = ctx.output / "base_checkpoints/stability"
    contract = {k: getattr(ctx, k) for k in ("source", "seed", "device", "profile", "dtype", "backend",
                                              "train_steps", "depth", "train_length", "save_every")}
    contract.update(dataset=digest(checks["dataset"]), tokenizer=checks["tokenizer"]["sha256"])
    save(ctx.output / "stability-contract.json", contract)
    args = ["scripts.base_train", "--run=dummy", f"--device-type={ctx.device}",
            f"--dataset-path={ctx.dataset}", f"--attention-backend={ctx.backend}",
            f"--compute-dtype={DTYPES[ctx.dtype]}", "--model-tag=stability", "--device-batch-size=1",
            f"--total-batch-size={2 * ctx.train_length}", f"--max-seq-len={ctx.train_length}",
            f"--depth={ctx.depth}", "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
            "--window-pattern=L", "--ffn-align=64", "--embedding-precision=C",
            f"--model-seed={ctx.seed}", f"--data-shuffle-seed={ctx.seed}",
            f"--num-iterations={ctx.train_steps}", f"--warmup-steps={min(40, ctx.train_steps // 4)}",
            f"--save-every={ctx.save_every}", f"--eval-every={ctx.save_every}",
            f"--eval-tokens={ctx.train_length * 4}", "--core-metric-every=-1", "--sample-every=-1"]
    if ctx.recover:
        args.append(f"--resume-from-step={restore(ctx.recover, directory, contract)}")
    tokenizer = ctx.output / "tokenizer"
    tokenizer.mkdir()
    for name in ("tokenizer.json", "token_bytes.pt"):
        if (ctx.tokenizer / name).exists():
            shutil.copyfile(ctx.tokenizer / name, tokenizer / name)
    from nanochat.tokenizer import RustBPETokenizer
    RustBPETokenizer.from_directory(tokenizer, expected_sha256=contract["tokenizer"])
    original = RunRecorder.log
    violations = []

    def observe(self, event, *, step=None, **fields):
        original(self, event, step=step, **fields)
        if event == "update":
            try:
                examine(fields, ctx.max_loss)
                preflight.check_resources(ctx)
            except (ValueError, RuntimeError, OSError) as exc:
                violations.append({"step": step, "reason": str(exc)})
                save(ctx.output / "stop.json", dict(violations=violations))
                os.kill(os.getpid(), signal.SIGTERM)  # BASE commits at its next safe boundary.

    save(ctx.output / "command.json", {"argv": args})
    env = dict(NANOCHAT_BASE_DIR=str(ctx.output), NANOCHAT_DATASET_SHA256=contract["dataset"],
               NANOCHAT_MEASURE_CUDA="1", NANOCHAT_AUDIT_TENSORS="1")
    with patch.dict(os.environ, env), patch.object(sys, "argv", args), patch.object(RunRecorder, "log", observe):
        runpy.run_module("scripts.base_train", run_name="__main__")
    if violations:
        return dict(status="FAIL", metrics={}, violations=violations, reason="Stopped by update guard")
    if find_last_step(directory, purpose="resume") != ctx.train_steps:
        raise ValueError("Missing verified final checkpoint")
    logs = list(directory.glob("run_records/*/*/events.jsonl"))
    if len(logs) != 1:
        raise ValueError("Expected one isolated BASE attempt")
    return analyze(logs[0], max_loss=ctx.max_loss, expected=ctx.train_steps)


def run(ctx):
    if ctx.events:
        return analyze(ctx.events, max_loss=ctx.max_loss, expected=ctx.train_steps)
    if not ctx.start_training:
        return dict(status="NOT VERIFIED", metrics={},
                    reason="Provide --events for read-only analysis or explicitly opt into --start-training")
    if not ctx.formal or not ctx.dataset or not ctx.tokenizer or ctx.checkpoint:
        raise ValueError("Formal stability requires a local dataset and tokenizer, no initial checkpoint")
    checks = preflight.run(ctx)
    save(ctx.output / "preflight.json", checks)
    if checks["status"] != "PASS":
        return checks
    return launch(ctx, checks)
