"""Run one low-VRAM Nanochat precision arm and checkpoint it independently."""

import argparse
import json
import math
import os
import subprocess
import time
import traceback
from pathlib import Path

import torch

from .dataset import batch, load, sha
from .evidence import read, terminal_boundary, validate_result
from .evaluate import evaluate, fixed_offsets
from .optimizer import make_optimizer
from .precision import build_model, storage


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint(path, model, optimizer, sampler, step, history, identity, *, report=None):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "sampling_rng": sampler.get_state(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(), "step": step, "history": history,
                "identity": identity, "report": report}, temporary)
    temporary.replace(path)


def restore(path, model, optimizer, sampler, identity, *, report=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != identity:
        raise ValueError("Checkpoint experiment identity differs")
    if any(value.dtype != state["model"][name].dtype for name, value in model.state_dict().items()):
        raise ValueError("Checkpoint model dtype differs")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    sampler.set_state(state["sampling_rng"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    if report is not None and state.get("report") is not None:
        report.update(state["report"])
    return state["step"], state["history"]


def gpu_utilization():
    try:
        reply = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=utilization.gpu",
                                         "--format=csv,noheader,nounits"], text=True, timeout=2)
        return int(reply.strip())
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def norms(parameters, before):
    with torch.no_grad():
        old = torch.cat([v.flatten().float() for v in before])
        now = torch.cat([p.detach().flatten().float() for p in parameters])
        delta = now - old
        active = torch.cat([(p.grad != 0).flatten() if p.grad is not None
                            else torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
                            for p in parameters])
        grad = torch.cat([p.grad.flatten().float() for p in parameters if p.grad is not None])
        total = active.sum().item()
        return {"zero_update_ratio": (delta == 0).float().mean().item(),
                "zero_update_nonzero_grad_ratio": ((delta == 0) & active).sum().item() / max(total, 1),
                "gradient_norm": grad.norm().item(), "update_norm": delta.norm().item(),
                "weight_norm": now.norm().item()}


def assert_finite(values, label):
    checks = torch.stack([torch.stack((torch.isnan(v).any(), torch.isinf(v).any())) for v in values])
    flags = checks.any(dim=0).tolist()
    if any(flags):
        raise FloatingPointError(f"{label}: nan={flags[0]}, inf={flags[1]}")


def run(cfg, data_dir, run_dir, arm, *, resume=False, gpu="cuda:0"):
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = run_dir / "result.json"
    if report_path.exists() and not resume:
        raise FileExistsError(report_path)
    report = {"arm": arm, "status": "running", "nan_events": 0, "inf_events": 0,
              "parameter_anomaly_events": 0, "loss_spikes": 0, "steps": 0, "history": [],
              "model_config": cfg, "lr_scale": cfg["arms"][arm][0],
              "sr": cfg["arms"][arm][1], "platform": {"torch": str(torch.__version__),
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(gpu)}}
    report["optimizer_arithmetic"] = "native" if arm == "A" else cfg.get("optimizer_arithmetic", "fp32")
    phase = "initialization"
    step = 0
    try:
        device = torch.device(gpu)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Use CUDA_VISIBLE_DEVICES to select exactly one experimental GPU")
        torch.cuda.set_device(device)
        train, val = load(data_dir)
        assert (len(train), len(val)) == (cfg["train_tokens"], cfg["val_tokens"])
        report["data"] = json.loads((data_dir / "metadata.json").read_text())
        identity = {"data": sha(data_dir / "metadata.json"), "arm": arm, "config": cfg}
        report["identity"] = identity
        train_eval, val_eval = fixed_offsets(train, val, cfg)
        sampler = torch.Generator().manual_seed(cfg["seed"])
        model = build_model(cfg, device, arm == "A")
        optimizer = make_optimizer(model, cfg, arm)
        parameters = list(model.parameters())
        report["initial_lr_by_group"] = [{"kind": g["kind"], "lr": g["lr"]}
                                         for g in optimizer.param_groups]
        report["memory_baseline_bytes"] = torch.cuda.memory_allocated(device)
        report["memory_method"] = "CUDA live tensors; forward-peak-minus-pre-forward is an activation/workspace proxy"
        history = report["history"]
        latest = run_dir / "latest.pt"
        if resume:
            snapshot = {}
            step, history = restore(latest, model, optimizer, sampler, identity, report=snapshot)
            if snapshot.get("identity") == identity and snapshot.get("steps") == step:
                report.update(snapshot, status="running")
            elif report_path.is_file():
                old_report = read(report_path)
                if old_report.get("identity") == identity and old_report.get("steps") == step:
                    report.update(old_report, status="running")
            report["history"] = history
        else:
            history.append({"step": 0, "train_loss": evaluate(model, train, train_eval, cfg, device),
                            "validation_loss": evaluate(model, val, val_eval, cfg, device)})
        best_row = min((row for row in history if "validation_loss" in row),
                       key=lambda row: row["validation_loss"])
        best_val, best_step = best_row["validation_loss"], best_row["step"]
        delta = cfg["context"]
        batches = cfg["batch"]
        target = cfg["steps"]
        end = cfg["extension_steps"]
        if step >= target:
            target, report["overfit_at_3000"] = terminal_boundary(cfg, history)
            report["step_3000"] = next(row for row in history if row["step"] == cfg["steps"])
            if step == target:
                report.update(steps=step, best_validation_loss=best_val, best_step=best_step,
                              final_validation_loss=history[-1]["validation_loss"],
                              final_train_loss=history[-1].get("train_loss"))
        elapsed = 0.0
        timed_tokens = 0
        prior_wall = report.get("wall_seconds", 0.)
        prior_step_seconds = report.get("timed_step_seconds", 0.)
        prior_timed_tokens = report.get("timed_tokens", 0)
        elapsed_total_start = time.monotonic()
        activation_peak = report.get("activation_forward_proxy_bytes", 0)
        peak = report.get("peak_training_allocated_bytes", 0)
        recent_loss = None
        while step < target:
            step += 1
            phase = "data"
            starts = torch.randint(len(train) - delta, (batches,), generator=sampler)
            x, y = batch(train, starts, delta, device)
            monitor = step == 1 or step == target or step % cfg["train_every"] == 0
            phase = "forward"
            optimizer.zero_grad(set_to_none=True)
            if monitor:
                before_alloc = torch.cuda.memory_allocated(device)
                before = [p.detach().clone() for p in parameters]
            torch.cuda.reset_peak_memory_stats(device)
            started = time.monotonic()
            loss = model(x, y)
            if monitor:
                activation_peak = max(activation_peak, torch.cuda.max_memory_allocated(device)
                                      - before_alloc - sum(p.nbytes for p in before))
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"loss: nan={math.isnan(loss_value)}, inf={math.isinf(loss_value)}")
            if recent_loss is not None and loss_value > recent_loss * 2 + 0.5:
                report["loss_spikes"] += 1
            recent_loss = loss_value if recent_loss is None else 0.98 * recent_loss + 0.02 * loss_value
            phase = "backward"
            loss.backward()
            gradients = [p.grad for p in parameters if p.grad is not None]
            if arm != "A":
                # Native A validates gradients internally; the adapter needs its own guard.
                if not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all()):
                    assert_finite(gradients, "gradient")
                optimizer.measure_sr = monitor and optimizer.sr
            phase = "optimizer"
            optimizer.step()
            if arm != "A" and not bool(optimizer.valid):
                assert_finite([*parameters, *(v for s in optimizer.state.values()
                                for v in s.values() if isinstance(v, torch.Tensor))], "stored parameter/state")
                raise FloatingPointError("optimizer candidate outside finite BF16 range")
            torch.cuda.synchronize(device)
            duration = time.monotonic() - started
            if step > 10:
                elapsed += duration
                timed_tokens += batches * delta
            peak = max(peak, torch.cuda.max_memory_allocated(device))
            row = {"step": step}
            if monitor:
                phase = "diagnostics"
                row |= {"batch_loss": loss_value, **norms(parameters, before)}
                del before
                report["storage"] = storage(model, optimizer, arm != "A")
                assert_finite(parameters, "stored parameter")
                assert_finite([v for s in optimizer.state.values()
                               for v in s.values() if isinstance(v, torch.Tensor)], "stored optimizer state")
                if arm != "A" and optimizer.measure_sr:
                    inexact, farther, expected_units, invalid = optimizer.sr_counts.tolist()
                    sr_direction = "adjacent" if cfg.get("optimizer_arithmetic") == "bf16" else "farther_from_zero"
                    row["sr_writeback"] = {"inexact": inexact, sr_direction: farther,
                                           "expected_farther": expected_units / 65536, "invalid": invalid}
                row["train_loss"] = evaluate(model, train, train_eval, cfg, device)
            if step % cfg["val_every"] == 0 or step == target:
                phase = "validation"
                row["validation_loss"] = evaluate(model, val, val_eval, cfg, device)
                row["gpu_utilization_percent"] = gpu_utilization()
                if not math.isfinite(row["validation_loss"]):
                    raise FloatingPointError("validation produced non-finite loss")
                if row["validation_loss"] < best_val:
                    best_val, best_step = row["validation_loss"], step
                    checkpoint(run_dir / "best.pt", model, optimizer, sampler, step, [*history, row], identity)
            if len(row) > 1:
                history.append(row)
                print(arm, json.dumps(row), flush=True)
            if step == cfg["steps"]:
                train_loss = row["train_loss"]
                gap = row["validation_loss"] - train_loss
                report["overfit_at_3000"] = train_loss <= cfg["overfit_max_train_loss"] and gap >= cfg["overfit_min_gap"]
                report["step_3000"] = row
                if not report["overfit_at_3000"]:
                    target = end
            if "validation_loss" in row:
                phase = "checkpoint"
                total_elapsed = prior_step_seconds + elapsed
                total_timed_tokens = prior_timed_tokens + timed_tokens
                report.update(steps=step, best_validation_loss=best_val, best_step=best_step,
                              final_validation_loss=row["validation_loss"], final_train_loss=row.get("train_loss"),
                              peak_training_allocated_bytes=peak, activation_forward_proxy_bytes=activation_peak,
                              timed_step_seconds=total_elapsed, timed_tokens=total_timed_tokens,
                              tokens_per_second=total_timed_tokens / total_elapsed if total_elapsed else None,
                              mean_step_seconds=total_elapsed * batches * delta / total_timed_tokens if total_timed_tokens else None,
                              wall_seconds=prior_wall + time.monotonic() - elapsed_total_start)
                checkpoint(latest, model, optimizer, sampler, step, history, identity, report=report)
                write_json(report_path, report)
        report["status"] = "complete"
        validate_result(report, cfg, identity["data"], arm)
    except Exception as error:
        report.update(status="failed", failed_step=step, failed_phase=phase, error=str(error))
        report["nan_events"] += int("nan=True" in str(error))
        report["inf_events"] += int("inf=True" in str(error))
        report["parameter_anomaly_events"] += int(phase in {"diagnostics", "optimizer"})
        (run_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        write_json(report_path, report)


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cfg = json.loads(args.config.read_text())
    run(cfg, args.data, args.output, args.arm, resume=args.resume)


if __name__ == "__main__":
    cli()
