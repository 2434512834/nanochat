"""CPU control-flow regressions for the four-step BASE restart and overflow incidents."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import torch

from nanochat.exposure_audit import rank_database_path
import test_base_four_step_resume as replay


# Run in the training child only. Observe, but do not replace, eager execution or
# overflow detection. A fault only changes the first gradient of the given attempt.
_FAULTS = r"""
from contextlib import contextmanager
import nanochat.common as common

step_index = int(os.environ["BEGIN_AT"])
attempt = 0
in_eager = False
faults = json.loads(os.environ["OVERFLOW_PLAN"])
set_stance = torch.compiler.set_stance
check = common.unscale_and_check_overflow
observed_step = MuonAdamW.step

@contextmanager
def track_stance(stance, *args, **kwargs):
    global in_eager
    previous = in_eager
    with set_stance(stance, *args, **kwargs):
        in_eager = stance == "force_eager"
        try:
            yield
        finally:
            in_eager = previous

def inject(scaler, optimizer, **kwargs):
    global attempt
    bad = attempt < faults[step_index]
    attempt += 1
    grad = next(p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None)
    assert torch.isfinite(grad).all()
    if bad:
        grad[(0,) * grad.ndim] = float("inf")
    overflow = check(scaler, optimizer, **kwargs)
    assert overflow == bad
    return overflow

def checked_step(self, *args, **kwargs):
    global step_index, attempt
    assert in_eager
    assert attempt == 1 + faults[step_index]
    result = observed_step(self, *args, **kwargs)
    attempt = 0
    step_index += 1
    return result

torch.compiler.set_stance = track_stance
common.unscale_and_check_overflow = inject
MuonAdamW.step = checked_step
"""

# The production CPU policy only allows FP32. Exercise real CPU FP16 kernels
# and a matching scaler in this child without weakening checkpoint validation.
_CPU_ENTRY = """
resolve = common.resolve_precision_policy
def cpu_fp16(device, requested=None, *, strict_fp32=False):
    if torch.device(device).type == "cpu" and requested == "float16" and not strict_fp32:
        return common.PrecisionPolicy(torch.device(device), "float16", torch.float16,
                                      False, False, "CPU FP16 overflow test")
    return resolve(device, requested, strict_fp32=strict_fp32)
common.resolve_precision_policy = cpu_fp16
class CPUScaler(torch.amp.GradScaler):
    def __init__(self):
        super().__init__("cpu", init_scale=1024.)

    def update(self, new_scale=None):
        # The no-fault control must compute each successful backward at the
        # same FP16 scale. A smaller scale changes subnormal rounding.
        if "REFERENCE_RETRIES" in os.environ:
            plan = json.loads(os.environ["REFERENCE_RETRIES"])
            new_scale = 1024. / 2**sum(plan[:step_index + 1])
        super().update(new_scale)
torch.amp.GradScaler = CPUScaler
runpy.run_module('scripts.base_train', run_name='__main__')
"""


def _ledger(root):
    db = rank_database_path(root / "audit", 0)
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as connection:
        steps = connection.execute("SELECT step FROM committed_steps ORDER BY step").fetchall()
        rows = connection.execute(
            "SELECT * FROM exposures ORDER BY step,micro_step,document_index"
        ).fetchall()
        updated = connection.execute(
            "SELECT step,attempt,sum(supervised_tokens) FROM stage_events "
            "WHERE stage='updated' GROUP BY step,attempt ORDER BY step,attempt"
        ).fetchall()
    connection.close()
    return steps, rows, updated


def test_base_overflow_restart_never_double_commits_or_changes_muon(tmp_path, monkeypatch):
    full, part, args = replay._prepare(tmp_path, monkeypatch, replay._OBSERVE + _FAULTS)
    args.extend(["--compute-dtype=float16", "--cuda-graph=off", "--max-fp16-retries=2"])
    start = "runpy.run_module('scripts.base_train', run_name='__main__')"
    assert replay.base._RUN_BASE.count(start) == 1
    runner = replay.base._RUN_BASE.replace(start, _CPU_ENTRY)

    def run(root, plan, *, resume=0, stop=False, strict=True, error=None, reference=None):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NANOCHAT_BASE_DIR=str(root),
                   NANOCHAT_STRICT_REPLAY=str(int(strict)), NANOCHAT_OFFLINE="1",
                   OMP_NUM_THREADS="1", WANDB_MODE="disabled", TORCH_COMPILE_DISABLE="1",
                   OVERFLOW_PLAN=json.dumps(plan), BEGIN_AT=str(resume))
        for k in ("NANOCHAT_DTYPE", "NANOCHAT_DATASET_DIR", "NANOCHAT_TEST_SIGNAL_AFTER_UPDATE"):
            env.pop(k, None)
        env.pop("REFERENCE_RETRIES", None)
        if reference is not None:
            env["REFERENCE_RETRIES"] = json.dumps(reference)
        if stop:
            env["EXIT_AT_TWO"] = "1"
        flags = [*args, f"--exposure-audit-dir={root / 'audit'}"]
        if resume:
            flags.append(f"--resume-from-step={resume}")
        result = subprocess.run([sys.executable, "-c", runner, *flags], env=env, text=True,
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=150)
        message = result.stdout[-900:] + result.stderr[-1900:]
        if error:
            assert result.returncode != 0 and error in message, message
        else:
            assert result.returncode == 0, message

    def directory(root):
        return root / "base_checkpoints" / "trajectory"

    def state(root, step):
        return replay.checkpoints.load_checkpoint_with_tokenizer(
            directory(root), step, torch.device("cpu"), load_optimizer=True
        )

    plan = [0, 1, 2, 0]
    run(full, [0] * 4, reference=plan)
    run(part, plan, stop=True)
    assert replay.checkpoints.find_last_step(directory(part), purpose="resume") == 2
    saved = state(part, 2)
    assert saved[2]["optimization_run"]["status"] == "signal_stopped"
    assert saved[2]["amp_scaler"]["scale"] == 512
    committed = _ledger(part)
    assert committed[0] == [(0,), (1,)]
    run(part, plan, resume=2, strict=False, error="NANOCHAT_STRICT_REPLAY must match")
    run(part, [0, 1, 3, 0], resume=2, error="overflow persisted after whole-window retries")
    assert _ledger(part) == committed
    assert not (part / "observed-3.pt").exists()
    assert replay.checkpoints.find_last_step(directory(part), purpose="resume") == 2
    replay._exact(saved[:2], state(part, 2)[:2])
    run(part, plan, resume=2)
    steps, rows, updates = _ledger(part)
    assert steps == [(0,), (1,), (2,), (3,)]
    assert rows == _ledger(full)[1] and rows
    total = 0
    preflights = {full: [], part: []}
    for i, attempts in enumerate(plan, 1):
        a, b = [json.loads((root / f"observed-{i}.json").read_bytes()) for root in (full, part)]
        inputs = a.pop("consumed")
        assert len(inputs) == 2
        replay._exact(b.pop("consumed"), inputs * (1 + attempts))
        replay._exact(a, b)
        total += a["valid_targets"]
        assert updates[i-1] == (i-1, attempts, a["valid_targets"])
        grads = [torch.load(root / f"observed-{i}.pt", map_location="cpu", weights_only=True)
                 for root in (full, part)]
        replay._exact(*grads)
        left, right = state(full, i), state(part, i)
        replay._exact(left[:2], right[:2])
        # Resolve each per-process preflight before comparing training policies.
        # Only the launch-specific name and timestamp may vary between runs.
        policies = []
        for root, checkpoint in ((full, left), (part, right)):
            policy = checkpoint[2]["training_policy"]
            report = policy["attention_preflight"]
            path = directory(root) / "attention_preflight" / report["file"]
            replay._exact(report, json.loads(path.read_bytes()))
            preflights[root].append((report["file"], report["timestamp"]))
            stable = {k: v for k, v in report.items() if k not in ("timestamp", "file")}
            policies.append(dict(policy, attention_preflight=stable))
        replay._exact(*policies)
        for key in ("dataloader", "training_schedule", "optimizer_group_initial_lrs", "val_bpb"):
            replay._exact(left[2][key], right[2][key])
        for key in ("torch_rng_states", "cumulative_data_metrics", "source_supervised_tokens"):
            replay._exact(left[2]["loop_state"][key], right[2]["loop_state"][key])
        loop = right[2]["loop_state"]
        assert loop["total_overflows"] == sum(plan[:i])
        assert loop["cumulative_data_metrics"]["supervised_tokens"] == total
        assert right[2]["amp_scaler"]["scale"] == 1024 / 2**sum(plan[:i])
    assert len(updates) == 4 and total > 0
    assert len(set(preflights[full])) == 1
    one, two, three, four = preflights[part]
    assert one == two and three == four and two[0] != three[0]
    assert preflights[full][0][0] not in {one[0], three[0]}
