import pytest
import json

from scripts.chat_sft_core import advance_early_stopping, initial_early_stop_state
from scripts.chat_sft_core import update_objective_ema


def test_objective_ema_legacy_start_and_resume():
    state, first = update_objective_ema({}, 3., .9)
    assert first == pytest.approx(3.)
    state, second = update_objective_ema(json.loads(json.dumps(state)), 1., .9)
    assert state["updates"] == 2
    assert second == pytest.approx((.9 * 3 + 1) / 1.9)


def test_secondary_regression_warns_even_on_bpb_improvement():
    first = dict(metrics(1.), target_ce=2., answer_target_ce=.4, assistant_end_accuracy=.9, weighted_loss=.6)
    state, _ = advance_early_stopping(initial_early_stop_state(), 0, first, **POLICY)
    second = dict(metrics(.95), target_ce=1.9, answer_target_ce=.5, assistant_end_accuracy=.8, weighted_loss=.7)
    state, verdict = advance_early_stopping(json.loads(json.dumps(state)), 1, second, **POLICY)
    assert set(verdict["regressions"]) == {"answer_target_ce", "assistant_end_accuracy", "weighted_loss"}
    assert verdict["improved"] and not state["stopped"]


POLICY = dict(
    patience=2, min_delta=0.01, min_examples=4, min_targets=20,
    min_task_examples=2, expected_tasks={"MMLU", "GSM8K"},
)


def metrics(bpb, *, examples=4, targets=20, tasks=None, verified=True):
    return {
        "bpb": bpb, "evaluated_examples": examples, "valid_targets": targets,
        "coverage_verified": verified,
        "task_counts": tasks if tasks is not None else {"MMLU": 2, "GSM8K": 2},
    }


def test_resume_one_eligible_check_before_stop():
    policy = dict(POLICY, patience=3)
    state = initial_early_stop_state()
    for step in range(3):
        state, _ = advance_early_stopping(state, step, metrics(1.), **policy)
    assert not state["stopped"] and state["bad_evaluations"] == 2
    state, _ = advance_early_stopping(json.loads(json.dumps(state)), 3, metrics(1.), **policy)
    assert state["stopped"]


def test_early_stopping_counts_only_qualified_unique_evaluations():
    state = initial_early_stop_state()
    state, verdict = advance_early_stopping(state, 0, metrics(1.0), **POLICY)
    assert verdict["improved"] and state["best_step"] == 0
    state, verdict = advance_early_stopping(state, 1, metrics(0.9, examples=1), **POLICY)
    assert verdict["reason"] == "too_few_examples"
    assert state["best_step"] == 0 and state["bad_evaluations"] == 0
    state, verdict = advance_early_stopping(state, 2, metrics(0.9, tasks={"MMLU": 4}), **POLICY)
    assert state["ineligible_streak"] == 2
    assert verdict["reason"] == "missing_task_coverage"
    state, verdict = advance_early_stopping(state, 3, metrics(0.995), **POLICY)
    assert state["ineligible_streak"] == 0
    assert not verdict["improved"] and state["bad_evaluations"] == 1
    resumed = dict(state)
    resumed, verdict = advance_early_stopping(resumed, 3, metrics(0.8), **POLICY)
    assert verdict["reason"] == "already_counted"
    assert resumed["best_bpb"] == 1.0
    resumed, verdict = advance_early_stopping(resumed, 4, metrics(0.98), **POLICY)
    assert verdict["improved"] and resumed["best_step"] == 4
    assert resumed["bad_evaluations"] == 0
    resumed, _ = advance_early_stopping(resumed, 5, metrics(0.975), **POLICY)
    resumed, verdict = advance_early_stopping(resumed, 6, metrics(0.973), **POLICY)
    assert verdict["reason"] == "patience_exhausted" and resumed["stopped"]


def test_early_stopping_rejects_nonfinite_and_unverified_metrics():
    state = initial_early_stop_state()
    state, verdict = advance_early_stopping(state, 0, metrics(1.0, verified=False), **POLICY)
    assert verdict["reason"] == "coverage_unverified"
    assert state["best_step"] is None
    with pytest.raises(ValueError, match="finite"):
        advance_early_stopping(state, 1, metrics(float("nan")), **POLICY)


def test_final_evaluation_never_consumes_patience_but_can_improve():
    policy = dict(POLICY, patience=2)
    state, _ = advance_early_stopping(initial_early_stop_state(), 0, metrics(1.), **policy)
    state, _ = advance_early_stopping(state, 1, metrics(1.), **policy)
    terminal, verdict = advance_early_stopping(state, 2, metrics(1.), final=True, **policy)
    assert terminal["bad_evaluations"] == 1 and not terminal["stopped"]
    assert verdict["accepted"] and verdict["reason"] == "accepted"
    best, verdict = advance_early_stopping(state, 2, metrics(.5), final=True, **policy)
    assert verdict["improved"] and best["best_step"] == 2


@pytest.mark.parametrize("steps, status", [(1, "complete"), (-1, "complete"), (2, "early_stopped")])
def test_final_validation_cannot_turn_a_completed_schedule_into_early_stop(tmp_path, monkeypatch, steps, status):
    from dataclasses import asdict

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from nanochat.checkpoint_manager import save_checkpoint
    from test_lr_policy import _model, _tokenizer
    import test_sft_trajectory as trajectory

    monkeypatch.setattr(trajectory, "_RUN_SFT", trajectory._RUN_SFT.replace(
        "import torch", "import torch\nimport nanochat.run_identity as identity\nidentity._git_revision = lambda _: None",
    ))

    tokenizer = _tokenizer()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(142)
        model = _model(tokenizer)
    save_checkpoint(tmp_path / "base_checkpoints" / "trajectory", 0, model.state_dict(), None, {
        "model_config": asdict(model.config), "base_lr_scale": 0.03125, "training_schedule": {"total_batch_size": 512},
        "optimizer_lr_policy": {"version": 2, "smear_scalar_lr_ratio": .4},
    }, tokenizer=tokenizer)
    dataset = tmp_path / "data"
    for split in ("train", "val"):
        folder = dataset / split
        folder.mkdir(parents=True)
        row = {"text": f"row {split}", "turns": [f"question {split}", "answer"]}
        pq.write_table(pa.Table.from_pylist([row]), folder / "tiny.parquet")
    args = ["--device-type=cpu", "--attention-backend=sdpa", "--model-tag=trajectory",
            "--model-step=0", f"--sft-dataset-path={dataset}", "--max-seq-len=32",
            "--device-batch-size=1", "--total-batch-size=32", f"--num-iterations={steps}",
            "--eval-every=1", "--eval-tokens=32", "--chatcore-every=-1", "--save-every=1",
            "--early-stop-patience=1", "--early-stop-min-delta=1000",
            "--load-optimizer=0", "--min-val-examples=1", "--min-val-targets=1",
            "--min-val-task-examples=1"]
    result = trajectory._run(args, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    events = [json.loads(line) for path in tmp_path.rglob("events.jsonl")
              for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(e["step"], e["status"]) for e in events if e["event"] == "finished"] == [(1, status)]
    report = json.loads(next(tmp_path.rglob("sft_eval_000001.json")).read_bytes())
    expected = "patience_exhausted" if status == "early_stopped" else "accepted"
    assert report["validation"]["qualification"]["reason"] == expected
