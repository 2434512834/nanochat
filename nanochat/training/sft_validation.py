"""Validate SFT training budgets and final evaluation evidence without loading a trainer."""

import math
from pathlib import Path

ADMITTED_DATA_POLICY = "admitted-examples-v2"
STEP_DATA_POLICY = "optimizer-steps-v2"


def validate_data_budget_policy(policy, iterations):
    if policy not in (STEP_DATA_POLICY, ADMITTED_DATA_POLICY):
        raise ValueError("Unsupported SFT data budget policy")
    if (
        type(iterations) is not int
        or iterations == 0
        or iterations < -1
        or (policy == STEP_DATA_POLICY) != (iterations > 0)
    ):
        raise ValueError("SFT data budget policy differs from its training horizon")


def validation_rejection(metrics, min_examples, min_targets, min_task_examples, expected_tasks):
    if metrics.get("coverage_verified") is not True:
        return "coverage_unverified"
    if type(metrics.get("evaluated_examples")) is not int or metrics["evaluated_examples"] < min_examples:
        return "too_few_examples"
    if type(metrics.get("valid_targets")) is not int or metrics["valid_targets"] < min_targets:
        return "too_few_targets"
    task_counts = metrics.get("task_counts") or {}
    if not isinstance(task_counts, dict) or any(
        type(task_counts.get(task)) is not int or task_counts[task] < min_task_examples for task in expected_tasks
    ):
        return "missing_task_coverage"
    return None


def validate_sft_final_eval_report(report, step, checkpoint_id, *, metadata, require_qualified=False):
    if (
        not isinstance(report, dict)
        or type(report.get("step")) is not int
        or report["step"] != step
        or not isinstance(checkpoint_id, str)
        or not checkpoint_id
        or report.get("checkpoint_id") != checkpoint_id
    ):
        raise ValueError("SFT final evaluation report belongs to a different checkpoint")
    protocol = metadata.get("sft_eval_protocol")
    if not isinstance(protocol, dict) or protocol.get("version") != 3:
        raise ValueError("Unsupported SFT final evaluation protocol; expected version 3")
    resume = metadata.get("sft_resume") or {}
    expected = resume.get("data_fingerprint")
    if not isinstance(expected, str) or not expected or report.get("evaluation_data_fingerprint") != expected:
        raise ValueError("SFT final evaluation belongs to different validation data")
    status = report.get("status")
    if status not in (
        "complete",
        "early_stopped",
        "evaluation_unqualified",
        "evaluation_failed",
    ):
        raise ValueError("SFT final evaluation has no valid completion status")
    if status == "evaluation_failed":
        if require_qualified:
            raise ValueError("SFT final evaluation failed")
        if not isinstance(report.get("error"), str) or not report["error"]:
            raise ValueError("SFT final evaluation failure has no error details")
        return
    if not isinstance(report.get("chatcore"), dict) or any(
        name not in report or (report[name] is not None and not isinstance(report[name], dict))
        for name in ("validation", "test")
    ):
        raise ValueError("SFT final evaluation report is incomplete")

    def valid_metrics(metrics):
        return (
            isinstance(metrics, dict)
            and type(metrics.get("bpb")) in (int, float)
            and 0 <= metrics["bpb"] < math.inf
            and all(type(metrics.get(key)) is int and metrics[key] > 0 for key in ("valid_targets", "valid_bytes"))
        )

    val = report["validation"]
    qualification = val.get("qualification") if isinstance(val, dict) else None
    if (
        not valid_metrics(val)
        or not isinstance(qualification, dict)
        or type(qualification.get("accepted")) is not bool
    ):
        raise ValueError("SFT final validation needs finite BPB, positive counts and qualification evidence")
    qualified = qualification["accepted"]
    if qualified != (status in ("complete", "early_stopped")):
        raise ValueError("SFT final evaluation status differs from its qualification")
    config = resume.get("config", {})
    thresholds = [config.get(name) for name in ("min_val_examples", "min_val_targets", "min_val_task_examples")]
    expected_tasks = protocol.get("validation_tasks")
    if (
        any(type(value) is not int or value < 1 for value in thresholds)
        or not isinstance(expected_tasks, list)
        or not expected_tasks
        or any(not isinstance(task, str) or not task for task in expected_tasks)
        or sorted(set(expected_tasks)) != expected_tasks
    ):
        raise ValueError("SFT final evaluation has no valid checkpoint qualification policy")
    rejection = validation_rejection(val, *thresholds, expected_tasks)
    if qualified != (rejection is None):
        raise ValueError("SFT final validation qualification conflicts with scored coverage")
    if qualified and (
        set(val["task_counts"]) - set(expected_tasks) or sum(val["task_counts"].values()) != val["evaluated_examples"]
    ):
        raise ValueError("SFT final validation task counts disagree with distinct examples")
    if require_qualified and not qualified:
        raise ValueError("SFT final validation did not qualify")
    if status == "evaluation_unqualified":
        return
    if status == "early_stopped":
        early_stop = resume.get("early_stop_state") or {}
        if early_stop.get("stopped") is not True or early_stop.get("last_evaluation_step") != step:
            raise ValueError("SFT final evaluation lacks evidence of qualified early stopping")
    elif type(resume.get("lr_total_steps")) is not int or resume["lr_total_steps"] != step:
        raise ValueError("SFT final evaluation does not match the planned update budget")
    if protocol.get("test_steps", 0) and not valid_metrics(report["test"]):
        raise ValueError("SFT final evaluation is missing required test metrics")
    if protocol.get("chatcore_required"):
        chatcore = report["chatcore"]
        tasks = chatcore.get("tasks")
        if (
            not isinstance(tasks, dict)
            or not tasks
            or any(
                type(chatcore.get(key)) not in (int, float) or not math.isfinite(chatcore[key])
                for key in ("overall", "categorical")
            )
            or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in tasks.values())
        ):
            raise ValueError("SFT final evaluation is missing required ChatCORE metrics")


def read_final_report(path: Path, step: int, metadata: dict) -> dict | None:
    """Return None only for an absent report. Reject malformed or stale evidence."""
    from nanochat.training_routes.admission import parse_training_row

    if not path.is_file():
        return None
    report = parse_training_row(path.read_bytes())
    validate_sft_final_eval_report(report, step, metadata["checkpoint_id"], metadata=metadata)
    return report


def validate_sft_context_length(effective: int, checkpoint_capacity: int) -> None:
    """A shorter SFT row fits an existing model's attention and RoPE capacity."""
    if (type(effective) is not int or type(checkpoint_capacity) is not int
            or not 1 <= effective <= checkpoint_capacity):
        raise ValueError(
            f"effective max_seq_len must be between 1 and checkpoint model context "
            f"{checkpoint_capacity}, got {effective}"
        )
