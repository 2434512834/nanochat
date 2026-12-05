"""Validation of BASE training loop state before resuming."""

import json

from nanochat.runtime.training_validation import (
    optional_finite_float,
    optional_nonempty_string as optional_resume_reason,
    require_bool as require_resume_bool,
    require_finite_float as require_resume_counter_number,
    require_int as require_resume_counter_int,
)


def optional_resume_counter_int(value, source, *, minimum=0):
    if value is None:
        return None
    return require_resume_counter_int(value, source, minimum=minimum)


def validate_base_resume_loop_state(
    meta_data,
    *,
    resume_step,
    expected_total_tokens,
    expected_total_flops,
    early_stop_patience,
    early_stop_min_delta,
    loss_spike_ratio,
    loss_spike_min_loss,
    loss_spike_action,
):
    """Validate every BASE loop field that changes resumed training semantics."""
    loop_state = meta_data.get("loop_state")
    if not isinstance(loop_state, dict):
        raise ValueError("BASE state/cursor resume requires a valid loop_state")

    attempted_updates = require_resume_counter_int(
        loop_state.get("attempted_update_count"),
        "BASE resume loop_state.attempted_update_count",
    )
    applied_updates = require_resume_counter_int(
        loop_state.get("applied_update_count"),
        "BASE resume loop_state.applied_update_count",
    )
    skipped_updates = require_resume_counter_int(
        loop_state.get("skipped_update_count"),
        "BASE resume loop_state.skipped_update_count",
    )
    if applied_updates != resume_step:
        raise ValueError(
            "BASE resume applied_update_count differs from the metadata step: "
            f"applied={applied_updates}, step={resume_step}"
        )
    if attempted_updates != applied_updates + skipped_updates:
        raise ValueError(
            "BASE resume update counters are inconsistent: "
            f"attempted={attempted_updates}, applied={applied_updates}, "
            f"skipped={skipped_updates}"
        )

    total_training_tokens_seen = require_resume_counter_int(
        loop_state.get("total_training_tokens_seen"),
        "BASE resume loop_state.total_training_tokens_seen",
    )
    if total_training_tokens_seen != expected_total_tokens:
        raise ValueError(
            "BASE resume total_training_tokens_seen differs from the applied-update schedule: "
            f"checkpoint={total_training_tokens_seen}, expected={expected_total_tokens}"
        )
    total_training_flops_seen = require_resume_counter_number(
        loop_state.get("total_training_flops_seen"),
        "BASE resume loop_state.total_training_flops_seen",
    )
    if total_training_flops_seen != expected_total_flops:
        raise ValueError(
            "BASE resume total_training_flops_seen differs from the applied-update schedule: "
            f"checkpoint={total_training_flops_seen}, expected={expected_total_flops}"
        )

    val_bpb = optional_finite_float(
        meta_data.get("val_bpb"),
        "BASE resume val_bpb",
    )
    min_val_bpb = optional_finite_float(
        loop_state.get("min_val_bpb"),
        "BASE resume loop_state.min_val_bpb",
    )
    best_step = optional_resume_counter_int(
        loop_state.get("best_step"),
        "BASE resume loop_state.best_step",
    )
    if best_step is not None and best_step > resume_step:
        raise ValueError("BASE resume best_step exceeds the completed metadata step")
    if (min_val_bpb is None) != (best_step is None):
        raise ValueError("BASE resume min_val_bpb and best_step must both be null or both be set")
    if val_bpb is not None and min_val_bpb is None:
        raise ValueError("BASE resume has val_bpb without a best-validation state")
    if val_bpb is not None and min_val_bpb is not None and min_val_bpb > val_bpb:
        raise ValueError("BASE resume min_val_bpb exceeds the most recent val_bpb")
    top_min_val_bpb = optional_finite_float(
        meta_data.get("min_val_bpb"),
        "BASE resume metadata min_val_bpb",
    )
    top_best_step = optional_resume_counter_int(
        meta_data.get("best_step"),
        "BASE resume metadata best_step",
    )
    if top_min_val_bpb != min_val_bpb or top_best_step != best_step:
        raise ValueError("BASE resume best-validation fields disagree with loop_state")

    early_stop_bad_evals = require_resume_counter_int(
        loop_state.get("early_stop_bad_evals"),
        "BASE resume loop_state.early_stop_bad_evals",
    )
    early_stop_triggered = require_resume_bool(
        loop_state.get("early_stop_triggered"),
        "BASE resume loop_state.early_stop_triggered",
    )
    stop_reason = optional_resume_reason(
        loop_state.get("stop_reason"),
        "BASE resume loop_state.stop_reason",
    )
    if early_stop_triggered != (stop_reason is not None):
        raise ValueError("BASE resume early_stop_triggered and stop_reason must be set together")
    early_stop_state = meta_data.get("early_stop")
    if not isinstance(early_stop_state, dict):
        raise ValueError("BASE resume checkpoint has no valid early_stop state")
    saved_early_stop_enabled = require_resume_bool(
        early_stop_state.get("enabled"),
        "BASE resume early_stop.enabled",
    )
    saved_early_stop_patience = require_resume_counter_int(
        early_stop_state.get("patience"),
        "BASE resume early_stop.patience",
        minimum=-1,
    )
    saved_early_stop_min_delta = require_resume_counter_number(
        early_stop_state.get("min_delta"),
        "BASE resume early_stop.min_delta",
    )
    saved_early_stop_bad_evals = require_resume_counter_int(
        early_stop_state.get("bad_evals"),
        "BASE resume early_stop.bad_evals",
    )
    saved_early_stop_triggered = require_resume_bool(
        early_stop_state.get("triggered"),
        "BASE resume early_stop.triggered",
    )
    saved_stop_reason = optional_resume_reason(
        early_stop_state.get("stop_reason"),
        "BASE resume early_stop.stop_reason",
    )
    if (
        saved_early_stop_enabled != (early_stop_patience >= 0)
        or saved_early_stop_patience != early_stop_patience
        or saved_early_stop_min_delta != early_stop_min_delta
    ):
        raise ValueError("BASE resume early-stop configuration differs from runtime")
    if (
        saved_early_stop_bad_evals != early_stop_bad_evals
        or saved_early_stop_triggered != early_stop_triggered
        or saved_stop_reason != stop_reason
    ):
        raise ValueError("BASE resume early-stop fields disagree with loop_state")

    smooth_train_loss = require_resume_counter_number(
        loop_state.get("smooth_train_loss"),
        "BASE resume loop_state.smooth_train_loss",
    )
    last_train_loss_ema = require_resume_counter_number(
        loop_state.get("last_train_loss_ema"),
        "BASE resume loop_state.last_train_loss_ema",
    )
    top_train_loss_ema = require_resume_counter_number(
        meta_data.get("train_loss_ema"),
        "BASE resume metadata train_loss_ema",
    )
    if top_train_loss_ema != last_train_loss_ema:
        raise ValueError("BASE resume train_loss_ema disagrees with loop_state")
    total_training_time = require_resume_counter_number(
        loop_state.get("total_training_time"),
        "BASE resume loop_state.total_training_time",
    )

    loss_spike_count = require_resume_counter_int(
        loop_state.get("loss_spike_count"),
        "BASE resume loop_state.loss_spike_count",
    )

    def validate_last_loss_spike(value, source):
        if loss_spike_count == 0:
            if value is not None:
                raise ValueError(f"{source} must be null when loss_spike_count is zero")
            return None
        if not isinstance(value, dict) or set(value) != {
            "step",
            "raw_loss",
            "baseline_loss",
            "ratio",
        }:
            raise ValueError(f"{source} must be a complete loss-spike record")
        spike_step = require_resume_counter_int(value.get("step"), f"{source}.step")
        if spike_step > resume_step:
            raise ValueError(f"{source}.step exceeds the completed metadata step")
        require_resume_counter_number(value.get("raw_loss"), f"{source}.raw_loss")
        require_resume_counter_number(value.get("baseline_loss"), f"{source}.baseline_loss")
        saved_ratio = require_resume_counter_number(value.get("ratio"), f"{source}.ratio")
        if saved_ratio <= 1.0 or saved_ratio != loss_spike_ratio:
            raise ValueError(f"{source}.ratio differs from the runtime loss-spike guard")
        return value

    last_loss_spike = validate_last_loss_spike(
        loop_state.get("last_loss_spike"),
        "BASE resume loop_state.last_loss_spike",
    )
    loss_spike_state = meta_data.get("loss_spike_guard")
    if not isinstance(loss_spike_state, dict):
        raise ValueError("BASE resume checkpoint has no valid loss_spike_guard state")
    saved_loss_spike_ratio = require_resume_counter_number(
        loss_spike_state.get("ratio"),
        "BASE resume loss_spike_guard.ratio",
    )
    saved_loss_spike_min_loss = require_resume_counter_number(
        loss_spike_state.get("minimum_loss"),
        "BASE resume loss_spike_guard.minimum_loss",
    )
    saved_loss_spike_action = loss_spike_state.get("action")
    if not isinstance(saved_loss_spike_action, str):
        raise ValueError("BASE resume loss_spike_guard.action must be a string")
    saved_loss_spike_count = require_resume_counter_int(
        loss_spike_state.get("count"),
        "BASE resume loss_spike_guard.count",
    )
    saved_last_loss_spike = validate_last_loss_spike(
        loss_spike_state.get("last"),
        "BASE resume loss_spike_guard.last",
    )
    if (
        saved_loss_spike_ratio != loss_spike_ratio
        or saved_loss_spike_min_loss != loss_spike_min_loss
        or saved_loss_spike_action != loss_spike_action
        or saved_loss_spike_count != loss_spike_count
        or json.dumps(saved_last_loss_spike, sort_keys=True, allow_nan=False)
        != json.dumps(last_loss_spike, sort_keys=True, allow_nan=False)
    ):
        raise ValueError("BASE resume loss-spike fields disagree with loop_state or runtime")

    return {
        "val_bpb": val_bpb,
        "min_val_bpb": min_val_bpb,
        "best_step": best_step,
        "early_stop_bad_evals": early_stop_bad_evals,
        "early_stop_triggered": early_stop_triggered,
        "stop_reason": stop_reason,
        "smooth_train_loss": smooth_train_loss,
        "last_train_loss_ema": last_train_loss_ema,
        "loss_spike_count": loss_spike_count,
        "last_loss_spike": last_loss_spike,
        "total_training_time": total_training_time,
        "total_training_tokens_seen": total_training_tokens_seen,
        "total_training_flops_seen": total_training_flops_seen,
        "attempted_update_count": attempted_updates,
        "applied_update_count": applied_updates,
        "skipped_update_count": skipped_updates,
    }
