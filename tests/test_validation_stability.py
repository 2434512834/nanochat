"""Exercise BASE event accounting with synthetic log records only."""

import json
from types import SimpleNamespace

import pytest

from scripts.validation.stability import analyze, examine, run


def _update(step):
    probe = dict(group_index=0, kind="adamw", sampled_values=16, finite=True,
                 parameter_norm=2., update_norm=.25, update_ratio=.125)
    return dict(event="update", step=step, valid_targets=48, loss_target_count=48,
                nominal_tokens=64, loss_nats_sum=48 * (3 - step / 2),
                loss_per_target=3 - step / 2, learning_rates=[.001], lr_multiplier=.5,
                step_seconds=.5, cuda_ms=250., allocated=1024 * step, reserved=8192,
                weights_sha256=f"{step:064x}", grad_sha256=f"{step + 10:064x}",
                optimizer_stats=dict(global_grad_norm=1., clip_coefficient=.5, clipped=True),
                gradient_stats=None, parameter_update_probe=dict(groups=[probe], all_finite=True))


def _attempt(start=0):
    identity = dict(schema_version=1, phase="base", run_id="a" * 32, attempt_id="b" * 32)
    source = dict(step=start, checkpoint_id="c" * 32) if start else None
    manifest = dict(identity, effective_config=dict(num_iterations=2, total_batch_size=64, device_type="cuda"),
                    data_fingerprints=dict(train_config_sha256="d" * 64, validation="f" * 64),
                    tokenizer_sha256="e" * 64, source_fingerprint="1" * 64, source_checkpoint=source)
    rows = [dict(event="started", step=None)]
    if start:
        rows.append(dict(event="resumed", step=start, source_checkpoint=source["checkpoint_id"]))
    rows.extend(_update(step) for step in range(start + 1, 3))
    rows.append(dict(event="checkpoint", step=2, status="complete", checkpoint_dir="/fixture"))
    rows.append(dict(event="finished", step=2, attempt_updates=2 - start, status="complete",
                     final_evaluation_complete=True, validation_bpb=1.75, checkpoint_saved_this_launch=True))
    return manifest, [dict(identity, sequence=i, at_utc="2026-01-01T00:00:00+00:00", **row)
                      for i, row in enumerate(rows)]


def _write(directory, manifest, rows):
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    path = directory / "events.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    return path


def test_threshold_and_zero_lr():
    update = _update(1)
    assert examine(update, max_loss=2.5) == 2.5
    with pytest.raises(ValueError):
        examine(update, max_loss=2.49)
    update["parameter_update_probe"]["groups"][0].update(update_norm=0., update_ratio=0.)
    with pytest.raises(ValueError):
        examine(update)
    update["learning_rates"] = [0.]
    assert examine(update) == 2.5


@pytest.mark.parametrize("change", [
    dict(valid_targets=0), dict(loss_target_count=47), dict(nominal_tokens=47),
    dict(valid_targets=True, loss_target_count=1, loss_nats_sum=2.5),
    dict(valid_targets=1, loss_target_count=True, loss_nats_sum=2.5),
    dict(valid_targets=1, loss_target_count=1, nominal_tokens=True, loss_nats_sum=2.5),
    dict(loss_per_target=float("nan")), dict(loss_nats_sum=float("inf")), dict(loss_nats_sum=119.),
    dict(learning_rates=[]), dict(learning_rates=[-1e-4]), dict(learning_rates=[True]),
    dict(optimizer_stats={"global_grad_norm": 0.}),
    dict(optimizer_stats=None, gradient_stats={"global_grad_norm": float("inf")}),
    dict(parameter_update_probe=dict(all_finite=False, groups=[])),
    dict(parameter_update_probe=dict(all_finite=True, groups=[])),
    dict(weights_sha256="f" * 63), dict(grad_sha256="g" * 64), dict(step_seconds=0.),
])
def test_invalid_update_contract(change):
    with pytest.raises(ValueError):
        examine({**_update(1), **change})


@pytest.mark.parametrize("change", [
    dict(finite=False), dict(update_ratio=-1.), dict(parameter_norm=float("nan")),
    dict(update_norm=-1.), dict(sampled_values=0),
])
def test_inconsistent_probe_group(change):
    row = _update(1)
    row["parameter_update_probe"]["groups"][0].update(change)
    with pytest.raises(ValueError):
        examine(row)


def test_duplicate_probe_group():
    row = _update(1)
    row["parameter_update_probe"]["groups"] *= 2
    with pytest.raises(ValueError):
        examine(row)


def test_complete_schedule_with_independent_cuda_timing(tmp_path):
    manifest, rows = _attempt()
    path = _write(tmp_path, manifest, rows)
    result = analyze(path, expected=2, max_loss=2.5)
    assert result["status"] == "PASS"
    metrics = result["metrics"]
    assert metrics["supervised_tokens"] == 96 and metrics["nominal_tokens"] == 128
    assert metrics["first_loss"] == metrics["max_loss"] == 2.5
    assert metrics["last_loss"] == 2. and metrics["validation_bpb"] == 1.75
    assert metrics["wall_input_tokens_s"] == 128 and metrics["wall_supervised_tokens_s"] == 96
    assert metrics["cuda_input_tokens_s"] == 256 and metrics["cuda_supervised_tokens_s"] == 192
    assert metrics["max_observed_allocated_bytes"] == 2048
    with pytest.raises(ValueError):
        analyze(path, expected=3)
    with pytest.raises(ValueError):
        analyze(path, max_loss=2.25)
    rows[1].pop("cuda_ms")
    mixed = analyze(_write(tmp_path, manifest, rows))["metrics"]
    assert "cuda_input_tokens_s" not in mixed and "cuda_supervised_tokens_s" not in mixed


@pytest.mark.parametrize("index,change", [
    (0, dict(event="update")), (1, dict(sequence=0)), (1, dict(phase="sft")),
    (1, dict(event="started")), (1, dict(run_id="f" * 32)), (1, dict(attempt_id="e" * 32)),
    (1, dict(step=2)), (2, dict(step=1)), (2, dict(step=3)),
    (2, dict(weights_sha256=f"{1:064x}")), (2, dict(cuda_ms=-100.)),
    (3, dict(step=1)), (4, dict(step=1)), (4, dict(attempt_updates=1)),
])
def test_rejects_inconsistent_sequence_or_identity(tmp_path, index, change):
    manifest, rows = _attempt()
    rows[index].update(change)
    with pytest.raises(ValueError):
        analyze(_write(tmp_path, manifest, rows))


def test_rejects_missing_update_or_terminal_record_and_trailing_logs(tmp_path):
    manifest, rows = _attempt()
    missing = [r for i, r in enumerate(rows) if i != 1]
    premature = [rows[0], rows[1], rows[3], rows[2], rows[4]]
    for stream in ([], rows[:-1], rows + [rows[4]], missing, premature):
        numbered = [dict(row, sequence=i) for i, row in enumerate(stream)]
        with pytest.raises(ValueError):
            analyze(_write(tmp_path, manifest, numbered))


@pytest.mark.parametrize("field", ["source_fingerprint", "data_fingerprints", "tokenizer_sha256"])
def test_missing_data_identity(tmp_path, field):
    manifest, rows = _attempt()
    manifest[field] = None
    with pytest.raises(ValueError):
        analyze(_write(tmp_path, manifest, rows))


@pytest.mark.parametrize("missing", ["checkpoint", "final_evaluation_complete", "checkpoint_saved_this_launch",
                                     "optimizer_stats", "parameter_update_probe"])
def test_partial_evidence_is_not_success(tmp_path, missing):
    manifest, rows = _attempt()
    if missing == "checkpoint":
        rows.pop(-2)
        rows[-1]["sequence"] -= 1
    elif missing in rows[-1]:
        rows[-1][missing] = False
    else:
        for row in rows[1:3]:
            row[missing] = None
    assert analyze(_write(tmp_path, manifest, rows))["status"] == "PARTIAL"


def test_resumed_attempt_requires_bound_checkpoint_and_only_counts_local_updates(tmp_path):
    manifest, rows = _attempt(start=1)
    result = analyze(_write(tmp_path, manifest, rows))
    assert result["status"] == "PARTIAL"
    assert result["metrics"]["initial_step"] == 1 and result["metrics"]["updates"] == 1
    assert result["metrics"]["supervised_tokens"] == 48
    for change in (dict(event="validation"), dict(step=0), dict(source_checkpoint="f" * 32)):
        with pytest.raises(ValueError):
            analyze(_write(tmp_path, manifest, [rows[0], dict(rows[1], **change), *rows[2:]]))


def test_no_implicit_training_or_resource_probe():
    result = run(SimpleNamespace(events=None, start_training=False))
    assert result["status"] == "NOT VERIFIED"
