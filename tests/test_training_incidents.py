"""Offline fixtures for future policy and launcher integration checks."""
import errno
import json
from pathlib import Path
import sys

import pytest

from nanochat.training_ops import runtime
from nanochat.training_ops.incidents import (
    IncidentTracker, classify_failure, guard_batch_change, resume_candidate, validate_policy,
)


def tracker(tmp_path, state=None, **rules):
    return IncidentTracker(tmp_path, "base", "run", dict(enabled=True, rules=rules), state=state)


@pytest.mark.parametrize(("error", "kind"), [
    (OSError(errno.ENOSPC, "checkpoint write"), "disk_full"),
    (MemoryError(), "oom"),
    (RuntimeError("CUDA out of memory"), "oom"),
    (RuntimeError("PytorchStreamWriter failed writing file"), "checkpoint_write"),
    (RuntimeError("cannot load checkpoint"), "checkpoint_read"),
    (ValueError("invalid parquet"), "data_read"),
    (ValueError("no supervised tokens"), "zero_supervision"),
    (RuntimeError("sandbox unavailable"), "environment"),
    (RuntimeError("gradient overflow"), "gradient"),
    (RuntimeError("loss is NaN"), "nan"),
    (RuntimeError("loss is inf"), "inf"),
    (RuntimeError("unclassified"), "unknown"),
])
def test_categories(error, kind):
    assert classify_failure(error) == kind


def test_termination_hook_keeps_original_error(monkeypatch, tmp_path):
    policy = runtime.read_config(Path(__file__).resolve().parents[1] / "configs/training/incident_policy.json")
    policy["recovery"]["incidents"]["enabled"] = True
    monkeypatch.setattr(runtime, "operations", lambda: policy)
    seen = []
    monkeypatch.setattr(sys, "excepthook", lambda _kind, error, _trace: seen.append(error))
    runtime.install_failure_recorder(tmp_path, "sft", 1)
    exc = ValueError("checkpoint save interrupted")
    sys.excepthook(ValueError, exc, None)
    assert seen == [exc]
    file, = (tmp_path / "failures").glob("*.json")
    event = json.loads(file.read_text(encoding="utf8"))
    assert event["incident"]["category"] == "checkpoint_write"
    assert not event["retry_started"] and not event["incident"]["publish_partial_state"]


def test_consecutive_global_metrics_and_restore(tmp_path):
    rules = dict(nan=dict(action="stop", consecutive=2), flat_reward=dict(action="record", consecutive=2))
    policy = tracker(tmp_path, **rules)
    assert not policy.observe(1, loss=float("nan"), reward_counts=(3, 0))
    assert not policy.observe(2, loss=1., reward_counts=(3, 1))
    assert not policy.observe(3, loss=float("nan"), reward_counts=(3, 0))
    state = policy.state_dict()
    resumed = tracker(tmp_path, state=state, **rules)
    events = resumed.observe(4, loss=float("nan"), reward_counts=(3, 0), supervision=0)
    assert {e["category"] for e in events} == {"flat_reward", "nan", "zero_supervision"}
    with pytest.raises(ValueError, match="attempt"):
        resumed.observe(4, loss=1.)
    with pytest.raises(ValueError, match="policy"):
        tracker(tmp_path, state=state)
    with pytest.raises(ValueError):
        resumed.observe(5, reward_counts=(3, 5))


def test_skip_requires_audited_identity_and_offline_boundary(tmp_path):
    policy = tracker(tmp_path, data_read=dict(action="skip"), environment=dict(action="quarantine"))
    sample = dict(sample_id=0, task="tool", source_id="A", body="secret")
    assert policy.act("data_read", "invalid role", sample=sample)["action"] == "stop"
    with pytest.raises(ValueError, match="sample_id"):
        policy.act("data_read", "invalid role", offline=True)
    event = policy.act("data_read", "invalid role", sample=sample, offline=True)
    assert event["action"] == "skip" and event["sample"]["sample_id"] == 0
    assert "body" not in event["sample"]
    record = tmp_path / "incidents" / (event["incident_id"] + ".json")
    assert json.loads(record.read_text(encoding="utf8")) == event
    quarantined = policy.act("environment", "bad fixture", sample=sample, offline=True)
    assert (tmp_path / "quarantine" / (quarantined["incident_id"] + ".json")).is_file()
    with pytest.raises(ValueError, match="discard"):
        validate_policy(dict(enabled=True, rules=dict(oom=dict(action="skip"))))


def test_reuse_gap_context(tmp_path):
    from nanochat.layer_monitor import loss_spike_context
    context = loss_spike_context([1., 2., 3.], 8., attention="mha", gradient_norm=1., learning_rates=[0.1],
                                 packed_refs=[[dict(source_id="A", ref=[1, 2, i], document_offset=0) for i in range(11)]])
    event, = tracker(tmp_path, loss_spike=dict(action="record")).observe(1, loss_spike=context)
    assert event["context"]["packed_ref_count"] == 11
    assert len(event["context"]["packed_refs"]) == 8


def test_batch_equivalence_requires_equal_objective():
    before = dict(micro_batch=8, accumulation_steps=4, sequence_length=128, world_size=2,
                  global_batch_tokens=8192, objective_id="sft", normalization="global", recipe_sha256="abc")
    after = dict(before, micro_batch=4, accumulation_steps=8)
    assert guard_batch_change(before, after)["global_batch_tokens"] == 8192
    for change in [dict(micro_batch=1), dict(normalization="local"), dict(recipe_sha256="xyz")]:
        with pytest.raises(ValueError):
            guard_batch_change(before, dict(after, **change))


def test_candidate_requires_resume_and_stage_identity(monkeypatch, tmp_path):
    from nanochat import checkpoint_manager
    def last(root, *, purpose, return_details):
        assert purpose == "resume" and return_details
        return 7, [{"step": 9, "reason": "incomplete"}]
    monkeypatch.setattr(checkpoint_manager, "find_last_step", last)
    monkeypatch.setattr(checkpoint_manager, "_read_metadata",
                        lambda root, step: {"stage_id": "base", "run_id": "run", "checkpoint_id": "abc"})
    assert resume_candidate(tmp_path, stage="base", run_id="run")["step"] == 7
    with pytest.raises(ValueError):
        resume_candidate(tmp_path, stage="sft", run_id="run")
