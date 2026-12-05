import json

import pytest

from nanochat.data_quality.multidomain import load_records_snapshot
from nanochat.fingerprints import canonical_report_fingerprint
from tasks.rl.verifier_acceptance import (
    ACCEPTANCE_CRITERIA,
    VERIFIER_ACCEPTANCE_SCHEMA,
    load_verifier_acceptance,
    verifier_acceptance_binding,
)


def make_case(path, prompt, *, checks=True):
    verifier = {"type": "exact", "expected": "2"}
    path.write_text(json.dumps({
        "id": path.stem, "domain": "math", "prompt": prompt, "verifier": verifier,
        "process_checks": [{"target": "answer", "verifier": verifier}] if checks else [],
    }) + "\n", encoding="utf-8")
    return load_records_snapshot(path)


def bind(train, val):
    return verifier_acceptance_binding(
        train[0], val[0], train_sha256=train[1]["sha256"], validation_sha256=val[1]["sha256"],
    )


@pytest.mark.parametrize("failure", [
    None, "train_dataset_sha256", "validation_dataset_sha256", "verifier_id",
    "verifier_fingerprint", "process_check_coverage", "report_fingerprint",
    "acceptance_criteria", "evaluated_examples", "step_precision",
])
def test_dense_reward_report_matches_current_run(tmp_path, failure):
    train = make_case(tmp_path / "train.jsonl", "1+1?")
    val = make_case(tmp_path / "val.jsonl", "4-2?")
    binding = bind(train, val)
    report = {
        "schema": VERIFIER_ACCEPTANCE_SCHEMA,
        **binding,
        "status": "passed",
        "evaluated_examples": 1,
        "metrics": {"step_precision": 0.97, "false_positive_rate": 0.03},
        "acceptance_criteria": ACCEPTANCE_CRITERIA,
    }
    if failure in binding:
        report[failure] = "mismatch"
    elif failure == "acceptance_criteria":
        report[failure] = {"step_precision": {"operator": ">=", "threshold": 0.5}}
    elif failure == "evaluated_examples":
        report[failure] = 0
    elif failure == "step_precision":
        report["metrics"][failure] = 0.94
    report["report_fingerprint"] = canonical_report_fingerprint(report)
    if failure == "report_fingerprint":
        report["evaluated_examples"] = 2
    path = tmp_path / "acceptance.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    if failure is None:
        assert load_verifier_acceptance(path, binding)["process_check_coverage"]["train"] == {
            "records": 1, "records_with_process_checks": 1, "process_checks": 1,
        }
        changed_train = make_case(tmp_path / "train.jsonl", "3-1?")
        with pytest.raises(ValueError, match="train_dataset_sha256"):
            load_verifier_acceptance(path, bind(changed_train, val))
    else:
        pattern = "thresholds" if failure == "acceptance_criteria" else failure
        with pytest.raises(ValueError, match=pattern):
            load_verifier_acceptance(path, binding)


def test_dense_reward_requires_holdout_and_actual_process_checks(tmp_path):
    train = make_case(tmp_path / "train.jsonl", "1+1?")
    val = make_case(tmp_path / "val.jsonl", "4-2?", checks=False)
    with pytest.raises(ValueError, match="process_checks in the validation data"):
        bind(train, val)
    with pytest.raises(ValueError, match="process_checks in the training data"):
        bind(val, train)
    with pytest.raises(ValueError, match="overlap"):
        bind(train, train)
