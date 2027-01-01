"""Exercise the unified CPU regression CLI without starting a GPU campaign."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import run_training

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("target", "exit_code"), [
    ("tests/test_optimization_profile.py::test_budget_guard_rejects_exhausted_budget", 0),
    ("tests/does_not_exist.py", 4),
])
def test_cpu_gate_propagates_pytest_result(target, exit_code):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.run_training", "regression", "cpu", "--", target],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr


def test_default_cpu_gate_includes_data_auditor(monkeypatch):
    def call(argv, *, cwd, env):
        assert cwd == ROOT
        assert argv[:3] == [sys.executable, "-m", "pytest"]
        assert argv[-3:] == ["tests", "data/tests", "data/data_auditor/tests"]
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert str(ROOT / "data") in env["PYTHONPATH"].split(os.pathsep)
        return 0

    monkeypatch.setattr(run_training.subprocess, "call", call)
    assert run_training.main(["regression", "cpu"]) == 0


def test_formal_quality_inputs_must_include_sealed_suite(tmp_path):
    from scripts.dense_campaign import sealed_inputs

    policy = tmp_path / "policy.json"
    audit = tmp_path / "audit.json"
    with pytest.raises(ValueError, match="requires"):
        sealed_inputs(None, policy, audit)
    with pytest.raises(ValueError, match="development suite"):
        sealed_inputs(ROOT / "eval/zh_capability_dev_v1.jsonl", policy, audit)
