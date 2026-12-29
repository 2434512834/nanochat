"""Exercise the local acceptance entry without starting a GPU campaign."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path, *args, extra_env=None):
    environment = os.environ.copy()
    for key in ("NANOCHAT_ACCEPT_SEALED_SUITE", "NANOCHAT_ACCEPT_QUALITY_POLICY",
                "NANOCHAT_ACCEPT_SPLIT_AUDIT_REPORT"):
        environment.pop(key, None)
    environment["NANOCHAT_ACCEPT_REPORT_ROOT"] = str(tmp_path)
    environment["NANOCHAT_4060_PYTHON"] = sys.executable
    environment.update(extra_env or {})
    result = subprocess.run(
        ["bash", "runs/acceptance.sh", *args], cwd=ROOT, env=environment,
        capture_output=True, text=True, timeout=120,
    )
    reports = list(tmp_path.glob("*/result.json"))
    assert len(reports) == 1, result.stdout + result.stderr
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert Path(report["log"]).is_file()
    assert report["exit_code"] == result.returncode
    assert report["source_sha256"] is not None
    return result, report


@pytest.mark.parametrize(("target", "status", "exit_code"), [
    ("tests/test_optimization_profile.py::test_budget_guard_rejects_exhausted_budget", "passed", 0),
    ("tests/does_not_exist.py", "regression_failed", 4),
])
def test_cpu_gate_propagates_pytest_result_and_saves_report(tmp_path, target, status, exit_code):
    result, report = _run(tmp_path, "--cpu", target)
    assert result.returncode == exit_code
    assert report["status"] == status
    assert report["device"] == "cpu"
    assert report["command"] == f"pytest -q {target}"


def test_quality_gate_requires_explicit_sealed_inputs(tmp_path):
    result, report = _run(tmp_path, "--quality")
    assert result.returncode == 2
    assert report["stage"] == "sealed_quality_preflight"
    assert report["status"] == "technical_failure"
    assert report["run_dir"] is None


def test_cpu_gate_uses_the_explicit_interpreter(tmp_path):
    result, report = _run(
        tmp_path, "--cpu", "tests/test_optimization_profile.py::test_budget_guard_rejects_exhausted_budget",
        extra_env={"NANOCHAT_4060_PYTHON": sys.executable,
                   "UV_PROJECT_ENVIRONMENT": str(tmp_path / "missing")},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert report["status"] == "passed"


def test_cpu_gate_defaults_include_data_auditor_with_import_path(tmp_path):
    runner = tmp_path / "python"
    runner.write_text('''#!/bin/bash
if [[ $1 == -m && $2 == pytest ]]; then
    [[ $PYTHONPATH == "$PWD/data:$PWD" && -z $CUDA_VISIBLE_DEVICES ]] || exit 2
    exit 0
fi
exec "$AUDIT_REAL_PYTHON" "$@"
''', encoding="utf-8")
    runner.chmod(0o755)
    result, report = _run(tmp_path, "--cpu", extra_env={"NANOCHAT_4060_PYTHON": str(runner),
                                                       "AUDIT_REAL_PYTHON": sys.executable, "PYTHONPATH": ""})
    assert result.returncode == 0, result.stdout + result.stderr
    assert report["command"] == "pytest -q tests data/tests data/data_auditor/tests"


def test_quality_gate_rejects_the_development_suite(tmp_path):
    policy = tmp_path / "policy.json"
    audit = tmp_path / "audit.json"
    policy.write_text("{}", encoding="utf-8")
    audit.write_text("{}", encoding="utf-8")
    result, report = _run(tmp_path, "--quality", extra_env={
        "NANOCHAT_ACCEPT_SEALED_SUITE": str(ROOT / "eval/zh_capability_dev_v1.jsonl"),
        "NANOCHAT_ACCEPT_QUALITY_POLICY": str(policy),
        "NANOCHAT_ACCEPT_SPLIT_AUDIT_REPORT": str(audit),
    })
    assert result.returncode == 2
    assert "development suite cannot be used" in result.stdout + result.stderr
    assert report["run_dir"] is None
