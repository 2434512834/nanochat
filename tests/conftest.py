"""Shared gate selection and machine-readable execution metadata."""

import json
import os
import platform
import subprocess
import time
from pathlib import Path

import pytest

LEVELS = ("unit", "integration", "system")


def pytest_addoption(parser):
    parser.addoption("--gate-report", type=Path, help="write gate and environment metadata as JSON")
    parser.addoption("--require-gpu", action="store_true", help="fail unless a selected CUDA test passes")


def pytest_configure(config):
    config.gate_started = time.perf_counter()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    for item in items:
        if any(item.get_closest_marker(level) for level in LEVELS):
            continue
        parts = item.path.parts
        if "system" in parts:
            item.add_marker(pytest.mark.system)
        elif "integration" in parts:
            item.add_marker(pytest.mark.integration)
        else:
            item.add_marker(pytest.mark.unit)


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    report_path = config.getoption("--gate-report")
    require_gpu = config.getoption("--require-gpu")
    if report_path is None and not require_gpu:
        return
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    stats = reporter.stats if reporter is not None else {}
    counts = {key: len(stats.get(key, ())) for key in ("passed", "failed", "skipped", "error")}
    if require_gpu:
        gpu_ids = {
            item.nodeid for item in session.items if item.get_closest_marker("gpu") is not None
        }
        if not any(report.nodeid in gpu_ids for report in stats.get("passed", ())):
            if exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
            if reporter is not None:
                reporter.write_line("GPU gate failed: no selected CUDA test passed", red=True)
    if report_path is None:
        return
    try:
        import torch
    except ImportError:
        torch = None

    revision = os.environ.get("GITHUB_SHA")
    if revision is None:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=config.rootpath, capture_output=True, text=True, check=False
        )
        revision = result.stdout.strip() or None
    payload = {
        "commit_sha": revision,
        "test_suite_version": "nanochat.regression_gate.v1",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__ if torch is not None else None,
        "cuda_version": torch.version.cuda if torch is not None else None,
        "gpu_name": torch.cuda.get_device_name() if torch is not None and torch.cuda.is_available() else None,
        "total_tests": session.testscollected,
        **counts,
        "duration": time.perf_counter() - config.gate_started,
        "gate_status": "passed" if session.exitstatus == pytest.ExitCode.OK else "failed",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
