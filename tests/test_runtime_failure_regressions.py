"""Failure paths seen on Linux hosts without sandbox support or with tight RAM."""
import subprocess

import pytest

from nanochat import prefetch, prefetch_budget, stage_ring
from nanochat.agent import database, sandbox


@pytest.mark.parametrize("tool", ["python", "sql"])
@pytest.mark.parametrize("failure", ["missing", "denied"])
def test_unavailable_sandbox_never_runs_agent_payload(monkeypatch, tool, failure):
    # Simulate failure of the runtime probe, never the execution of user code.
    calls = []
    error = FileNotFoundError if failure == "missing" else subprocess.CalledProcessError

    def reject(cmd, **kwargs):
        calls.append(cmd)
        assert cmd == sandbox.COMMAND + ["print(1)"]
        assert kwargs["check"] and "input" not in kwargs
        if failure == "missing":
            raise FileNotFoundError(cmd[0])
        raise subprocess.CalledProcessError(1, cmd)

    sandbox.check_runtime.cache_clear()
    monkeypatch.setattr(subprocess, "run", reject)
    with pytest.raises(error):
        if tool == "python":
            sandbox.run_function("def identity(x): return x", "identity", [1])
        else:
            database.query({}, "SELECT 1")
    assert len(calls) == 1
    assert sandbox.check_runtime.cache_info().currsize == 0


@pytest.mark.skipif(not prefetch.SUPPORTED, reason="Linux memfd required")
@pytest.mark.parametrize("available", [199, 200])
def test_stage_pressure_boundary_preserves_order_and_releases_budget(tmp_path, monkeypatch, available):
    # Exercise the ring and worker. Control only the host capacity and the
    # pressure observation so the test is independent of other training jobs.
    leases = tmp_path/"leases"
    monkeypatch.setattr(prefetch_budget.Budget, "directory", leases)
    monkeypatch.setattr(prefetch_budget, "limits", lambda: (2**20, 2**20))
    monkeypatch.setattr(stage_ring, "memory_limits", lambda: (1000, available))
    reservations = []
    resize = prefetch_budget.Budget.resize

    def track(self, size):
        ok = resize(self, size)
        if ok and size:
            reservations.append(size)
        return ok

    monkeypatch.setattr(prefetch_budget.Budget, "resize", track)
    rows = [(i, None) for i in range(35)]
    assert list(stage_ring.ordered(rows, 4)) == rows
    assert bool(reservations) == (available >= 200)
    assert not list(leases.iterdir())
    stream = stage_ring.ordered(rows, 2)
    try:
        assert next(stream) == rows[0]
    finally:
        stream.close()
    assert not list(leases.iterdir())
