"""Run discovery must not block before checkpoint validation."""
import os
import signal

import pytest
from test_run_manager import _run, _verify_fixture

from nanochat import run_manager


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX named pipes")
@pytest.mark.parametrize("filename", ["meta_000002.json", "labels.json", "manifest.json"])
def test_resume_discovery_rejects_fifo_before_locking(tmp_path, filename):
    owner = _run(tmp_path, "trial")
    directory = tmp_path / "trial"
    if filename == "manifest.json":
        path, = directory.glob("run_records/*/*/manifest.json")
        path.unlink()
    else:
        path = directory / filename
    os.mkfifo(path)

    def blocked(*args):
        pytest.fail(f"run selection blocked opening {filename}")

    previous = signal.signal(signal.SIGALRM, blocked)
    try:
        signal.alarm(2)
        selected, error, lock = run_manager.prepare_training_run(
            tmp_path, "base", rank=0, distributed=False, resume=True, run_id=owner,
            step=None, model_tag="trial",
        )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    assert selected is None and lock is None
    assert error and "not a regular file" in error and filename in error
    assert path.is_fifo() and (directory / "meta_000001.json").is_file()


def test_resume_selection_preserves_latest_explicit_and_snapshot_checks(tmp_path, monkeypatch):
    _run(tmp_path, "trial")
    directory = tmp_path / "trial"
    (directory / "meta_000002.json").write_bytes((directory / "meta_000001.json").read_bytes())
    monkeypatch.setattr(run_manager, "_verify_candidate_checkpoint", _verify_fixture)
    latest = run_manager.select_resume(tmp_path, phase="base")
    assert latest["checkpoint_step"] == 2 and latest["labels"] is None
    (directory / "labels.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="metadata changed"):
        run_manager.verify_selection(directory, latest)
    explicit = run_manager.select_resume(tmp_path, phase="base", step=1)
    assert explicit["checkpoint_step"] == 1 and explicit["labels"] == b"{}"
