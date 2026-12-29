"""Process and provenance regressions for the reusable acceptance runner."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from scripts import final_single_gpu_acceptance as acceptance


SOURCE = {"sha256": "example-source"}


@pytest.fixture
def fixture_runner(monkeypatch, tmp_path):
    args = SimpleNamespace(work=tmp_path, device="cpu", qualification="functional",
                           expected_gpu=None, cuda_visible_devices="", resume=False, verify_existing=False)
    runner = acceptance.Runner(args, os.environ.copy(), {"python": sys.executable}, SOURCE)
    runner.stages.mkdir()
    monkeypatch.setattr(acceptance, "source_state", lambda: SOURCE)
    return runner


def test_bad_exit_stops_stage_and_preserves_raw_exit(fixture_runner, monkeypatch):
    continued = []

    def execute(stage, dest, launch, inputs, *, restart):
        launch(["-c", "print('first stage failure'); raise SystemExit(37)"])
        continued.append(stage)
        return []

    monkeypatch.setattr(fixture_runner, "execute", execute)
    with pytest.raises(acceptance.StageFailure) as failure:
        fixture_runner.run("collect")
    assert failure.value.exit_code == 37 and not continued
    report = acceptance.read_json(fixture_runner.record_path("collect"))
    assert report["status"] == "failed" and report["exit_code"] == 37
    assert [item["exit_code"] for item in report["commands"]] == [37]
    assert "first stage failure" in (fixture_runner.work / report["commands"][0]["log"]).read_text()
    with pytest.raises(ValueError, match="incomplete"):
        fixture_runner.verify("collect")


def test_log_open_failure_cannot_launch_training(fixture_runner, monkeypatch):
    marker = fixture_runner.work / "ran"

    def execute(stage, dest, launch, inputs, *, restart):
        (dest / "command-001.log").mkdir()
        launch(["-c", "from pathlib import Path; import sys; Path(sys.argv[1]).touch()", marker])
        return []

    monkeypatch.setattr(fixture_runner, "execute", execute)
    with pytest.raises(OSError):
        fixture_runner.run("environment")
    assert not marker.exists()
    report = acceptance.read_json(fixture_runner.record_path("environment"))
    assert report["status"] == "failed" and report["exit_code"] == 1
    assert report["commands"][0]["exit_code"] is None


def test_checkpoint_absence_or_truncated_metrics_cannot_be_success(fixture_runner, monkeypatch):
    def execute(stage, dest, launch, inputs, *, restart):
        launch(["-c", "print('subprocess finished successfully')"])
        if stage == "collect":
            metrics = dest / "metrics.json"
            metrics.write_text('{"loss":', encoding="utf-8")
            return [acceptance.read_json(metrics)]
        acceptance.checkpoint(dest, "expected", 1000)
        return []

    monkeypatch.setattr(fixture_runner, "execute", execute)
    for stage, error in (("collect", ValueError), ("environment", FileNotFoundError)):
        with pytest.raises(error):
            fixture_runner.run(stage)
        report = acceptance.read_json(fixture_runner.record_path(stage))
        assert report["status"] == "failed" and report["commands"][0]["exit_code"] == 0


def test_hash_and_inputs_prevent_reuse_of_stale_or_incomplete_artifacts(fixture_runner, monkeypatch):
    dests = []

    def execute(stage, dest, launch, inputs, *, restart):
        dests.append(dest)
        output = dest / "verified.json"
        launch(["-c", "print('{}')"], stdout=output)
        assert acceptance.read_json(output) == {}
        return [output]

    monkeypatch.setattr(fixture_runner, "execute", execute)
    fixture_runner.run("collect")
    original = fixture_runner.verify("collect")
    fixture_runner.args.resume = True
    fixture_runner.run("collect")
    assert len(dests) == 1
    artifact = dests[0] / "verified.json"
    artifact.write_text("partial", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        fixture_runner.verify("collect")
    fixture_runner.run("collect")
    assert len(dests) == 2 and artifact.read_text(encoding="utf-8") == "partial"
    record = fixture_runner.verify("collect")
    assert record["attempt"] != original["attempt"]
    changed_inputs = {**fixture_runner.stage_inputs("collect"), "source_sha256": "different"}
    with pytest.raises(ValueError, match="Stale"):
        fixture_runner.verify("collect", changed_inputs)
    record["artifacts"] = {}
    acceptance.publish_json(fixture_runner.record_path("collect"), record)
    with pytest.raises(ValueError, match="No evidence"):
        fixture_runner.verify("collect")


def test_continues_only_independent_requested_stages(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(acceptance, "source_state", lambda: SOURCE)
    monkeypatch.setattr(acceptance, "discover", lambda *args: (os.environ.copy(), {"python": sys.executable}))

    def execute(self, stage, dest, launch, inputs, *, restart):
        ran.append(stage)
        if stage == "collect":
            launch(["-c", "raise SystemExit(17)"])
        else:
            launch(["-c", "print('ran independent stage')"])
            result = dest / "environment.json"
            acceptance.publish_json(result, {"probe": "done"})
            return [result]

    monkeypatch.setattr(acceptance.Runner, "execute", execute)
    argv = ["--work", str(tmp_path), "--device", "cpu", "--continue-on-failure",
            "--stage", "collect", "--stage", "regression", "--stage", "environment"]
    assert acceptance.main(argv) == 17
    assert ran == ["collect", "environment"]
    report, = tmp_path.glob("invocation-*.json")
    assert [row["exit_code"] for row in acceptance.read_json(report)] == [17, 1, 0]


def test_compat_path_is_explicit_and_only_loaded_on_torch24(tmp_path, monkeypatch):
    adapter = tmp_path / "sitecustomize.py"
    adapter.write_text("# test adapter", encoding="utf-8")
    observed = []
    version = ["2.4.0+cu121"]

    def detect(argv, **kwargs):
        observed.append(kwargs["env"].copy())
        return SimpleNamespace(returncode=0, stdout=json.dumps({"torch": version[0], "python": sys.executable}))

    monkeypatch.setattr(acceptance.subprocess, "run", detect)
    monkeypatch.setenv("PYTHONPATH", "/unrelated/adapter")
    monkeypatch.setenv("NANOCHAT_TORCH24_COMPAT", "1")
    env, runtime = acceptance.discover(sys.executable, tmp_path, "0")
    assert observed[0]["PYTHONPATH"] == str(acceptance.ROOT)
    assert "NANOCHAT_TORCH24_COMPAT" not in observed[0]
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path)
    assert env["NANOCHAT_TORCH24_COMPAT"] == "1"
    assert runtime["compatibility"]["sha256"] == acceptance.file_record(adapter)["sha256"]
    version[0] = "2.9.1+cu128"
    env, runtime = acceptance.discover(sys.executable, tmp_path, "")
    assert "NANOCHAT_TORCH24_COMPAT" not in env
    assert runtime["compatibility"] is None


def test_historical_run_requires_exact_tokenizer_and_cuda_build(fixture_runner, monkeypatch):
    runner = fixture_runner
    runner.args.device = "cuda"
    runner.args.qualification = "formal"
    runner.args.dataset = runner.work / "data"
    runner.args.tokenizer = runner.work / "tokenizer"
    runner.args.expected_vocab = 16384
    runner.args.plan = None
    runner.args.dataset.mkdir()
    runner.args.tokenizer.mkdir()
    (runner.args.dataset / "train.parquet").touch()
    tokenizer = runner.args.tokenizer / "tokenizer.json"
    tokenizer.write_text("same vocabulary size, different history", encoding="utf-8")
    runner.runtime.update(torch="2.4.0+cu121", cuda="12.1", gpu="NVIDIA GeForce RTX 3090")
    monkeypatch.setattr(runner, "verify", lambda name: {"stage": name})

    with pytest.raises(ValueError, match="archived.*SHA-256"):
        runner.stage_inputs("base")
    monkeypatch.setattr(acceptance, "HISTORICAL_TOKENIZER_SHA256", acceptance.file_record(tokenizer)["sha256"])
    for stage in ("base", "packing"):
        inputs = runner.stage_inputs(stage)
        assert inputs["qualification"] == "formal"
        assert "--fp32-matmul-mode=strict" in inputs["model_config"]
    for change in ({"torch": "2.4.1+cu121"}, {"cuda": "12.8"}, {"gpu": "NVIDIA GeForce RTX 3090 Ti"}):
        previous = runner.runtime.copy()
        runner.runtime.update(change)
        with pytest.raises(ValueError, match="RTX 3090 and Torch 2.4.0"):
            runner.stage_inputs("base")
        runner.runtime = previous
    runner.args.qualification = "functional"
    runner.runtime.update(torch="2.9.1+cu128", cuda="12.8", gpu="NVIDIA GeForce RTX 4060 Ti")
    inputs = runner.stage_inputs("base")
    assert inputs["qualification"] == "functional"
    assert "--fp32-matmul-mode=strict" not in inputs["model_config"]


def test_lm_head_keeps_preregistered_same_input_fp32_bounds():
    report = {
        "scope": "bf16_lm_head_backward",
        "dw_vs_quantized_fp32": {"relative_l2": 1e-6},
        "dx_vs_quantized_fp32": {"relative_l2": .005},
    }
    acceptance.require_lm_head_reference(report)
    report["dw_vs_quantized_fp32"]["relative_l2"] = 1.1088951988538167e-6
    report["dx_vs_quantized_fp32"]["relative_l2"] = .0016697587309849836
    with pytest.raises(ValueError, match=r"dW=1\.10889519885e-06 \(limit 1e-06\)"):
        acceptance.require_lm_head_reference(report)


def test_signal_keeps_attempt_and_records_raw_child_exit(tmp_path):
    descendant = """
import signal, sys, time
from pathlib import Path
root = Path(sys.argv[1])
def terminate(sig, frame):
    (root / "descendant-terminated").touch()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, terminate)
(root / "ready").touch()
time.sleep(60)
"""
    wrapper = """
import os, sys
from pathlib import Path
from scripts import final_single_gpu_acceptance as runner
runner.source_state = lambda: {"sha256": "signal-test"}
runner.discover = lambda *args: (dict(os.environ), {"python": sys.executable})
def execute(self, stage, dest, launch, inputs, *, restart):
    child = "import subprocess,sys; subprocess.Popen([sys.executable, '-c', *sys.argv[1:]]).wait()"
    launch(["-c", child, sys.argv[2], self.work])
runner.Runner.execute = execute
raise SystemExit(runner.main(["--work", sys.argv[1], "--device", "cpu", "--stage", "collect"]))
"""
    proc = subprocess.Popen([sys.executable, "-c", wrapper, str(tmp_path), descendant], cwd=acceptance.ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        started = time.monotonic()
        while not (tmp_path / "ready").exists():
            assert proc.poll() is None and time.monotonic() - started < 8
            time.sleep(.02)
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=15)
        assert proc.returncode == 143, (stdout, stderr)
        deadline = time.monotonic() + 5
        while not (tmp_path / "descendant-terminated").exists():
            assert time.monotonic() < deadline
            time.sleep(.02)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    record = acceptance.read_json(tmp_path / "stages" / "collect.json")
    assert record["status"] == "interrupted" and record["exit_code"] == 143
    assert record["commands"][0]["exit_code"] == -signal.SIGTERM
