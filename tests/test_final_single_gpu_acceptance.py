"""Process and provenance regressions for the reusable acceptance runner."""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from scripts import final_single_gpu_acceptance as acceptance


SOURCE = {"sha256": "example-source"}
RUNTIME = {"python": sys.executable, "torch": "2.9.1+cu128", "cuda": "12.8", "gpu": None}
COLLECTION = {"tests": 1, "nodeids": ["tests/test_sample.py::test_example"]}


@pytest.fixture
def fixture_runner(monkeypatch, tmp_path):
    args = SimpleNamespace(work=tmp_path, device="cpu", qualification="functional",
                           expected_gpu=None, cuda_visible_devices="", resume=False, verify_existing=False)
    runner = acceptance.Runner(args, os.environ.copy(), RUNTIME.copy(), SOURCE)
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
        output = dest / "collection.json"
        launch(["-c", f"print({json.dumps(COLLECTION)!r})"], stdout=output)
        return [output]

    monkeypatch.setattr(fixture_runner, "execute", execute)
    fixture_runner.run("collect")
    original = fixture_runner.verify("collect")
    fixture_runner.args.resume = True
    fixture_runner.run("collect")
    assert len(dests) == 1
    artifact = dests[0] / "collection.json"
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
    monkeypatch.setattr(acceptance, "discover", lambda *args: (os.environ.copy(), RUNTIME.copy()))

    def execute(self, stage, dest, launch, inputs, *, restart):
        ran.append(stage)
        if stage == "collect":
            launch(["-c", "raise SystemExit(17)"])
        else:
            launch(["-c", "print('ran independent stage')"])
            result = dest / "environment.json"
            acceptance.publish_json(result, {
                "device": "cpu", "gpu": None, "python_executable": sys.executable, "cuda": RUNTIME["cuda"],
                "runtime": {"torch_version": RUNTIME["torch"]}, "sdpa_dtype": "torch.float32",
                "probe": "finite_forward_and_nonzero_finite_backward",
            })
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


def test_formal_run_requires_frozen_tokenizer_dataset_and_cuda_profile(fixture_runner, monkeypatch):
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
    runner.runtime.update(torch="2.4.0+cu121", cuda="12.1", gpu="NVIDIA GeForce RTX 3090",
                          compatibility={"sha256": "a" * 64}, cuda_device_count=1, gpu_memory_bytes=24 << 30)
    monkeypatch.setattr(runner, "verify", lambda name: {"stage": name})

    with pytest.raises(ValueError, match="archived.*SHA-256"):
        runner.stage_inputs("base")
    historical_sha256 = acceptance.HISTORICAL_TOKENIZER_SHA256
    monkeypatch.setattr(acceptance, "HISTORICAL_TOKENIZER_SHA256", acceptance.file_record(tokenizer)["sha256"])
    with pytest.raises(ValueError, match="archival plan"):
        runner.stage_inputs("base")
    runner.args.plan = runner.work / "plan.json"
    dataset_digest = runner.inputs(runner.args.dataset, (".parquet", ".json", ".jsonl"))["sha256"]
    acceptance.publish_json(runner.args.plan, {"formal_run3": {"dataset_inventory_sha256": dataset_digest}})
    for stage in ("base", "packing"):
        inputs = runner.stage_inputs(stage)
        assert inputs["qualification"] == "formal"
        assert "--fp32-matmul-mode=strict" in inputs["model_config"]
    for change in ({"cuda": None}, {"gpu": None}, {"compatibility": None}, {"cuda_device_count": 2},
                   {"gpu_memory_bytes": 16 << 30}, {"gpu": "NVIDIA GeForce RTX 3090 Ti"},
                   {"torch": "2.4.1+cu121"}):
        previous = runner.runtime.copy()
        runner.runtime.update(change)
        with pytest.raises(ValueError, match="Formal Run3 requires one RTX 3090"):
            runner.stage_inputs("base")
        runner.runtime = previous
    (runner.args.dataset / "train.parquet").write_bytes(b"different data bytes")
    with pytest.raises(ValueError, match="dataset inventory differs"):
        runner.stage_inputs("base")
    (runner.args.dataset / "train.parquet").write_bytes(b"")
    runner.runtime.update(torch="2.9.1+cu128", cuda="12.8", gpu="NVIDIA GeForce RTX 4060 Ti",
                          compatibility=None, gpu_memory_bytes=16 << 30)
    with pytest.raises(ValueError, match="Formal Run3 requires one RTX 3090"):
        runner.stage_inputs("base")
    runner.args.qualification = "functional"
    monkeypatch.setattr(acceptance, "HISTORICAL_TOKENIZER_SHA256", historical_sha256)
    from scripts.accept_lccc_resume_43m import _training_arguments

    replay = _training_arguments(SimpleNamespace(dataset_path=runner.args.dataset, device="cuda", steps=100,
                                                 interrupt_step=50), "bfloat16")
    precision = "--fp32-matmul-mode=strict"
    assert precision in replay
    for stage in ("base", "packing", "resume43"):
        inputs = runner.stage_inputs(stage)
        assert inputs["qualification"] == "functional"
        assert inputs["tokenizer"]["files"]["tokenizer.json"]["sha256"] != historical_sha256
        assert precision in inputs["model_config"]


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


def publish_collection(runner, monkeypatch):
    def execute(stage, dest, launch, inputs, *, restart):
        path = dest / "collection.json"
        launch(["-c", f"print({json.dumps(COLLECTION)!r})"], stdout=path)
        return [path]

    monkeypatch.setattr(runner, "execute", execute)
    runner.run("collect")
    return runner.verify("collect")


@pytest.mark.parametrize("changed", [
    "", "{", "{}", '{"tests":1,"nodeids":[]}', '{"tests":NaN,"nodeids":[]}',
    '{"tests":Infinity,"nodeids":[]}', '{"tests":1e10000,"nodeids":[]}',
])
def test_verify_reparses_evidence_even_with_recomputed_hash(fixture_runner, monkeypatch, changed):
    runner = fixture_runner
    record = publish_collection(runner, monkeypatch)
    dest = runner.attempt_path("collect", record["attempt"])
    path = dest / "collection.json"
    path.write_text(changed, encoding="utf-8")
    record["artifacts"][str(path.relative_to(runner.work))] = acceptance.file_record(path)
    acceptance.publish_json(runner.record_path("collect"), record)
    acceptance.publish_json(dest / f"receipt-{record['receipt_id']}.json", record)
    with pytest.raises((ValueError, KeyError)):
        runner.verify("collect")


def test_failed_raw_exit_cannot_be_hidden_and_original_receipt_survives_retry(fixture_runner, monkeypatch):
    runner = fixture_runner

    def fail(stage, dest, launch, inputs, *, restart):
        launch(["-c", "raise SystemExit(7)"])

    monkeypatch.setattr(runner, "execute", fail)
    with pytest.raises(acceptance.StageFailure):
        runner.run("collect")
    failed = acceptance.read_json(runner.record_path("collect"))
    original = runner.attempt_path("collect", failed["attempt"]) / f"receipt-{failed['receipt_id']}.json"
    original_bytes = original.read_bytes()
    runner.args.resume = True
    record = publish_collection(runner, monkeypatch)
    assert original.read_bytes() == original_bytes and failed["commands"][0]["exit_code"] == 7
    command = {**record["commands"][0], "exit_code": 7, "superseded": True}
    record["commands"].insert(0, command)
    acceptance.publish_json(runner.record_path("collect"), record)
    with pytest.raises(ValueError, match="command exits"):
        runner.verify("collect")


def test_log_io_failure_preserves_already_observed_exit_code(fixture_runner, monkeypatch):
    runner = fixture_runner
    fsync = os.fsync

    def fail_log(fd):
        if os.readlink(f"/proc/self/fd/{fd}").endswith("/command-001.log"):
            raise OSError("injected log sync failure")
        return fsync(fd)

    def execute(stage, dest, launch, inputs, *, restart):
        launch(["-c", "raise SystemExit(7)"])

    monkeypatch.setattr(os, "fsync", fail_log)
    monkeypatch.setattr(runner, "execute", execute)
    with pytest.raises(OSError, match="log sync"):
        runner.run("collect")
    record = acceptance.read_json(runner.record_path("collect"))
    assert record["status"] == "failed" and record["commands"][0]["exit_code"] == 7
    assert "log sync" in record["commands"][0]["error"]


@pytest.mark.parametrize(("fail", "calls", "exit_code"), [
    (None, ["val", "test"], 0), ("val", ["val"], 7), ("test", ["val", "test"], 7),
])
def test_evaluation_split_child_exits_are_preserved(fixture_runner, monkeypatch, fail, calls, exit_code):
    runner = fixture_runner
    runner.args.dataset = runner.work / "dataset"
    metadata = {"step": 1000, "checkpoint_id": "a" * 32, "tokenizer": {"sha256": "b" * 64},
                "validation_data_fingerprint": "c" * 64, "training_data_identity": {"shards": [
                    {"split": split, "path": f"/tmp/{split}.parquet", "sha256": "d" * 64}
                    for split in ("val", "test")]}}
    inputs = {**runner.stage_inputs("collect"), "input_checkpoint_id": metadata["checkpoint_id"]}
    monkeypatch.setattr(runner, "stage_inputs", lambda stage: inputs)
    verify = runner.verify
    monkeypatch.setattr(runner, "verify", lambda stage: {"attempt": "e" * 32} if stage == "base" else verify(stage))
    monkeypatch.setattr(acceptance, "checkpoint", lambda *args, **kwargs: (metadata, []))
    process = runner.process
    seen = []

    def evaluate(argv, env, stdout, stderr):
        split = argv[argv.index("--split") + 1]
        seen.append(split)
        assert argv[argv.index("--checkpoint-id") + 1] == metadata["checkpoint_id"]
        payload = {"protocol": "base-full-split-v1", "step": 1000, "split": split,
                   "checkpoint_id": metadata["checkpoint_id"], "tokenizer_sha256": metadata["tokenizer"]["sha256"],
                   "split_shards": [{"path": f"/tmp/{split}.parquet", "sha256": "d" * 64}],
                   "data_fingerprint_sha256": "c" * 64, "split_exhausted": True,
                   **dict.fromkeys(("valid_targets", "scored_bytes", "bpb", "cross_entropy",
                                    "perplexity", "loss_nats_sum"), 1)}
        output = argv[argv.index("--output") + 1]
        command = ("raise SystemExit(7)" if split == fail else
                   f"from pathlib import Path; Path({output!r}).write_text({json.dumps(payload)!r})")
        return process([sys.executable, "-c", command], env, stdout, stderr)

    monkeypatch.setattr(runner, "process", evaluate)
    if exit_code:
        with pytest.raises(acceptance.StageFailure) as error:
            runner.run("evaluate")
        assert error.value.exit_code == exit_code
    else:
        runner.run("evaluate")
        assert set(runner.verify("evaluate")["verdict"]) == {"val", "test"}
    report = acceptance.read_json(runner.record_path("evaluate"))
    assert report["exit_code"] == exit_code and seen == calls
    assert [item["exit_code"] for item in report["commands"]] == [0 if split != fail else 7 for split in calls]


@pytest.mark.parametrize(("stage", "module"), [
    ("base", "scripts.base_train"), ("base", "scripts.final_single_gpu_acceptance"),
    ("numerics", "scripts.bench_bf16_gradient_reference"), ("resume43", "scripts.accept_lccc_resume_43m"),
])
def test_training_checkpoint_numerics_and_comparison_fail_closed(fixture_runner, monkeypatch, stage, module):
    runner = fixture_runner
    runner.args.device = "cuda"
    runner.args.dataset = runner.args.tokenizer = runner.work
    inputs = runner.stage_inputs("collect")
    monkeypatch.setattr(runner, "stage_inputs", lambda stage: inputs)
    process = runner.process

    def simulate(argv, env, stdout, stderr):
        return process([sys.executable, "-c", f"raise SystemExit({19 if module in argv else 0})"], env, stdout, stderr)

    def train_base(dest, name, tag, steps, policy, inputs, invoke, probe, *, restart):
        invoke("scripts.base_train")
        probe("checkpoint", dest / "verified.json", dest, steps)

    monkeypatch.setattr(runner, "process", simulate)
    monkeypatch.setattr(runner, "train_base", train_base)
    with pytest.raises(acceptance.StageFailure) as error:
        runner.run(stage)
    assert error.value.exit_code == 19
    receipt = acceptance.read_json(runner.record_path(stage))
    assert receipt["status"] == "failed" and receipt["commands"][-1]["exit_code"] == 19


def test_host_inputs_reuse_across_cuda_visibility_without_caching_changed_source_files(fixture_runner):
    runner = fixture_runner
    root = runner.work / "dataset"
    root.mkdir()
    shard = root / "train.parquet"
    shard.write_bytes(b"first admitted bytes")
    runner.args.dataset = root
    before = runner.stage_inputs("data")
    runner.args.device = "cuda"
    runner.args.cuda_visible_devices = "0"
    runner.runtime["gpu"] = "NVIDIA GeForce RTX 4060 Ti"
    runner.runtime["cuda_device_count"] = 1
    runner.runtime["gpu_memory_bytes"] = 16 << 30
    assert runner.stage_inputs("data") == before
    shard.write_bytes(b"mutated input")
    assert runner.stage_inputs("data")["dataset"]["sha256"] != before["dataset"]["sha256"]


@pytest.mark.parametrize("steps", [[1], [1, 1], [1, 3], [True, 2]])
def test_updates_reject_missing_repeated_skipped_and_boolean_indices(steps):
    rows = [{"step": step, "loss_per_target": 3.0, "nominal_tokens": 4096, "valid_targets": 2,
             "timing_scope": "synchronized_update", "lr_multiplier": .05} for step in steps]
    with pytest.raises(ValueError, match="optimization updates"):
        acceptance.require_updates(rows, 2)


def test_checkpoint_rejects_wrong_id_wrong_tokenizer_and_missing_optimizer(tmp_path):
    root = tmp_path / "base_checkpoints" / "run"
    (root / "tokenizers").mkdir(parents=True)
    raw = b"{}\n"
    tokenizer = root / "tokenizers" / f"{acceptance.hashlib.sha256(raw).hexdigest()}.json"
    tokenizer.write_bytes(raw)
    files = [root / "model_000002.pt", root / "optim_000002_rank0.pt"]
    for path in files:
        path.write_bytes(b"fixture")
    meta = {"step": 2, "checkpoint_id": "a" * 32, "tokenizer": {"sha256": tokenizer.stem},
            "optimizer_ranks": [0], "optimization_run": {"status": "complete", "final_evaluation_complete": True},
            "checkpoint_manifest": {"version": 2, "files": [
                {"path": path.name, "size": status["bytes"], "sha256": status["sha256"]}
                for path in files if (status := acceptance.file_record(path))]}}
    acceptance.publish_json(root / "meta_000002.json", meta)
    label = root / "labels.json"
    identity = {"step": 2, "checkpoint_id": meta["checkpoint_id"]}
    acceptance.publish_json(label, {"final": {**identity, "checkpoint_id": "b" * 32}})
    with pytest.raises(ValueError, match="final label"):
        acceptance.checkpoint(tmp_path, "run", 2)
    acceptance.publish_json(label, {"final": identity})
    tokenizer.write_text('{"other":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="Tokenizer"):
        acceptance.checkpoint(tmp_path, "run", 2)
    tokenizer.write_bytes(raw)
    files[1].unlink()
    with pytest.raises(FileNotFoundError, match="optim_"):
        acceptance.checkpoint(tmp_path, "run", 2)


def test_missing_interpreter_and_dataset_do_not_start_a_stage(tmp_path, monkeypatch):
    args = ["--work", str(tmp_path), "--device", "cpu", "--stage", "data"]
    with pytest.raises(SystemExit) as error:
        acceptance.main([*args, "--python", str(tmp_path / "missing")])
    assert error.value.code == 2
    monkeypatch.setattr(acceptance, "source_state", lambda: SOURCE)
    monkeypatch.setattr(acceptance, "discover", lambda *args: (os.environ.copy(), RUNTIME.copy()))
    assert acceptance.main([*args, "--dataset", str(tmp_path.parent / "missing-input-nanochat")]) != 0
    report, = tmp_path.glob("invocation-*.json")
    assert "--dataset" in acceptance.read_json(report)[0]["error"]


def test_public_shell_exit_is_preserved_through_tee(tmp_path):
    checkout = tmp_path / "checkout"
    for name in ("runs/final_single_gpu_acceptance.sh", "scripts/reproduce_final_acceptance.sh",
                 "scripts/final_single_gpu_acceptance.py"):
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(acceptance.ROOT / name, target)
    interpreter = tmp_path / "mock-python"
    interpreter.write_text("""#!/usr/bin/env bash
if [[ $1 == "-c" ]]; then
    printf '{"torch":"2.9.1+cu128","cuda":"12.8","gpu":null,"python":"%s"}\n' "$0"
else
    echo "mock child failed"
    exit 7
fi
""", encoding="utf-8")
    interpreter.chmod(0o755)
    work = tmp_path / "evidence"
    log = tmp_path / "tee.log"
    result = subprocess.run(
        ["bash", "-o", "pipefail", "-c",
         'bash runs/final_single_gpu_acceptance.sh --work "$1" --python "$2" --device cpu --stage collect | tee "$3"',
         "p01-test", str(work), str(interpreter), str(log)], cwd=checkout,
        env={**os.environ, "NANOCHAT_RUNNER_PYTHON": sys.executable}, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 7 and log.is_file()
    receipt = acceptance.read_json(work / "stages" / "collect.json")
    assert receipt["status"] == "failed" and receipt["commands"][0]["exit_code"] == 7
    verification = subprocess.run(
        ["bash", "runs/final_single_gpu_acceptance.sh", "--work", str(work), "--python", str(interpreter),
         "--device", "cpu", "--stage", "collect", "--verify-existing"], cwd=checkout,
        env={**os.environ, "NANOCHAT_RUNNER_PYTHON": sys.executable}, capture_output=True, text=True, timeout=60,
    )
    assert verification.returncode != 0 and "incomplete evidence" in verification.stderr
    assert acceptance.read_json(work / "stages" / "collect.json") == receipt


@pytest.mark.parametrize("corrupt", ["missing", "above_limit", None])
def test_bf16_receipt_requires_three_distinct_in_bounds_trajectories(tmp_path, corrupt):
    cases = [("base", 2), ("sft", 2), ("sft", 1)]
    if corrupt == "missing":
        cases.pop()
    junit = tmp_path / "metrics.xml"
    root = acceptance.ElementTree.Element("testsuite")
    for phase, kv in cases:
        case = acceptance.ElementTree.SubElement(root, "testcase", name=f"{phase}-{kv}")
        impulse = {"nan": 0, "inf": 0, "relative_l2": .03 if corrupt == "above_limit" else .001,
                   "max_abs": .001, "mean_abs": .001}
        steps = [{"step": step, "valid_targets": 3, "gradient_dtypes": ["torch.float32"], "clip": 1.,
                  "comparisons": {name: dict.fromkeys((*acceptance.TRAJECTORY_BOUNDS, "optimizer_state", "weights"), impulse)
                                  for name in ("B_vs_A", "C_vs_B", "C_vs_A")}} for step in (1, 2, 3, 4)]
        record = {"phase": phase, "kv_heads": kv, "query_heads": 2, "bounds": acceptance.TRAJECTORY_BOUNDS,
                  "steps": steps, "replayed_steps": [3, 4]}
        acceptance.ElementTree.SubElement(acceptance.ElementTree.SubElement(case, "properties"),
                                          "property", name="bf16_three_way", value=json.dumps(record))
    acceptance.ElementTree.ElementTree(root).write(junit, encoding="utf-8")
    if corrupt:
        with pytest.raises(ValueError, match="Missing.*trajectories|exceeds.*limit"):
            acceptance.validate_bf16_trajectories(junit)
    else:
        assert len(acceptance.validate_bf16_trajectories(junit)) == 3


@pytest.mark.parametrize("damage", [None, "empty", "missing"])
def test_million_context_acceptance_requires_committed_checkpoints(fixture_runner, monkeypatch, damage):
    runner = fixture_runner
    inputs = {**runner.stage_inputs("collect"), "long_dataset": {"path": str(runner.work)}}
    runner.args.long_parquet = None
    monkeypatch.setattr(runner, "stage_inputs", lambda stage: inputs)
    monkeypatch.setattr(acceptance, "LONG_LENGTHS", (1048576,))
    process = runner.process

    def produce(argv, env, stdout, stderr):
        assert argv[2] == "scripts.accept_real_long_context"
        case = Path(argv[argv.index("--work") + 1]) / "1048576"
        original = case / "full/base_checkpoints/long-context"
        paths = {}
        tokenizer = "{}"
        tokenizer_sha = acceptance.hashlib.sha256(tokenizer.encode()).hexdigest()
        ids = ["a" * 32, "b" * 32]
        for arm, step, checkpoint_id in (("full", 3, ids[0]), ("resumed", 1, "c" * 32), ("resumed", 3, ids[1])):
            directory = case / arm / "base_checkpoints/long-context"
            entries = []
            for name in (f"model_{step:06d}.pt", f"optim_{step:06d}_rank0.pt"):
                text = name
                damaged_model = directory == original and name.startswith("model")
                if damaged_model and damage == "empty":
                    text = ""
                if not (damaged_model and damage == "missing"):
                    paths[str(directory / name)] = text
                entries.append({"path": name, "size": len(text),
                                "sha256": acceptance.hashlib.sha256(text.encode()).hexdigest()})
            metadata = {
                "step": step, "checkpoint_id": checkpoint_id, "optimizer_ranks": [0],
                "tokenizer": {"sha256": tokenizer_sha},
                "model_config": {"sequence_len": 1048576},
                "optimization_run": {"status": "complete" if step == 3 else "in_progress",
                                     "final_evaluation_complete": step == 3},
                "checkpoint_manifest": {"version": 2, "files": entries},
            }
            paths[str(directory / f"meta_{step:06d}.json")] = json.dumps(metadata)
            paths[str(directory / "tokenizers" / f"{tokenizer_sha}.json")] = tokenizer
            if step == 3:
                paths[str(directory / "labels.json")] = json.dumps({"final": {"step": step, "checkpoint_id": checkpoint_id}})
        jobs = {}
        for name, exit_code in (("full", 0), ("interrupted", 75), ("restart", 0)):
            log = case / f"{name}.log"
            paths[str(log)] = name
            jobs[name] = {"exit_code": exit_code, "log": str(log),
                          "log_sha256": acceptance.hashlib.sha256(name.encode()).hexdigest()}
        report = {
            "loader_version": 3, "packing_policy": "obfd_window_v1",
            "coverage": {"longest_contiguous_supervised_tokens": 1048576},
            "checkpoint_dir": str(original), "checkpoint_step": 3, "checkpoint_id": ids[0],
            "comparison": {"bitwise_equal": True, "checkpoint_ids": ids},
            "updates": [{"step": step} for step in (1, 2, 3)], "jobs": jobs,
        }
        paths[str(case / "result.json")] = json.dumps(report)
        command = (
            "import json, sys\nfrom pathlib import Path\n"
            "for name, content in json.loads(sys.argv[1]).items():\n"
            "    path = Path(name)\n    path.parent.mkdir(parents=True, exist_ok=True)\n"
            "    path.write_text(content, encoding='utf-8')\n"
        )
        return process([sys.executable, "-c", command, json.dumps(paths)], env, stdout, stderr)

    monkeypatch.setattr(runner, "process", produce)
    if damage is not None:
        with pytest.raises((FileNotFoundError, ValueError)):
            runner.run("long")
    else:
        runner.run("long")
        assert runner.verify("long")["verdict"] == {"lengths": [1048576]}
    receipt = acceptance.read_json(runner.record_path("long"))
    assert receipt["status"] == ("failed" if damage else "passed")
    assert receipt["commands"][0]["exit_code"] == 0


@pytest.mark.parametrize("skip_all", [True, False])
def test_regression_requires_at_least_one_executed_test(fixture_runner, monkeypatch, skip_all):
    runner = fixture_runner
    runner.args.excluded_tests = None
    inputs = runner.stage_inputs("collect")
    monkeypatch.setattr(runner, "stage_inputs", lambda stage: inputs)
    path = runner.work / "test_skips.py"
    path.write_text(
        "import pytest\n"
        "@pytest.mark.skip(reason='unavailable optional backend')\n"
        "def test_optional():\n"
        "    raise AssertionError('never executed')\n"
        + ("" if skip_all else "def test_executed():\n    assert True\n"),
        encoding="utf-8",
    )
    process = runner.process

    def pytest_child(argv, env, stdout, stderr):
        assert argv[2] == "pytest"
        return process([*argv, str(path)], env, stdout, stderr)

    monkeypatch.setattr(runner, "process", pytest_child)
    if skip_all:
        with pytest.raises(ValueError, match="All.*tests were skipped"):
            runner.run("regression")
    else:
        runner.run("regression")
        assert runner.verify("regression")["verdict"]["pytest"]["skipped"] == 1
    report = acceptance.read_json(runner.record_path("regression"))
    assert report["status"] == ("failed" if skip_all else "passed")
    assert report["commands"][0]["exit_code"] == 0
