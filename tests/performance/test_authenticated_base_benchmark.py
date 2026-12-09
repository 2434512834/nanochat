import json

import pytest

from scripts.performance import benchmark_authenticated_base as bench


def test_baseline_plan_changes_microbatch_without_changing_update_tokens(tmp_path):
    parser = bench.make_parser()
    required = [
        "--target-gpu", "a800", "--data-dir", str(tmp_path / "parquet"),
        "--data-audit-report", str(tmp_path / "audit.json"), "--tokenizer-dir", str(tmp_path / "tokenizer"),
        "--output-dir", str(tmp_path / "experiment"), "--copy-stream", "--attention-backend", "fa2",
    ]
    plan = bench.make_plan(parser.parse_args([*required, "--microbatch", "8"]))
    assert plan["shape"]["microbatch"] == 8
    assert plan["shape"]["tokens_per_update"] == bench.PROFILES["a800"]["tokens_per_update"]
    assert len({run["directory"] for run in plan["runs"]}) == 3
    assert all("--dataloader-cuda-stream" in run["argv"] for run in plan["runs"])
    assert all(run["argv"][run["argv"].index("--attention-backend") + 1] == "fa2" for run in plan["runs"])
    assert not (tmp_path / "experiment").exists()
    with pytest.raises(ValueError, match="must divide"):
        bench.make_plan(parser.parse_args([*required, "--microbatch", "3"]))


def test_plan_can_change_only_the_training_timing_fence(tmp_path):
    parser = bench.make_parser()
    common = [
        "--target-gpu", "4090", "--data-dir", str(tmp_path / "parquet"),
        "--data-audit-report", str(tmp_path / "audit.json"), "--tokenizer-dir", str(tmp_path / "tokenizer"),
        "--output-dir", str(tmp_path / "experiment"), "--attention-backend", "sdpa",
    ]
    with pytest.raises(ValueError, match="requires --copy-stream"):
        bench.make_plan(parser.parse_args([*common, "--training-timing-sync", "consumer"]))
    device = bench.make_plan(parser.parse_args([*common, "--copy-stream"]))
    consumer = bench.make_plan(parser.parse_args([*common, "--copy-stream", "--training-timing-sync", "consumer"]))
    original = device["runs"][0]["argv"]
    candidate = consumer["runs"][0]["argv"]
    index = original.index("--training-timing-sync") + 1
    assert candidate == [*original[:index], "consumer", *original[index + 1:]]


def test_trial_rejects_incomplete_updates_and_separates_cold_time(tmp_path):
    path = tmp_path / "train.jsonl"
    records = [
        {"event": "run_start", "phase": "base_train", "model_config": {"n_layer": 2},
         "data_fingerprint": "d", "tokenizer_fingerprint": "t",
         "training_contract": {"fingerprint": "c"},
         "user_config": {"effective_attention_backend": "torch_sdpa"}},
        {"event": "train_step", "step": 1, "batch_tokens": 128, "dt_sec": 7.0, "update_finished_monotonic": 7.0},
        {"event": "train_step", "step": 2, "batch_tokens": 128, "dt_sec": 2.0, "update_finished_monotonic": 9.5},
        {"event": "train_step", "step": 3, "batch_tokens": 128, "dt_sec": 1.0, "update_finished_monotonic": 11.0},
        {"event": "run_end", "parameter_count": 1000, "total_training_tokens_seen": 384},
    ]
    path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    result = bench.measured_trial(path, steps=3, warmup=1, expected_tokens=128)
    assert result["first_update_seconds"] == 7
    assert result["steady_tokens_per_second"] == pytest.approx(256 / 3)
    assert result["steady_wall_seconds"] == 4
    assert result["steady_wall_tokens_per_second"] == 64
    assert result["parameter_count"] == 1000
    assert result["attention_backend"] == "torch_sdpa"
    with pytest.raises(ValueError, match="exactly the planned"):
        bench.measured_trial(path, steps=4, warmup=1, expected_tokens=128)


def test_plan_isolates_qkv_layout_and_requires_adamw(tmp_path):
    parser = bench.make_parser()
    args = [
        "--target-gpu", "4090", "--data-dir", str(tmp_path / "parquet"),
        "--data-audit-report", str(tmp_path / "audit.json"), "--tokenizer-dir", str(tmp_path / "tokenizer"),
        "--output-dir", str(tmp_path / "experiment"), "--attention-backend", "sdpa",
    ]
    with pytest.raises(ValueError, match="requires --optimizer-impl=adamw"):
        bench.make_plan(parser.parse_args([*args, "--qkv-fusion"]))
    adamw = [*args, "--optimizer-impl", "adamw"]
    split = bench.make_plan(parser.parse_args(adamw))["runs"][0]["argv"]
    fused = bench.make_plan(parser.parse_args([*adamw, "--qkv-fusion"]))["runs"][0]["argv"]
    fused.remove("--qkv-fusion")
    assert fused == split


@pytest.mark.parametrize(("model_mode", "optimizer_flag", "expected_model_flag"), [
    ("eager", "--compile-optimizer", "--no-compile"),
    ("default", "--no-compile-optimizer", "--compile"),
])
def test_plan_can_isolate_model_and_optimizer_compilation(tmp_path, model_mode, optimizer_flag, expected_model_flag):
    args = bench.make_parser().parse_args([
        "--target-gpu", "4090", "--data-dir", str(tmp_path / "parquet"),
        "--data-audit-report", str(tmp_path / "audit.json"), "--tokenizer-dir", str(tmp_path / "tokenizer"),
        "--output-dir", str(tmp_path / "experiment"), "--compile-mode", model_mode, optimizer_flag,
        "--attention-backend", "sdpa", "--prefetch-depth", "0",
    ])
    plan = bench.make_plan(args)
    assert plan["compile_optimizer"] is (optimizer_flag == "--compile-optimizer")
    for run in plan["runs"]:
        assert expected_model_flag in run["argv"]
        assert optimizer_flag in run["argv"]
        assert run["argv"][run["argv"].index("--attention-backend") + 1] == "sdpa"
        assert "--no-async-dataloader" in run["argv"]


def test_execute_records_missing_target_without_opening_training_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "hardware", lambda target: {"target_gpu": target, "blocker": "no CUDA"})
    args = [
        "--target-gpu", "4090", "--data-dir", str(tmp_path / "absent"),
        "--data-audit-report", str(tmp_path / "absent.json"), "--tokenizer-dir", str(tmp_path / "absent"),
        "--output-dir", str(tmp_path / "experiment"), "--execute", "--attention-backend", "sdpa",
    ]
    assert bench.main(args) == 2
    report = json.loads((tmp_path / "experiment" / "benchmark.json").read_text(encoding="utf-8"))
    assert report["status"] == "blocked"
    assert not (tmp_path / "experiment" / "trial-01").exists()
