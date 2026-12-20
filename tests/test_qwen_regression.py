import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.qwen_eval_cases import compare_runs, prompts, rollout_metrics, score_answers, training_metrics


def test_fixed_probes_and_instruction_scores():
    state = random.getstate()
    cases = list(prompts())
    assert random.getstate() == state
    assert len(cases) == len(set(cases)) == 96
    assert cases[0] == ("sum", "只写结果的阿拉伯数字。664+554等于多少？", "1218")
    answers = [expected for _, _, expected in cases]
    answers[0] = "664 + 554 = 1218"
    answers[1] = "（" + answers[1] + "）"
    result = score_answers(answers)
    assert result["sum_last_number"] == 24
    assert result["by_kind"] == dict(sum=23, copy=23, change=24, extract=24)
    assert result["correct"] == 94
    with pytest.raises(ValueError):
        score_answers(answers[:-1])


@pytest.mark.parametrize("key,value", [("step", 2), ("loss", float("nan")), ("norm", float("inf"))])
def test_corrupt_training_metrics(tmp_path, key, value):
    path = tmp_path / "metrics.jsonl"
    row = dict(step=1, loss=1.0, norm=4.0)
    row[key] = value
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="step 1"):
        training_metrics(path, 1)


def test_drift_is_distinct_from_an_incomplete_run(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [dict(step=i, loss=2., norm=3.) for i in range(1, 4)]
    path.write_text("\n".join(map(json.dumps, rows)))
    baseline = training_metrics(path, 3)
    assert compare_runs(rows, baseline) == dict(first_difference=None, changed_steps=0)
    rows[1]["loss"] += 0.001
    assert compare_runs(rows, baseline) == dict(first_difference=2, changed_steps=1)
    with pytest.raises(ValueError):
        compare_runs(rows[:-1], baseline)
    with pytest.raises(ValueError, match="Expected 4"):
        training_metrics(path, 4)


@pytest.mark.parametrize("change", [dict(attempt=0), dict(skip_rate=0), dict(skipped_groups=2),
                                    dict(rewards=[1, 1]), dict(loss=float("nan")), dict(samples=[])])
def test_grpo_rejects_invalid_group(change):
    first = dict(step=1, attempt=0, samples=["1", "2"], rewards=[0., 1.],
                 skipped_groups=0, skip_rate=0., loss=0.4, norm=0.7)
    second = dict(first, step=2, attempt=4, skipped_groups=3, skip_rate=.6)
    assert rollout_metrics([first, second], 2) == dict(steps=2, groups=5, skipped=3, skip_rate=.6)
    with pytest.raises(ValueError):
        rollout_metrics([first, dict(second, **change)], 2)


def test_runner_reports_failures_and_continues(tmp_path, monkeypatch):
    from scripts import qwen_regression as runner

    def simulate(cmd, **kwargs):
        xml = Path(next(x.split("=", 1)[1] for x in cmd if str(x).startswith("--junitxml=")))
        failed = xml.stem == "native"
        tag = "<failure/>" if failed else ""
        xml.write_text(f'<testsuite><testcase classname="group" name="probe">{tag}</testcase></testsuite>')
        return SimpleNamespace(returncode=int(failed))

    monkeypatch.setattr(runner.subprocess, "run", simulate)
    out = tmp_path / "report"
    args = ["--output", str(out), "--fa3"]
    assert runner.main(args) == 1
    stages = json.loads((out / "summary.json").read_text())["stages"]
    assert stages["native"]["failed"] == ["group.probe"]
    assert stages["fa3"]["ok"]
    assert "group.probe" in (out / "summary.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        runner.main(args)


def test_runner_rejects_missing_data_before_launch(tmp_path):
    from scripts.qwen_regression import main

    out = tmp_path / "report"
    with pytest.raises(SystemExit) as error:
        main(["--data", str(tmp_path), "--output", str(out)])
    assert error.value.code == 2 and not out.exists()


@pytest.mark.parametrize("same", [True, False])
def test_report_only_pairs_matching_data(tmp_path, same):
    from scripts.qwen_regression import report

    for policy, score, digest in [("none", 45, "a"), ("edges", 52, "a" if same else "b")]:
        data = dict(rows=[], mode="nf4", policy=policy, correct=score, sum_last_number=0,
                    test_ppl=700 + score, allocated_bytes=1024, data_hash=digest, revision="test")
        (tmp_path / f"quality-nf4-{policy}.json").write_text(json.dumps(data))
    report(tmp_path, {})
    result = json.loads((tmp_path / "summary.json").read_text())["quality"]["nf4-edges"]
    if same:
        assert result["delta"] == dict(correct=7, test_ppl=7, allocated_bytes=0)
        assert result["warnings"]
    else:
        assert "delta" not in result
        assert not result["warnings"]


def test_graph_rejects_invalid_inputs_before_touching_cache():
    import torch
    from nanochat.qwen_inference import GreedyGraph

    graph = object.__new__(GreedyGraph)
    graph.model = SimpleNamespace(device=torch.device("cpu"))
    graph.capacity = 8
    x = torch.ones((1, 4), dtype=torch.long)
    for ids, budget in [(None, 1), (x.float(), 1), (x[:, :0], 1), (x[0], 1), (x, True),
                        (x.repeat(2, 1), 1), (x, 5), (x, -1), (x.to("meta"), 1)]:
        with pytest.raises(ValueError):
            graph.generate(ids, budget, [])


def test_kd_monitor_and_warmup():
    import torch
    from nanochat.stage_objectives import distillation_loss
    from scripts.qwen_eval_cases import guarded_kd_rate

    x = torch.randn(1, 3, 8, requires_grad=True)
    target = x.detach().clone()
    target[0, 0] += torch.arange(8)
    y = torch.tensor([[-100, 1, 2]])
    stats = {}
    loss = distillation_loss(x, target, y, 2., .5, metrics=stats)
    assert stats["kl"].abs() < 1e-6
    torch.testing.assert_close(loss, stats["ce"] * .5)
    loss.backward()
    assert not x.grad[0, 0].any() and x.grad[0, 1:].abs().sum() > 0
    row = dict(step=1, loss=1., norm=2., kl=.2, ce=1.)
    assert guarded_kd_rate(row, {}, 1e-5, 2) == 5e-6
    assert guarded_kd_rate(row, {}, 1e-5, 2, same_source=True) == 5e-7
    assert guarded_kd_rate(dict(row, kl=0.), {}, 1e-5, 0) == 1e-6
    for key in ("loss", "norm", "kl", "ce"):
        with pytest.raises(FloatingPointError):
            guarded_kd_rate(dict(row, **{key: float("nan")}), {}, 1e-5, 0)
    for key in ("loss", "norm"):
        with pytest.raises(FloatingPointError, match="spike"):
            guarded_kd_rate(dict(row, **{key: 100}), row, 1e-5, 0)


def test_training_gradient_and_memory_growth(tmp_path):
    from scripts.qwen_eval_cases import memory_growth
    sample = dict(allocated=100, inactive_split=5, reserved=1000)
    assert memory_growth([sample, sample]) == {}
    assert memory_growth([sample, dict(sample, allocated=120, inactive_split=40)], 10) == {
        "allocated": 20, "inactive_split": 35}
    path = tmp_path / "metrics"
    for bad in (0, 1000):
        path.write_text("\n".join(json.dumps(dict(step=i, loss=1., norm=1. if i <= 10 else bad))
                                  for i in range(1, 12)))
        with pytest.raises(ValueError, match="step 11"):
            training_metrics(path, 11)


def test_long_plan_validates_all_modes_even_after_truncated_metrics(tmp_path, monkeypatch):
    from scripts import qwen_regression as runner

    out = tmp_path / "report"
    for split in ("test", "train", "valid"):
        (tmp_path / f"LCCC-base_{split}.json").touch()
    sizes = {"bf16": 5000, "fp8": 5000, "nf4": 1000, "fp4": 1000}

    def simulate(cmd, **kwargs):
        if cmd[2] == "pytest":
            assert kwargs["env"]["QWEN_REGRESSION_STEPS"] == "100"
            assert kwargs["env"]["QWEN_STRESS_REQUESTS"] == "10000"
            xml = Path(next(x.split("=", 1)[1] for x in cmd if str(x).startswith("--junitxml=")))
            xml.write_text("<testsuite><testcase/></testsuite>")
        else:
            mode = cmd[cmd.index("--mode") + 1]
            assert "--benchmark" in cmd
            assert ("--triton-cast" in cmd) == (mode == "fp8")
            assert ("--cuda-graph" in cmd) == (mode in ("bf16", "fp8"))
            assert int(cmd[cmd.index("--steps") + 1]) == sizes[mode]
            folder = cmd[cmd.index("--output") + 1]
            folder.mkdir()
            n = sizes[mode] - int(mode == "fp8")
            (folder / "metrics-0.jsonl").write_text("\n".join(
                json.dumps(dict(step=i, loss=1., norm=2.)) for i in range(1, n + 1)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", simulate)
    assert runner.main(["--data", str(tmp_path), "--output", str(out), "--long"]) == 1
    stages = json.loads((out / "summary.json").read_text())["stages"]
    assert "4999" in stages["fp8"]["error"]
    assert all(stages[k]["ok"] for k in ("bf16", "nf4", "fp4"))
