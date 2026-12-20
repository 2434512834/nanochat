import argparse
import json

import pytest

from scripts.bench_training_ab import report, summarize, verdict


def rows():
    return [dict(label=k, wall_ms=t, gpu_ms=[1., 2.], peak_mib=20, losses=[2., 1.])
            for k, t in zip("abba", [12., 9., 11., 14.])]


def test_abba_uses_paired_round_times():
    results, gains = summarize(rows()*3, 1024)
    assert gains == pytest.approx([30.]*3)
    assert results["b"]["tokens_s"] == 102400
    assert results["a"]["gpu_p95"] == 2
    assert results["a"]["gpu_p50"] == 1.5


@pytest.mark.parametrize("gains,expected", [
    ([8, 10], "收益不明确"), ([8, -1, 9], "收益不明确"),
    ([1, 1, 1], "收益不明确"), ([2, 3, 3], "提速"),
    ([5, 6, 8], "明显提速"), ([-3, -5, -6], "降速"),
])
def test_decision(gains, expected):
    assert verdict(gains, []) == expected
    assert verdict(gains, ["gradient"]) == "数值检查失败"


@pytest.mark.parametrize("value,reason", [(float("inf"), "nonfinite_loss"),
                                          (float("nan"), "nonfinite_loss"), (3., "loss_trajectory")])
def test_reject_bad_loss(tmp_path, monkeypatch, value, reason):
    monkeypatch.setattr("torch.cuda.get_device_name", lambda: "test")
    args = argparse.Namespace(out=tmp_path, batch=1, seq=64, a="chunk", b="plain",
                              optimizer="adamw", rounds=3, check_steps=2, host=False,
                              atol=1e-5, rtol=1e-3)
    trials = rows()+rows()+rows()
    trials[-1]["losses"][1] = value
    report(args, trials, dict(failed=[], max_abs_error={}))
    result = json.loads((tmp_path/"report.json").read_text(encoding="utf8"))
    assert result["checks"]["failed"] == [reason]
    assert "数值检查失败" in (tmp_path/"report.md").read_text(encoding="utf8")
