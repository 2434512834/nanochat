import io
import json

import pytest
import torch

from scripts.turn_audit import scan
from scripts.judge_zh import judge
from scripts.training_plan import scaling, select, schedule
from scripts.post_train import digest
from scripts.reward_eval import metrics


def test_turn_overlap(tmp_path):
    for name, rows in [("test", [["甲", "乙"]]), ("valid", [["丙", "丁"]]),
                       ("train", [["甲", "乙", "丙", "丁"], ["甲", "丁"]])]:
        (tmp_path / f"LCCC-base_{name}.json").write_text(json.dumps(rows))
    stream = io.StringIO()
    report = scan(tmp_path, review=stream)["splits"]["train"]
    assert report["matched_rows"] == 1 and report["matched_windows"] == 2
    assert json.loads(stream.getvalue())["matched"] == ["test", "valid"]


def test_judge_cache(tmp_path):
    item = dict(generator="teacher", prompt="问题", response="答案", group_id="q1")
    item["candidate_id"] = digest(item)
    def ask(payload):
        return dict(correct=True, safe=True, natural=True, relevant=True, reason="样例"), "independent"
    result = list(judge([item], "independent", ask, tmp_path))
    assert list(judge([item], "independent", None, tmp_path)) == result
    with pytest.raises(ValueError, match="Self-review"):
        list(judge([item], "teacher", ask, tmp_path))
    item["response"] = "变化"
    with pytest.raises(ValueError, match="changed"):
        list(judge([item], "independent", ask, tmp_path))


def test_scaling_fit():
    rows = [dict(params=n, tokens=d, split="dev", protocol="tiny", loss=1+3*n**-.3+2*d**-.4)
            for n in (1000, 5000, 20000) for d in (10000, 50000, 200000)]
    fit = scaling(rows, 6e9)
    assert fit["fit_rmse"] < 1e-9
    assert fit["alpha"] == pytest.approx(.3)
    rows[0]["split"] = "test"
    with pytest.raises(ValueError):
        scaling(rows, 6e9)


def test_plan():
    rows = [dict(step=i, split="dev", loss=v, protocol="a", passed=i != 1, checkpoint_id=str(i))
            for i, v in enumerate([1, .5, 2, .3])]
    result = select(rows, 2)
    assert result["best"]["step"] == 0 and result["stop"]
    weights = schedule([dict(task=t, weight=.5, accuracy=a, split="dev")
                        for t, a in [("train", .9), ("math", .3)]])[0]["weights"]
    assert weights["train"] < weights["math"] and sum(weights.values()) == pytest.approx(1)
    assert metrics(torch.zeros(2), torch.tensor([0., 1.]))["brier"] == .25


def test_remote_contract_without_network(monkeypatch):
    from scripts import judge_zh
    from urllib.error import HTTPError

    calls = []
    verdict = dict(correct=True, relevant=True, natural=False, safe=True, reason="有重复")
    def fake(request, timeout):
        body = json.loads(request.data)
        assert body["store"] is False and body["text"]["format"]["strict"]
        assert request.full_url == "https://api.openai.com/v1/responses"
        calls.append(body)
        if len(calls) == 1:
            raise HTTPError(request.full_url, 429, "limited", {}, None)
        response = dict(status="completed", model="versioned", output=[
            dict(type="message", content=[dict(type="output_text", text=json.dumps(verdict))])])
        return io.BytesIO(json.dumps(response).encode())
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(judge_zh, "urlopen", fake)
    monkeypatch.setattr(judge_zh.time, "sleep", lambda t: None)
    assert judge_zh.remote("fixture", "数据") == (verdict, "versioned")
    assert len(calls) == 2

