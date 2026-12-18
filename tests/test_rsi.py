import json
from dataclasses import asdict

import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT
from rsi import controller, curriculum
from test_checkpoint_manager import make_tokenizer, small_config


def test_disjoint():
    tasks = curriculum.partition(42, 8, 4)
    keys = [(q.a, q.b) for rows in tasks.values() for q in rows]
    assert all(a <= b for a, b in keys)
    assert len(set(keys)) == len(keys) == 6 * 3 * 8
    assert tasks["selection"] == curriculum.partition(42, 8, 1)["selection"]


def test_mining(monkeypatch):
    rows = [curriculum.Problem(10, 11, 0), curriculum.Problem(10, 12, 0)]
    answers = iter(["20", "21", None, "22!"])
    monkeypatch.setattr(curriculum, "predict", lambda *a, **kw: next(answers))
    info, kd, dpo = curriculum.mine(None, None, rows, "self", 42, lambda: None)
    assert info == dict(errors=[2, 0, 0], level=0, verified=1)
    assert [r["teacher"] for r in kd] == ["self", "integer_answer"]
    assert dpo == [dict(prompt="10+11=", chosen="21", rejected="20")]


def test_gate():
    gate = controller.improves
    assert gate([0, 1, 1], [1, 1, 1], 2., 2.01, .02)
    assert not gate([0, 1, 1], [2, 0, 1], 2., 2.01, .02)
    assert not gate([0, 1, 1], [0, 1, 1], 2., 2., .02)
    assert not gate([0, 1, 1], [1, 1, 1], 2., 2.03, .02)


def cli(tmp_path):
    torch.manual_seed(5)
    tok = make_tokenizer()
    config = small_config(tok)
    config.sequence_len = 32
    model = GPT(config)
    model.init_weights()
    save_checkpoint(tmp_path / "base", 1, model.state_dict(), None, {"model_config": asdict(config)}, tokenizer=tok)
    (tmp_path / "general").write_text('{"text":"a general document"}')
    return ["--source", str(tmp_path / "base"), "--source-step", "1", "--general", str(tmp_path / "general"),
            "--device", "cpu", "--output", str(tmp_path / "archive"), "--count", "2", "--rounds", "2",
            "--steps", "3", "--lr", "0.0001", "--max-bpb-increase", "1"]


def test_real_search(tmp_path):
    args = cli(tmp_path)
    state = controller.main(args)
    assert state == json.loads((tmp_path / "archive/archive.json").read_text())
    assert state["status"] == "completed"
    assert len(state["history"]) == 2
    assert state["best"] == state["initial"]
    trials = [h["trials"][0] for h in state["history"]]
    assert any(t["status"] == "rejected_selection" for t in trials)
    assert all(t["status"].startswith("rejected") for t in trials)
    with pytest.raises(FileExistsError):
        controller.main(args)


def test_promote_and_inherit(tmp_path, monkeypatch):
    args = cli(tmp_path)
    monkeypatch.setattr(curriculum, "predict", lambda *a, **kw: "0")
    # Force improving validation losses and one selection gain to test the
    # positive control path independently of the random model's capabilities.
    scores = iter([[0, 0, 0]] + [[1, 0, 0]] * 4)
    monkeypatch.setattr(controller, "score", lambda *args: next(scores))
    losses = iter([2., 1.] * 4)
    monkeypatch.setattr("scripts.post_train.evaluate",
                        lambda *a, **kw: dict(loss=next(losses), general_bpb=2.))
    state = controller.main(args)
    best = state["best"]
    assert best != state["initial"]
    assert state["history"][1]["parent"] == best
    assert {t["kind"] for t in state["history"][0]["trials"]} == {"kd", "dpo"}


def test_timeout(tmp_path, monkeypatch):
    args = cli(tmp_path)
    def timeout(self):
        raise TimeoutError("budget")
    monkeypatch.setattr(controller.Controller, "check", timeout)
    with pytest.raises(TimeoutError):
        controller.main(args)
    assert json.loads((tmp_path / "archive/archive.json").read_text())["status"] == "timeout"


def test_changed_training_file_blocks_second_trial(tmp_path, monkeypatch):
    args = cli(tmp_path) + ["--lr", "0.0001", "0.0002"]
    original = controller.Controller.trial

    def tamper(self, folder, parent, train, kind, lr, seed, record):
        original(self, folder, parent, train, kind, lr, seed, record)
        train.write_text("{}")

    monkeypatch.setattr(controller.Controller, "trial", tamper)
    with pytest.raises(ValueError, match="Training data changed"):
        controller.main(args)
    state = json.loads((tmp_path / "archive/archive.json").read_text())
    assert state["status"] == "failed"
    assert state["best"] == state["initial"]


def test_archive_rejects_overlap(tmp_path):
    args = cli(tmp_path)
    prompt = curriculum.partition(42, 2, 2)["selection"][0].prompt
    (tmp_path / "general").write_text(json.dumps({"text": prompt}))
    with pytest.raises(ValueError, match="overlaps"):
        controller.main(args)
