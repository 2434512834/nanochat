import runpy
import sys

import pytest
import torch

from scripts.daily_zh import export, load, records, reward, answer, evaluate
from test_checkpoint_manager import make_tokenizer, small_config
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config


def test_daily_verification(tmp_path):
    splits = load()
    r = splits["train"][0]
    assert not list(records(r, ["物流/询问"]))
    pair = dict(records(r, ["", "居家/告知", "物流/请求", "物流/询问"]))["dpo"]
    assert pair["rejected"] == "物流/询问"
    assert reward(r, "物流/请求/询问") == 0
    assert reward(r, "物流/询问") == 0.5
    assert len(list(records(r, ["物流/请求", "物流/询问"]))) == 2
    with pytest.raises(ValueError):
        export(tmp_path / "bad", {splits["test"][0]["text"]: []})
    assert evaluate("dev", {r["text"]: answer(r) for r in splits["dev"]})["exact"] == 1


def test_daily_chain(tmp_path, monkeypatch):
    data = tmp_path / "daily"
    export(data)
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.sequence_len = 192
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()
    source = tmp_path / "initial"
    step = 0
    save_checkpoint(source, step, model.state_dict(), None, bind_model_config(config), tokenizer=tokenizer)
    for task, entry in [("cpt", "cpt_train"), ("distill", "distill_train"), ("dpo", "chat_dpo")]:
        out = tmp_path / task
        monkeypatch.setattr(sys, "argv", [
            entry, "--source-dir", str(source), "--source-step", str(step),
            "--output-dir", str(out), "--device", "cpu", "--steps", "1",
            "--train", str(data / f"train.{task}.jsonl"),
            "--validation", str(data / f"dev.{task}.jsonl"),
        ])
        runpy.run_module("scripts." + entry, run_name="__main__")
        updated, _, meta = build_model(out, 1, torch.device("cpu"), "eval")
        assert any(not torch.equal(updated.state_dict()[k], v) for k, v in model.state_dict().items())
        assert meta["stage_training"]["after"]["validation"]["loss"] >= 0
        source, step, model = out, 1, updated

    from scripts.daily_policy import classify, update
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    with pytest.raises(ValueError):
        update(model, tokenizer, optimizer, load()["test"][0])
    assert 0 <= update(model, tokenizer, optimizer, load()["train"][0]) <= 1
    model.eval()
    print("dev constrained accuracy", classify(model, tokenizer))


def test_daily_export_guard(tmp_path):
    from nanochat.training_routes.admission import SplitGuard
    from scripts.daily_zh import sample_id

    r = load()["train"][0]
    guard = SplitGuard("cpt")
    guard.check(dict(text=r["text"], sample_id=sample_id(r)), True)
    for mode, item in records(r):
        with pytest.raises(ValueError, match="leakage"):
            SplitGuard(mode, held_out=guard.held_out).check(item, False)
    with pytest.raises(ValueError):
        export(tmp_path / "bad", {r["text"]: "invalid"})
    assert not (tmp_path / "bad").exists()


def test_daily_gradient(monkeypatch):
    from scripts import daily_policy as daily

    monkeypatch.setattr(daily, "LABELS", ("物流/请求", "物流/告知", "居家/邀请"))
    tokenizer = make_tokenizer()
    config = small_config(tokenizer)
    config.sequence_len = 192
    config.compute_dtype = "float32"
    student, teacher = GPT(config), GPT(config)
    student.init_weights()
    teacher.init_weights()
    row = load()["train"][0]
    logp = daily.policy(student, tokenizer, row, batch=2)
    target = daily.policy(teacher, tokenizer, row, batch=2).detach().exp()
    objective = logp.exp() @ torch.tensor([1., .5, 0.]) + target @ logp
    (-objective).backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
    reference = [p.grad.clone() for p in student.parameters() if p.grad is not None]
    daily.update(student, tokenizer, torch.optim.SGD(student.parameters(), lr=0.), row, teacher, batch=2)
    actual = [p.grad for p in student.parameters() if p.grad is not None]
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)
    assert all(p.grad is None for p in teacher.parameters())
