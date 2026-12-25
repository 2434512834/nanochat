import json
import runpy
import sys

import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint, build_model
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts.reward_train import features, fit, load_head, main
from test_checkpoint_manager import make_tokenizer, small_config


def test_reward_auc_uses_raw_scores_and_handles_ties_and_extreme_loss():
    from eval.reward_eval import metrics
    logits = torch.tensor([18., 24., 24., -9., -9., 42.])
    labels = torch.tensor([0., 1., 0., 0., 1., 1.])
    pairs = [(a, b) for a in logits[labels == 1].tolist() for b in logits[labels == 0].tolist()]
    expected = sum((a > b) + .5 * (a == b) for a, b in pairs) / len(pairs)
    assert metrics(logits, labels)["roc_auc"] == pytest.approx(expected)
    extreme = metrics(torch.full((4,), 3e38), torch.zeros(4))
    assert extreme["loss"] == pytest.approx(3e38) and extreme["roc_auc"] is None
    for bad in (float("nan"), float("inf"), 2., -1., .5):
        with pytest.raises(ValueError, match="Invalid reward"):
            metrics(torch.ones(1), torch.tensor([bad]))


def test_rank_documents_orders_saturated_scores_and_publishes_only_complete_file(tmp_path):
    from eval.reward_eval import _rank_documents
    rows = [dict(text=t) for t in ("a", "b", "c", "d")]
    path = tmp_path / "ranked"
    for bad in (float("inf"), -float("inf"), float("nan")):
        with pytest.raises(ValueError, match="quality"):
            _rank_documents(path, rows, torch.tensor([bad, 0., 1., 2.]), "sha")
        assert not path.exists()
    logits = torch.tensor([18., 24., 24., -1.])
    with pytest.raises(UnicodeEncodeError):
        _rank_documents(path, [*rows[:3], dict(text=chr(0xd800))], logits, "sha")
    assert not list(tmp_path.iterdir())
    _rank_documents(path, rows, logits, "sha")
    saved = path.read_bytes()
    assert [json.loads(s)["text"] for s in saved.splitlines()] == ["b", "c", "a", "d"]
    with pytest.raises(FileExistsError):
        _rank_documents(path, rows, -logits, "sha")
    assert path.read_bytes() == saved


@pytest.fixture
def tiny():
    torch.manual_seed(37)
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.compute_dtype = "float32"
    cfg.sequence_len = 192
    model = GPT(cfg)
    model.init_weights()
    return model, tok


@pytest.mark.parametrize("kind", ["process", "outcome"])
def test_rewards(tiny, kind):
    model, tok = tiny
    rows = [dict(prompt="求和", completions=["一加一等于二", "所以结果是三"], labels=[1, 0])]
    if kind == "outcome":
        rows = [dict(prompt="求和", response=r, label=i) for i, r in enumerate(["三", "二"])]
    x, y = features(model, tok, rows, kind)
    assert x.shape == (2, model.config.n_embd)
    assert not x.requires_grad
    assert fit((x, y), (x, y), kind, 5)["loss"] < 0.694
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("multi_turn", [False, True])
def test_online(tiny, tmp_path, monkeypatch, multi_turn):
    model, tok = tiny
    src, head, out = [tmp_path / n for n in ("source", "head.pt", "out")]
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tok)

    def data(name, prompt):
        path = tmp_path / name
        if multi_turn:
            prompt = [dict(role="user", content=name), dict(role="assistant", content="好"),
                      dict(role="user", content=prompt)]
        path.write_text(json.dumps(dict(prompt=prompt, chosen="可以", rejected="不行")) + "\n")
        return str(path)

    train, dev, held = data("train", "借我一支笔好吗"), data("dev", "请帮忙"), data("held", "能帮我开门吗")
    base = ["entry", "--source-dir", str(src), "--source-step", "0", "--device", "cpu", "--train", train]
    monkeypatch.setattr(sys, "argv", base + ["--kind", "pair", "--validation", dev, "--output", str(head)])
    main()
    with pytest.raises(ValueError, match="matching"):
        load_head(head, "wrong", "cpu")

    args = base + ["--online-reward", str(head), "--steps", "1", "--output-dir", str(out), "--validation"]
    if multi_turn:
        from nanochat.training_routes.admission import prompt_key
        known = torch.load(head, map_location="cpu", weights_only=True)["prompts"]
        assert set(known) == {prompt_key(s).hex() for s in ("train", "dev", "借我一支笔好吗", "请帮忙")}
    monkeypatch.setattr(sys, "argv", args + [dev])
    with pytest.raises(ValueError, match="unseen"):
        runpy.run_module("scripts.chat_dpo", run_name="__main__")
    monkeypatch.setattr(sys, "argv", args + [held])
    stop = tok.encode_special("<|assistant_end|>")
    monkeypatch.setattr(GPT, "generate", lambda *a, **k: iter(tok.encode("重复") + [stop]))
    with pytest.raises(ValueError, match="distinct"):
        runpy.run_module("scripts.chat_dpo", run_name="__main__")
    replies = iter(["不行", "可以"])
    def generate(self, prefix, *a, **k):
        if multi_turn:
            history = json.loads((tmp_path / "train").read_text())["prompt"]
            assert prefix == tok.render_for_completion({"messages": history + [dict(role="assistant", content="")]})
        return iter(tok.encode(next(replies)) + [stop])
    monkeypatch.setattr(GPT, "generate", generate)
    runpy.run_module("scripts.chat_dpo", run_name="__main__")
    updated, _, meta = build_model(out, 1, torch.device("cpu"), "eval")
    assert meta["stage_training"]["settings"]["reward_sha256"]
    assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), updated.parameters()))


def test_dialogue_stages(tiny, tmp_path, monkeypatch):
    from scripts.dialogue_zh import export, corpus, evaluate
    from scripts.stage_pipeline import read_manifest
    from nanochat.training_routes.pipeline_audit import audit_stage_splits

    model, tok = tiny
    src = tmp_path / "source"
    root = tmp_path / "recipe"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tok)
    export(root, src, 0, 2)
    def groups(name):
        return {row["group_id"]: row["prompt"] for row in
                map(json.loads, (root / name).read_text(encoding="utf8").splitlines())}
    online = groups("online.jsonl")
    assert online == groups("reward.train")
    assert len(online["t17"]) == len(groups("online.dev")["d07"]) == 3
    assert not online.keys() & groups("reward.dev").keys()
    assert online.keys() | groups("reward.dev").keys() == groups("train.dpo").keys()
    _, stages = read_manifest(root / "pipeline.json")
    assert set(audit_stage_splits(stages)) == {"distill", "dpo", "cpt"}
    step = 0
    for stage in stages:
        entry = {"cpt": "cpt_train", "distill": "distill_train", "dpo": "chat_dpo"}[stage["mode"]]
        args = [entry, "--source-dir", str(src), "--source-step", str(step), "--steps", "2",
                "--device", "cpu", "--output-dir", stage["output_dir"], *stage["args"]]
        monkeypatch.setattr(sys, "argv", args)
        runpy.run_module("scripts." + entry, run_name="__main__")
        src, step = stage["output_dir"], 2
    monkeypatch.setattr(GPT, "generate", lambda *a, **k: iter(tok.encode("好") + [tok.encode_special("<|assistant_end|>")]))
    evaluate(src, step, "dev", tmp_path / "results", "cpu")
    reports = [json.loads(line) for line in (tmp_path / "results").read_text().splitlines()]
    assert len(reports) == len(corpus()["dev"])
    assert all(r["response"] == "好" and r["review"] == "pending" for r in reports)


def test_multiturn_reward_pooling_excludes_history(tiny):
    from scripts.reward_train import _feature_inputs
    from nanochat.training_routes.admission import SplitGuard, preference_prompt
    _, tok = tiny
    history = [dict(role="system", content="简短"), dict(role="user", content="记下红色"),
               dict(role="assistant", content="好的"), dict(role="user", content="什么颜色？")]
    row = dict(prompt=history, chosen="红", rejected="绿")
    inputs = list(_feature_inputs(tok, [row], "pair", 192))
    assert len(inputs) == 2
    for (ids, start, end, label), text in zip(inputs, ["红", "绿"], strict=True):
        assert ids[start:end] == tok.encode(text) and label == 1
        assert tok.encode_special("<|assistant_end|>") in ids[:start]
    with pytest.raises(ValueError, match="user"):
        preference_prompt(history[:-1])
    guard = SplitGuard("dpo", reward=True)
    guard.check(row, True)
    with pytest.raises(ValueError, match="leakage"):
        guard.check(dict(prompt="记下红色"), False)


def test_student_trajectory(tiny, tmp_path, monkeypatch):
    model, tok = tiny
    src, out = tmp_path / "model", tmp_path / "student"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tok)
    args = ["distill_train", "--source-dir", str(src), "--source-step", "0", "--teacher-dir",
            str(src), "--teacher-step", "0", "--steps", "1", "--device", "cpu", "--output-dir",
            str(out), "--soft-weight", "1", "--on-policy-fraction", "1"]
    for name, prompt in [("train", "几点了"), ("validation", "日期")]:
        path = tmp_path / name
        path.write_text(json.dumps(dict(prompt=prompt, response="未知", teacher="local")))
        args.extend(["--" + name, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    calls = []
    def generate(self, prefix, *a, **kw):
        calls.append(prefix)
        yield from tok.encode("现在不知道")
        yield tok.encode_special("<|assistant_end|>")
    monkeypatch.setattr(GPT, "generate", generate)
    runpy.run_module("scripts.distill_train", run_name="__main__")
    assert len(calls) == 1 and calls[0][-1] == tok.encode_special("<|assistant_start|>")
    assert (out / "meta_000001.json").exists()


def test_review_admission(tmp_path):
    from scripts.dialogue_zh import corpus
    from scripts.post_train import digest
    from scripts.review_zh import admit

    row = corpus()["train"][0]
    items, reviews = [], []
    for correct, reply in [(True, row["chosen"]), (False, row["rejected"])]:
        item = dict(generator="local", group_id=row["group_id"], prompt=row["prompt"], response=reply)
        items.append(dict(**item, candidate_id=digest(item)))
        reviews.append(dict(candidate_id=digest(item), reviewer="fixture", reason="测试标签",
                            safe=True, natural=True, relevant=True, correct=correct))
    admit(items, reviews, tmp_path / "accepted")
    assert json.loads((tmp_path / "accepted/dpo.jsonl").read_text())["chosen"] == row["chosen"]
    items[0]["response"] = "替换后的回答"
    with pytest.raises(ValueError, match="Changed"):
        admit(items, reviews, tmp_path / "bad")


@pytest.mark.parametrize("kind", ["process", "outcome", None])
def test_verified_update(tiny, tmp_path, monkeypatch, kind):
    from scripts.stage_train import main as train
    model, tok = tiny
    src = tmp_path / "source"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tok)
    _, _, meta = build_model(src, 0, torch.device("cpu"), "eval")
    out = tmp_path / "rlvr"
    args = ["entry", "--device", "cpu", "--source-dir", str(src), "--source-step", "0",
            "--steps", "1", "--output-dir", str(out), "--group-size", "2", "--verifier", "numeric_last"]
    for key, prompt in [("train", "一加一"), ("validation", "二乘一")]:
        path = tmp_path / key
        path.write_text(json.dumps(dict(prompt=prompt, response="2", teacher="rule")))
        args.extend(["--" + key, str(path)])
    if kind:
        head = tmp_path / "reward"
        torch.save(dict(kind=kind, prompts=[], weight=torch.ones(model.config.n_embd),
                        bias=0., source=meta["checkpoint_id"]), head)
        args.extend(["--online-reward", str(head)])
    monkeypatch.setattr(sys, "argv", args)
    replies = iter(["3", "计算\n2", "3", "2"])
    stop = tok.encode_special("<|assistant_end|>")
    monkeypatch.setattr(GPT, "generate", lambda *a, **kw: iter(tok.encode(next(replies)) + [stop]))
    train("rlvr")
    updated, _, result = build_model(out, 1, torch.device("cpu"), "eval")
    assert result["stage_training"]["objective"] == "rlvr"
    assert result["stage_training"]["before"]["validation"]["verified_accuracy"] == 0
    assert result["stage_training"]["after"]["validation"]["verified_accuracy"] == 1
    assert any(not torch.equal(x, y) for x, y in zip(model.parameters(), updated.parameters()))



def test_quality_head(tiny):
    model, tok = tiny
    rows = [dict(text="今天天气真好", label=True), dict(text="???", label=False)]
    x, y = features(model, tok, rows, "quality")
    assert x.shape[0] == len(y) == 2 and not x.requires_grad
    assert torch.isfinite(fit((x, y), (x, y), "quality", 4)["weight"]).all()


def test_multiturn_rlvr_and_holdout(tiny):
    from nanochat.training_routes.admission import SplitGuard
    from scripts.stage_train import encode_row
    _, tok = tiny
    messages = [{"role": "user", "content": "登记红色"},
                {"role": "assistant", "content": "已登记"},
                {"role": "user", "content": "什么颜色"},
                {"role": "assistant", "content": "红色"}]
    row = dict(messages=messages, answer="红色", split="train")
    guard = SplitGuard("rlvr")
    guard.check(row, False)
    ((_, targets),), = encode_row(row, "rlvr", tok, 192)
    assert tok.decode([t for t in targets if t != -100][:-1]) == "红色"
    with pytest.raises(ValueError, match="Forbidden"):
        guard.check(dict(row, split="test"), False)
    with pytest.raises(ValueError, match="Conflicting"):
        guard.check(dict(row, answer="蓝色"), False)
    guard.check(dict(row, split="dev"), True)
    with pytest.raises(ValueError, match="leakage"):
        guard.check(row, False)



def test_quality_ranking_and_independent_eval(tiny, tmp_path, monkeypatch, capsys):
    from scripts import reward_eval
    model, tok = tiny
    src, head = tmp_path / "src", tmp_path / "quality.pt"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tok)
    base = ["test", "--source-dir", str(src), "--source-step", "0"]
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.jsonl"
        path.write_text("".join(json.dumps(dict(text=f"{i} {t}", label=j))+"\n"
                                for j, t in enumerate(["???", "今天晴天"])))
        paths.append(str(path))
    monkeypatch.setattr(sys, "argv", base + ["--kind", "quality", "--train", paths[0],
                                            "--validation", paths[1], "--output", str(head)])
    main()
    args = base + ["--head", str(head), "--data"]
    monkeypatch.setattr(sys, "argv", args + [paths[0]])
    with pytest.raises(ValueError, match="overlaps"):
        reward_eval.main()
    monkeypatch.setattr(sys, "argv", args + [paths[2]])
    reward_eval.main()
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["rows"] == 2 and 0 <= report["ece"] <= 1
    output = tmp_path / "ranked"
    monkeypatch.setattr(sys, "argv", args + [paths[2], "--rank-output", str(output)])
    reward_eval.main()
    scores = [json.loads(line)["quality_score"] for line in output.read_text().splitlines()]
    assert len(scores) == 2 and scores == sorted(scores, reverse=True)

