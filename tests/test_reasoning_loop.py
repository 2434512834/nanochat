import json
from pathlib import Path

import pytest

from nanochat.reasoning.scaling import Policy, search
from nanochat.reasoning.tasks import check_cold, isolated
from scripts import self_improve as loop
from scripts.mid_train import compile_plan
from scripts.stage_pipeline import read_manifest
from scripts.training_cycle import publish, validate
from test_checkpoint_manager import make_tokenizer, small_config


def test_budget_and_vote():
    calls = []
    def draw(prompt, cap, seed, temperature):
        calls.append((prompt, cap))
        return ["9","9","4","9"][len(calls)-1], cap
    r = search("2+2", draw, Policy(budget=40), difficulty=.9)
    assert r["answer"] == "4" and r["tokens"] <= 40 and r["attempts"] == 3
    calls.clear()
    r = search("x", draw, Policy(budget=40, refinements=0), difficulty=.9)
    assert r["answer"] == "9" and r["tokens"] == 40
    calls.clear()
    assert search("x", draw, Policy())["attempts"] == 1
    calls.clear()
    r = search("2+2", draw, Policy())
    assert "草稿" in calls[1][0] and r["answer"] is None
    with pytest.raises(ValueError):
        search("x", lambda p,c,*a: ("x", c+1), Policy())


def test_mining():
    rows = [dict(prompt="a", answer="yes", verifier="exact")]
    pred = [dict(first="bad", difficulty=.8, samples=[dict(text=t) for t in ("bad","yes","yes")])]
    data, report = loop.mine(rows, pred)
    assert [r["response"] for r in data] == ["yes"]
    assert report["counts"] == {"duplicates":1, "rejected":1}
    assert not loop.mine(rows, pred, [dict(samples=[dict(text="bad")])])[0]
    for other in (dict(prompt=" Ａ "), dict(prompt="b", parent_id="42")):
        with pytest.raises(ValueError, match="leakage"):
            isolated([dict(rows[0], sample_id=42)], [other])


def test_cold(tmp_path):
    row = dict(prompt="a", teacher="expert", answer="plan\nfinish", response="plan\nfinish",
               verifier="process", environment={"steps":[["plan"],["finish"]]}, skill="plan", budget=15)
    a, b = tmp_path/"a", tmp_path/"b"
    loop.write_rows(a, [row])
    loop.write_rows(b, [dict(row,prompt="b")])
    stage = dict(mode="cold_start", steps=1, gates=[dict(metric="loss")], args=["--train",str(a),"--validation",str(b)])
    validate(dict(stages=[dict(mode="tokenizer"),dict(mode="base",steps=1),dict(mode="sft",steps=1),stage],
                  evaluations=[dict(min_accuracy=0, max_drop=1)]))
    check_cold(stage, make_tokenizer())
    for bad in (dict(response="plan"), dict(budget=1)):
        a.write_text(json.dumps(dict(row,**bad)))
        with pytest.raises(ValueError):
            check_cold(stage, make_tokenizer())


def test_mid(tmp_path):
    spec = json.loads(Path("configs/training/mid_training.json").read_bytes())
    path = tmp_path/"manifest.json"
    publish(path, compile_plan(spec,tmp_path))
    _, stages = read_manifest(path)
    assert len(stages) == 7 and "--fim-rate" in stages[2]["args"]
    assert all(len(stage["gates"]) == 2 for stage in stages)


def test_loop_real_update(tmp_path, monkeypatch):
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len, cfg.compute_dtype = 32, "float32"
    m = GPT(cfg)
    m.init_weights()
    src = tmp_path/"src"
    save_checkpoint(src, 0, m.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    spec = dict(source=dict(dir=str(src),step=0), run_dir=str(tmp_path/"run"), device="cpu",
                steps=1, rounds=2, max_loss_increase=10)
    for split in ("train","validation","dev"):
        spec[split] = str(tmp_path/split)
        loop.write_rows(Path(spec[split]),[dict(prompt=split,answer="a",verifier="exact")])
    out = loop.generate_batch(spec["source"], [dict(prompt="test")], Policy(budget=4), "cpu")
    assert out[0]["tokens"] <= 4
    def generate(source, rows, *a, **kw):
        return [dict(first="b",answer="b",tokens=1,attempts=2,difficulty=.8,samples=[dict(text="a")])]
    monkeypatch.setattr(loop, "generate_batch", generate)
    result = loop.run(spec)
    assert result["reason"] == "patience" and result["source"]["step"] == 0
    assert (tmp_path/"run/round-0/model/meta_000001.json").exists()
    assert not json.loads((tmp_path/"run/round-0/decision.json").read_bytes())["passed"]


def test_mid_real_updates(tmp_path, monkeypatch):
    import sys
    from scripts import stage_pipeline, stage_train
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len, cfg.compute_dtype = 96, "float32"
    m = GPT(cfg)
    m.init_weights()
    source = tmp_path/"base"
    save_checkpoint(source,0,m.state_dict(),None,bind_model_config(cfg),tokenizer=tok)
    spec = json.loads(Path("configs/training/mid_training.json").read_bytes())
    spec.update(source=dict(dir=str(source), step=0), max_replay_increase=1, runtime_args=["--device","cpu"])
    def corpus(name):
        path = tmp_path/(name+".jsonl")
        loop.write_rows(path,[dict(text=name*160)])
        return str(path)
    spec.update(replay=corpus("replay"),replay_validation=corpus("retain"))
    paths = {}
    for s in spec["stages"]:
        name = s["name"]
        s.update(steps=1,context=128 if name in ("long","fusion") else 96, max_increase=1,
                 train=corpus(name),validation=corpus(name+"_val"),tasks={k:paths[k] for k in s["tasks"]})
        paths[name] = s["train"]
    path = tmp_path/"plan.json"
    publish(path, compile_plan(spec,tmp_path))
    def execute(cmd, check):
        assert cmd[2] == "scripts.cpt_train"
        monkeypatch.setattr(sys,"argv",cmd[2:])
        stage_train.main("cpt")
    monkeypatch.setattr(stage_pipeline.subprocess, "run", execute)
    promoted = []
    stage_pipeline.run_pipeline(path,on_promotion=promoted.append)
    assert [r["name"] for r in promoted] == list(paths)


def test_promote_and_seal(tmp_path, monkeypatch):
    spec = dict(source=dict(dir="source",step=0), run_dir=str(tmp_path/"run"),
                steps=1, rounds=3, search={"budget":12})
    for split in ("train","validation","dev","test"):
        spec[split] = str(tmp_path/split)
        loop.write_rows(Path(spec[split]),[dict(prompt=split,answer="a",verifier="exact")])
    calls = []
    def generate(source, rows, *a, **kw):
        assert set(rows[0]) == {"prompt"}
        calls.append(rows[0]["prompt"])
        return [dict(first="b",answer="a" if source["step"] else "b",tokens=1,attempts=1,
                     difficulty=.8,samples=[dict(text="a")])]
    monkeypatch.setattr(loop,"generate_batch",generate)
    monkeypatch.setattr(loop,"source_id",lambda source:dict(source,checkpoint_id=str(source["step"])))
    monkeypatch.setattr(loop,"run_pipeline",lambda manifest:None)
    result = loop.run(spec)
    rejected = loop.run(dict(spec, run_dir=str(tmp_path/"reject")), promotion_check=lambda *_: False)
    assert rejected["source"]["step"] == 0 and rejected["reason"] == "patience"
    assert calls == ["dev","train","dev","test"] * 2
    assert result["source"]["step"] == 1 and result["test"]["accuracy"] == 1


def test_cold_real_update(tmp_path, monkeypatch):
    from scripts import cold_start
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT
    from nanochat.model_config import bind_model_config
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len, cfg.compute_dtype = 64, "float32"
    m = GPT(cfg)
    m.init_weights()
    src = tmp_path/"sft"
    from nanochat.chat_protocol import chat_protocol_record, chat_resume_binding
    from nanochat.checkpoint_manager import tokenizer_sha256
    meta = dict(bind_model_config(cfg), chat_protocol=chat_protocol_record(),
                sft_resume={"format_version": 3, "chat_binding": chat_resume_binding(tokenizer_sha256(tok))})
    save_checkpoint(src,0,m.state_dict(),None,meta,tokenizer=tok)
    a,b = tmp_path/"a",tmp_path/"b"
    for p in (a,b):
        loop.write_rows(p,[dict(prompt=p.name,answer="ok",teacher="human",response="ok",
                                verifier="exact",skill="direct",budget=2)])
    stage = dict(mode="cold_start",steps=1,args=["--device","cpu","--train",str(a),"--validation",str(b)],
                 gates=[dict(split="validation",metric="loss",op="max_increase",value=1)])
    cold_start.run(dict(dir=str(src),step=0),tmp_path/"cold",stage)
    assert (tmp_path/"cold/promoted.json").exists()
