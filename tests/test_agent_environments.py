import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nanochat.agent.session import Session, verify_actions
from nanochat.agent.trajectories import verified_episode
from nanochat.rollout import specification, sample_group
from nanochat.training_routes.encoding import encode_row
from nanochat.rollout import prompt
from test_checkpoint_manager import make_tokenizer


ROOT = Path("nanochat/agent/examples")
CODE, DOC, TABLE = [json.loads(x) for x in (ROOT/"train.jsonl").read_text().splitlines()]


def perform(session, tool, **kwargs):
    return json.loads(session.step(json.dumps(dict(tool=tool,**kwargs))))


def test_stats_optional_operation():
    env = dict(files={"a.csv": "x\n1\n3\n8\n"}, tools=["stats"], goal={"answer": 3})
    args = dict(path="a.csv", column="x")
    full = perform(Session(env), "stats", **args)["result"]
    assert full == dict(count=3, sum=12, mean=4, median=3, min=1, max=8)
    for op in ("sum", "mean", "median", "max"):
        assert perform(Session(env), "stats", operation=op, **args)["result"] == {op: full[op]}
    assert not perform(Session(env), "stats", operation="other", **args)["ok"]


def test_reference_and_hidden_tests():
    for row in (CODE,DOC,TABLE):
        specification(row,"mixed",row["answer"])
    env = CODE["environment"]
    actions = json.loads(CODE["answer"])
    # Fits the public example only.
    actions[2]["new"] = "5"
    assert not verify_actions(actions, env)
    assert not verify_actions([{"tool":"finish"}],env)
    assert not verify_actions(json.loads(CODE["answer"])+[{"tool":"finish"}],env)


def test_virtual_only(tmp_path):
    env = dict(files={"a":"one"},tools=["read","edit","write","move","delete"],goal={"answer":1})
    a, b = Session(env), Session(env)
    for name in (str(tmp_path/"escape"), "../escape", "C:\\x", "dir/../../a", "/etc/passwd"):
        assert not perform(a,"write",path=name,text="x")["ok"]
    assert not (tmp_path/"escape").exists()
    assert perform(a,"edit",path="a",old="one",new="two")["ok"]
    assert perform(a,"move",path="a",to="nested/b")["ok"]
    assert perform(a,"read",path="nested/b")["result"]["data"] == ["two"]
    assert perform(a,"delete",path="nested/b")["ok"]
    assert not a.workspace.files and b.workspace.files == env["files"] == {"a":"one"}


def test_tool_denials():
    db = Session(TABLE["environment"])
    for sql in ("DELETE FROM sales","ATTACH DATABASE ':memory:' AS db","SELECT * FROM sqlite_master",
                "SELECT 1; SELECT 2","PRAGMA database_list"):
        assert not perform(db,"sql",query=sql)["ok"]
    assert perform(db,"sql",query="SELECT SUM(amount) FROM sales")["result"]["rows"] == [[17]]
    py = Session(dict(files={"f":"def f(): return open('/etc/passwd')"},tools=["python"]))
    assert not perform(py,"python",path="f",function="f")["ok"]
    assert not perform(py,"write",path="f",text="ignored")["ok"]


def test_evidence_and_recovery():
    env = DOC["environment"]
    actions = json.loads(DOC["answer"])
    def respond(msgs,turn):
        if turn == 0:
            return "bad JSON"
        if turn == 1:
            assert json.loads(msgs[-1]["content"])["ok"] is False
        return json.dumps(actions[turn-1])
    assert verified_episode("p",[],respond,"agent","",env)
    actions[-1]["evidence"] = [["old",0]]
    assert not verify_actions(actions,env)
    large = Session(dict(env, documents={"notice":"a"*5000}))
    assert not perform(large,"document",id="notice")["ok"]
    assert not large.evidence
    short = Session(dict(env,max_steps=1))
    short.step("invalid")
    assert short.done and not short.passed
    with pytest.raises(ValueError):
        short.step("again")


def test_rlvr_feedback_and_mask():
    tok = make_tokenizer()
    example = next(encode_row(CODE,"rlvr",tok,2048))
    spec = specification(CODE,"mixed",CODE["answer"])
    end = tok.encode_special("<|assistant_end|>")
    actions = json.loads(CODE["answer"])
    generated = []
    def generate(prefix,budget,**kw):
        text = tok.decode(prefix)
        assert "-8" not in text
        if '"passed": true' in text:
            action = actions[-1]
        elif '"changed": "main.py"' in text:
            action = actions[4]
        elif '"actual": 1' in text:
            action = actions[2]
        else:
            action = actions[0]
        tokens = tok.encode(json.dumps(action))+[end]
        generated.extend(tokens)
        return tokens
    [(seq, reward)] = sample_group(SimpleNamespace(generate=generate),tok,example,None,2048,
                                    SimpleNamespace(reply_budget=256),None,True,{prompt(example):spec})
    assert reward == 1
    assert [x for x in seq[1] if x != -100] == generated
    assert len(seq[0]) == len(seq[1])


def test_agent_training_step(tmp_path, monkeypatch):
    import sys
    import torch
    from nanochat.agent.train import main
    from nanochat.gpt import GPT
    from nanochat.checkpoint_manager import save_checkpoint, build_model
    from nanochat.model_config import bind_model_config
    from test_checkpoint_manager import small_config

    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len, cfg.compute_dtype = 256, "float32"
    model = GPT(cfg)
    model.init_weights()
    src, out = tmp_path/"src", tmp_path/"out"
    save_checkpoint(src,0,model.state_dict(),None,bind_model_config(cfg),tokenizer=tok)
    for split, value in [("train","green"),("validation","blue")]:
        env = dict(interactive=True, tools=["read"], files={"color":value}, max_steps=2,
                   goal=dict(required=["read"],answer=value))
        ref = [dict(tool="read",path="color"),dict(tool="finish",answer=value)]
        row = dict(prompt="read color "+split,answer=json.dumps(ref),environment=env,verifier="agent")
        (tmp_path/split).write_text(json.dumps(row))

    def respond(self, prefix, budget, *, seed, temperature):
        visible = tok.decode(prefix)
        if '"data":' not in visible:
            assert "green" not in visible and "blue" not in visible
            action = dict(tool="read",path="color")
        else:
            answer = "green" if "green" in visible else "blue"
            action = dict(tool="finish",answer=answer if not temperature or seed%2 else "red")
        return iter(tok.encode(json.dumps(action))+[tok.encode_special("<|assistant_end|>")])

    monkeypatch.setattr(GPT,"generate",respond)
    monkeypatch.setattr(sys,"argv",["agent","--source-dir",str(src),"--source-step=0","--output-dir",str(out),
        "--train",str(tmp_path/"train"),"--validation",str(tmp_path/"validation"),"--device=cpu",
        "--steps=1","--group-size=8","--reply-budget=64","--joint-policy","--turn-discount=.9"])
    main()
    trained, _, meta = build_model(out,1,torch.device("cpu"),"eval")
    assert meta["stage_training"]["after"]["validation"]["verified_accuracy"] == 1
    assert any(not torch.equal(a,b) for a,b in zip(model.parameters(),trained.parameters()))
