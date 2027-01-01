import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat.checkpoint_manager import save_checkpoint, load_optimizer_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.rollout.service import snapshot, send
from nanochat.training_routes.joint import JointControl, check_retention, credit
from test_checkpoint_manager import make_tokenizer, small_config


def setup():
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len, cfg.compute_dtype = 128, "float32"
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend(torch.device("cpu"), "sdpa")
    return tok, model.eval()


def test_control():
    args = SimpleNamespace(task_controls='{"b":{"kl":0.5}}', kl_coef=.1, kl_target=.01)
    group = SimpleNamespace(size=1)
    c = JointControl(["a","b"], args)
    c.begin()
    r,h = c.shape("a", [(None,0,(10,), "", .25), (None,1,(8,), "", 0)], 10, .1)
    assert r[0] < 0 and h == 1
    c.shape("b", [(None,0,(10,), "loop", 0)]*2, 10, .9)
    scales, report = c.finish(group,"cpu")
    assert scales["a"] > scales["b"] and report["a"]["conflicts"] == 1
    assert report["b"]["loops"] == 2 and c.state["b"]["visits"] == [0,0,2]
    c.adjust_kl({"a":[.1,1],"b":[.1,1]},group,"cpu",report)
    assert c.state["a"]["beta"] > .1 > c.state["b"]["beta"]
    torch.testing.assert_close(credit([2,1,2],1.,.5,"cpu"),torch.tensor([.25,.25,.5,1.,1.]))
    with pytest.raises(ValueError):
        c.shape("a",[(None,float("nan"),(1,),"",0)],8,.5)


def test_retention():
    args = SimpleNamespace(max_retention_drop=.05,max_loss_drift=.1)
    best = {"validation":{"domain_accuracy_a":.8,"loss":1.}}
    assert not check_retention(best,{"validation":{"domain_accuracy_a":.9,"loss":.9}},args)
    assert len(check_retention(best,{"validation":{"domain_accuracy_a":.84,"loss":1.1}},args)) == 2
    assert best["validation"]["domain_accuracy_a"] == .9


def test_service(tmp_path, monkeypatch):
    tok, model = setup()
    args = SimpleNamespace(rollout_queue=str(tmp_path),rollout_timeout=120)
    with snapshot(model,tok,args,1) as remote:
        with subprocess.Popen([sys.executable,"-m","scripts.rollout_worker","--queue",str(tmp_path),"--once"]) as proc:
            got = list(remote.generate([4,5],3,temperature=0.,seed=7))
            assert proc.wait(timeout=60) == 0
        want = list(model.generate([4,5],3,temperature=0.,seed=7))
        assert got == want[:len(got)]
        def stale(path, record):
            send(path.with_suffix(".result"),dict(key=record["key"],version="old",tokens=[1]))
        monkeypatch.setattr("nanochat.rollout.service.send",stale)
        with pytest.raises(ValueError,match="Stale"):
            remote.generate([4],3,temperature=0.,seed=1)


def test_joint_resume(tmp_path, monkeypatch, capsys):
    from scripts.stage_train import main
    tok, model = setup()
    src, out = tmp_path/"source",tmp_path/"out"
    save_checkpoint(src,0,model.state_dict(),None,bind_model_config(model.config),tokenizer=tok)
    for split in ("train","other","validation"):
        row = dict(prompt=split,answer="ok",verifier="exact",domain=split,difficulty=.6)
        if split == "train":
            row["agent_steps"] = [{"action":"go","observation":"done"}]
        (tmp_path/split).write_text(json.dumps(row))
    sched = tmp_path/"schedule.json"
    sched.write_text(json.dumps([dict(start_step=1,weights={"train":1}),
                                 dict(start_step=2,weights={"other":1})]))
    def reply(self,prefix,*a,**kw):
        first = prefix.count(tok.encode_special("<|assistant_start|>")) == 1
        if first and tok.decode(prefix).find("train") >= 0:
            text = "go"
        else:
            text = "ok" if kw["seed"] % 2 else "no"
        return iter(tok.encode(text)+[tok.encode_special("<|assistant_end|>")])
    monkeypatch.setattr(GPT,"generate",reply)
    cmd = ["rlvr","--source-dir",str(src),"--source-step=0","--output-dir",str(out),
           "--train",str(tmp_path/"train"),"--task","other",str(tmp_path/"other"),
           "--sampling-schedule",str(sched),"--validation",str(tmp_path/"validation"),
           "--device=cpu","--steps=2","--save-every=1","--joint-policy","--verifier=mixed",
           "--turn-discount=.9","--group-size=8","--retention-every=1","--kl-coef=.01",
           "--policy-epochs=2","--kl-target=.1","--task-controls", '{"other":{"kl":0.2}}',
           "--joint-rollout-audit"]
    monkeypatch.setattr(sys,"argv",cmd)
    main("rlvr")
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"policy_version"' in line]
    assert len(reports) == 2
    assert reports[0]["tasks"]["train"]["answer_tokens"] > 0
    assert reports[1]["tasks"]["other"]["active_groups"] == 1
    for row, task in zip(reports, ("train", "other")):
        stats = row["tasks"][task]
        assert stats["entropy"] > 0 and stats["mean_abs_advantage"] > 0
        assert stats["successful_updates"] == 2
        assert stats["generated_tokens"] >= stats["answer_tokens"] > 0
    completed = out.rename(tmp_path/"completed")
    shutil.copytree(completed,out,ignore=shutil.ignore_patterns("*000002*"))
    monkeypatch.setattr(sys,"argv",cmd+["--resume-step=1"])
    main("rlvr")
    def state(path):
        return load_optimizer_checkpoint(path,2,torch.device("cpu"))
    result = state(out)
    assert result["joint_control"] == state(completed)["joint_control"]
    assert result["joint_control"]["other"]["count"] == 8
    assert "domain_accuracy_validation" in result["retention"]["validation"]
    torch.testing.assert_close(torch.load(out/"model_000002.pt",weights_only=True)["model_state_dict"],
                               torch.load(completed/"model_000002.pt",weights_only=True)["model_state_dict"],rtol=0,atol=0)


def test_example_and_lag(monkeypatch):
    from scripts.stage_train import main
    from scripts.stage_pipeline import read_manifest
    from nanochat.training_routes.joint import JointControl
    source, stages = read_manifest(Path("configs/training/joint_control.json"))
    args = stages[0]["args"]
    config = json.loads(args[args.index("--task-controls")+1])
    assert set(config) == {"train","agent"}
    JointControl(config, SimpleNamespace(task_controls=json.dumps(config),kl_target=.02,kl_coef=.01))
    monkeypatch.setattr(sys,"argv",["rlvr","--source-dir",source["dir"],"--source-step=100",
                        "--output-dir=out","--steps=3",*args,"--max-policy-lag=0"])
    with pytest.raises(SystemExit) as error:
        main("rlvr")
    assert error.value.code == 2


def test_formal_joint_pipeline_binds_controller_and_checkpoint(tmp_path, monkeypatch):
    from scripts import stage_pipeline, stage_train

    tok, model = setup()
    source, output = tmp_path / "base", tmp_path / "joint"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tok)
    for split in ("train", "science", "validation"):
        row = dict(prompt=split, answer="ok", verifier="exact", domain=split, difficulty=.6)
        (tmp_path / split).write_text(json.dumps(row), encoding="utf8")
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps([dict(start_step=1, weights={"train": 1}),
                                    dict(start_step=2, weights={"science": 1})]), encoding="utf8")
    path = tmp_path / "pipeline.json"
    gates = [dict(split="validation", metric="verified_accuracy", op="min", value=0.)]
    args = [f"--train={tmp_path / 'train'}", "--task", "science", str(tmp_path / "science"),
            f"--validation={tmp_path / 'validation'}", f"--sampling-schedule={schedule}",
            "--device=cpu", "--group-size=8"]
    stage = dict(mode="joint", name="joint", steps=2, output_dir=str(output), gates=gates)

    def write_manifest(options):
        plan = dict(version=1, profile="formal", source=dict(dir=str(source), step=0),
                    stages=[dict(stage, args=options)])
        path.write_text(json.dumps(plan), encoding="utf8")

    write_manifest(args)
    with pytest.raises(ValueError, match="explicit --joint-policy"):
        stage_pipeline.read_manifest(path)
    write_manifest([*args, "--joint-policy", "--verifier", "exact"])
    with pytest.raises(ValueError, match="mixed verifier"):
        stage_pipeline.read_manifest(path)
    write_manifest([*args, "--joint-policy"])

    def reply(self, prefix, *positional, **kwargs):
        text = "ok" if kwargs["seed"] % 2 else "no"
        return iter(tok.encode(text) + [tok.encode_special("<|assistant_end|>")])

    calls = []

    def launch(command, *, check):
        calls.append(command)
        monkeypatch.setattr(sys, "argv", command[2:])
        stage_train.main("rlvr")

    monkeypatch.setattr(GPT, "generate", reply)
    monkeypatch.setattr(stage_pipeline.subprocess, "run", launch)
    promoted = []
    stage_pipeline.run_pipeline(path, on_promotion=promoted.append)
    stage_pipeline.run_pipeline(path, on_promotion=promoted.append)
    assert len(calls) == 1
    assert promoted[0] == promoted[1]
    assert promoted[0]["stage_contract"]["stage_id"] == "joint"
    metadata = json.loads((output / "meta_000002.json").read_bytes())["stage_training"]
    assert metadata["stage_identity"] == promoted[0]["stage_contract"]
    assert metadata["settings"]["joint_policy"] is True
    assert {name: state["count"] for name, state in metadata["joint_control"].items()} == {"train": 8, "science": 8}


def test_adaptive_bins():
    from random import Random
    control = JointControl(["train"],SimpleNamespace(task_controls="{}",kl_target=0.,kl_coef=0.))
    dataset = [(([i],[1]),) for i in (1,2,3)]
    tasks = {(i,):(None,None,None,None,d) for i,d in enumerate((.1,.5,.9),1)}
    rng = Random(5)
    assert control.draw("train",dataset,tasks,rng,.2) == dataset[0]
    control.state["train"].update(tiers=[0.,.5,1.],visits=[100,100,100])
    draws = [control.draw("train",dataset,tasks,rng,1.) for _ in range(400)]
    assert draws.count(dataset[1]) > 200
    assert all(item in draws for item in dataset)
