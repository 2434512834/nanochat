import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import pytest

from nanochat.checkpoint_manager import save_checkpoint, load_optimizer_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts import training_cycle as cycle
from scripts.stage_pipeline import GateRejected
from test_checkpoint_manager import make_tokenizer, small_config


def test_verified_teacher(tmp_path, monkeypatch):
    from scripts import kd_generate
    prompts = tmp_path / "input.jsonl"
    targets = tmp_path / "output.jsonl"
    prompts.write_text(json.dumps(dict(prompt="1+2", answer="3", verifier="numeric_last")))
    candidates = iter(["4", "1+2=3"])
    monkeypatch.setattr(kd_generate, "generate", lambda *a, **kw: next(candidates))
    monkeypatch.setattr(kd_generate, "build_model", lambda *a: (None, None, {"checkpoint_id": "teacher"}))
    monkeypatch.setattr(sys, "argv", ["kd", "--source", "local", "--source-step=1", "--reject-samples=2",
                                      "--prompts", str(prompts), "--output", str(targets)])
    kd_generate.main()
    assert json.loads(targets.read_bytes())["response"] == "1+2=3"


def test_example_plan(tmp_path):
    from scripts.stage_pipeline import read_manifest
    from scripts.stage_train import sampling_schedule
    from scripts.training_cli import base_parser
    spec = json.loads(Path("runs/training_cycle.example.json").read_bytes())
    stages = cycle.validate(spec)
    for gate in spec["evaluations"]:
        cycle.load_suite(gate["suite"], expected_sha256=gate["sha256"])
    assert base_parser().parse_args(stages[1]["args"]).mtp_depth == 0
    sampling_schedule(Path("runs/joint_schedule.example.json"), {"train", "agent"}, 100)
    for stage in stages:
        if stage["mode"] in cycle.NATIVE:
            item = dict(stage, name="candidate", mode=cycle.NATIVE[stage["mode"]], output_dir=str(tmp_path/"out"))
            path = tmp_path / "native.json"
            cycle.publish(path, dict(version=1, profile="formal", source=dict(dir=str(tmp_path), step=1), stages=[item]))
            read_manifest(path)


def test_skipped_and_best(tmp_path, monkeypatch):
    import nanochat.tokenizer
    monkeypatch.setattr(nanochat.tokenizer, "get_tokenizer", make_tokenizer)
    monkeypatch.setattr(cycle, "load_suite", lambda *a, **k: ([], "digest"))
    monkeypatch.setattr(cycle, "audit_stage_splits", lambda *a: None)
    monkeypatch.setattr(cycle, "execute", lambda *a: None)
    monkeypatch.setattr(cycle, "train_direct", lambda *a: None)
    monkeypatch.setattr(cycle, "_verify_candidate_checkpoint",
                        lambda path, *a, **kw: {"checkpoint_id": str(path)})
    stages = [{"mode": "tokenizer"}] + [dict(mode=m, steps=1, optional=m == "distill")
        for m in ("base", "cpt", "context", "sft", "distill", "rlvr", "joint", "dpo")]
    stages[3]["args"] = ["--extend-context-to=4096"]
    stages[7]["args"] = ["--task", "math", "math.jsonl"]
    root = tmp_path / "r"
    gates = [dict(suite="s", sha256="digest", min_accuracy=.1, max_drop=.1)]
    scores = iter([.2, .3, .4, .6, .2, .7, .9, .85])
    def evaluate(*args):
        path = args[-1] / "report.json"
        cycle.publish(path, {"scoring": {"normalized": {"overall": {"accuracy": next(scores)}}}})
        return path
    def native(path):
        spec = json.loads(path.read_bytes())
        if path.name == "stage-6.json":
            assert "chatsft_checkpoints" in spec["source"]["dir"]
    best = cycle.run_cycle(dict(stages=stages, evaluations=gates, run_dir=str(root)), native, evaluate, GateRejected)
    assert best["mode"] == "joint"
    assert json.loads((root / "promoted.json").read_bytes())["mode"] == "dpo"
    assert not json.loads((root / "decision-5.json").read_bytes())["passed"]
    scores = iter([0.0])
    rejected = tmp_path / "rejected"
    with pytest.raises(GateRejected, match=r"base failed evaluation.*0.00%.*decision-1.json"):
        cycle.run_cycle(dict(stages=stages, evaluations=gates, run_dir=str(rejected)),
                        native, evaluate, GateRejected)
    assert not (rejected / "promoted.json").exists()
    from scripts import self_improve
    scores = iter([.2, .3, .4, .6, .2, .7, .9, .85, .1, .95])
    def repair(config, promotion_check, **kwargs):
        assert config["source"]["dir"] == json.loads((root/"promoted.json").read_bytes())["dir"]
        candidate = dict(dir="candidate", checkpoint_id="candidate", step=1)
        assert not promotion_check(candidate, 0)
        assert promotion_check(candidate, 1)
        return candidate
    monkeypatch.setattr(self_improve, "run", repair)
    root = tmp_path / "repair"
    best = cycle.run_cycle(dict(stages=stages, evaluations=gates, run_dir=str(root), self_improve={}),
                           native, evaluate, GateRejected)
    assert best["mode"] == "self_improve"
    assert cycle.run_cycle(dict(stages=stages, evaluations=gates, run_dir=str(root), self_improve={}),
                           native, evaluate, GateRejected) == best


@pytest.mark.parametrize("joint", [False, True, "sharded"])
def test_parallel_rlvr(tmp_path, joint):
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    config.sequence_len = 128
    if joint == "sharded":
        config.experts, config.expert_top_k = 4, 2
    model = GPT(config)
    model.init_weights()
    src, out = tmp_path / "source", tmp_path / "out"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    for split in ("train", "validation"):
        (tmp_path / split).write_text(json.dumps(dict(prompt=split, answer="2", verifier="numeric_last")))
    worker = tmp_path / "worker.py"
    worker.write_text("""
import os
from nanochat.gpt import GPT
from test_checkpoint_manager import make_tokenizer
from scripts.stage_train import main
tok = make_tokenizer()
def reply(self, prefix, *a, **kw):
    # One rank gets no signal. Both must take the same update.
    answer = "2" if os.environ["RANK"] == "0" and kw["seed"] % 2 else "3"
    return iter(tok.encode(answer) + [tok.encode_special("<|assistant_end|>")])
GPT.generate = reply
main("rlvr")
""")
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                    str(worker), "--parallel", "data", "--rollout-workers=2", "--device=cpu", "--steps=1",
                    "--train", str(tmp_path / "train"), "--validation", str(tmp_path / "validation"),
                    "--source-dir", str(src), "--source-step=0", "--output-dir", str(out),
                    *(["--expert-parallel","--policy-epochs=2"] if joint == "sharded" else []),
                    *(["--joint-policy", "--kl-coef=.01", "--kl-target=.01"] if joint else []),
                    "--verifier=mixed", "--group-size=8", "--accumulation-steps=3", "--prefetch-groups=2"],
                   env={**os.environ, "OMP_NUM_THREADS":"1", "PYTHONPATH":os.pathsep.join(
                       [str(Path.cwd()), str(Path.cwd() / "tests")])}, check=True, timeout=180)
    states = [load_optimizer_checkpoint(out, 1, torch.device("cpu"), rank=r) for r in range(2)]
    if joint:
        assert states[0]["joint_control"] == states[1]["joint_control"]
        assert states[0]["joint_control"]["train"]["count"] == 48
    assert states[0]["state"]
    if joint == "sharded":
        from nanochat.checkpoint_manager import build_model
        merged, _, _ = build_model(out, 1, torch.device("cpu"), "eval")
        assert len(merged.transformer.h[0].mlp.experts) == 4
        assert len(states[0]["state"]) < len(list(merged.parameters()))
    else:
        torch.testing.assert_close(states[0]["state"], states[1]["state"], rtol=0, atol=0)
