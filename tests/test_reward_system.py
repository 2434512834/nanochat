from pathlib import Path
import json
import sys

import pytest
import torch

from nanochat.fixed_eval import score_case, score_completion
from nanochat.rewards import NAMES, VERIFIERS, score, suspicious
from nanochat.training_routes.episodes import specification
from nanochat.training_routes.policy import adapt, clipped


def test_all_rewards():
    cases = [json.loads(line) for line in Path("runs/rewards.example.jsonl").read_text().splitlines()]
    assert set(NAMES) == {row["verifier"] for row in cases}
    for row in cases:
        answer = row["answer"]
        name, _, history, env, _ = specification(row, "mixed", answer)
        case = dict(metric=name, answer=answer, messages=history, environment=env)
        assert score_case(case, answer)["normalized_correct"], name
        assert not score_case(case, "invalid")["normalized_correct"], name


def test_equivalence():
    assert score_completion("math", "(x+1)^2", "x*x+2*x+1")
    assert score_completion("math", "1/2", "50%")
    assert score_completion("math", "1.5 m", "150 cm")
    assert score_completion("math", "1 kg", "999 g", environment={"atol":.002})
    for bad in ("1 s", "1/0", "x^999", "__import__('os')", "1+1j", "1.01 m"):
        assert not score_completion("math", "1 m", bad)
    assert score("process", [], "3\n8", "3\n9", {"steps":[["3"],["9"]]}) == .5
    assert suspicious("a\na\na", 2)
    assert not score_completion("json", '{"n":1}', '{"n":1,"n":1}')


def test_algebra_process_rejects_correct_final_answer_after_a_bad_step():
    env = {"steps": ["(x+1)^2", "(x+1)^2 + 2", "x*x + 2*x + 7"]}
    answer = "x^2+2*x+1\nx^2+3\nx^2+2*x+7"
    verifier = VERIFIERS["algebra_process"]
    assert verifier.inspect(answer, env)["first_invalid_step"] == 2
    assert score("algebra_process", [], answer, "", env) == 1 / 3
    assert not verifier.verify([], answer, "", env)


def test_code_isolation():
    env = {"function":"inc", "tests":[{"args":[2],"expected":3}]}
    for code in ("import os", "def inc(x): return 2", "def inc(x): return open('/etc/passwd')",
                 "def inc(x): return x.__class__"):
        assert not score_completion("code", "unused", code, environment=env)


def test_asymmetric_clip_and_adaptation():
    p = torch.tensor([1.,-1.], requires_grad=True)
    loss = clipped(p, torch.zeros_like(p), torch.tensor([1.,-1.]), .2, .28)
    torch.testing.assert_close(loss, torch.tensor([-1.28,.8]))
    assert adapt(.1,.5,.05) > .1 > adapt(.1,.001,.05)


@pytest.mark.parametrize("adaptive", [True, False])
def test_dapo_update(tmp_path, monkeypatch, adaptive):
    from nanochat.checkpoint_manager import save_checkpoint, load_optimizer_checkpoint, build_model
    from nanochat.model_config import bind_model_config
    from nanochat.gpt import GPT
    from scripts.stage_train import main
    from test_checkpoint_manager import make_tokenizer, small_config
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.compute_dtype = "float32"
    cfg.sequence_len = 128
    model = GPT(cfg)
    model.init_weights()
    source, out = tmp_path / "source", tmp_path / "out"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    for split in ("train", "validation"):
        (tmp_path / split).write_text(json.dumps(dict(prompt=split, answer="2", verifier="math")))
    args = ["rlvr", "--source-dir", str(source), "--source-step=0", "--output-dir", str(out),
            "--train", str(tmp_path / "train"), "--validation", str(tmp_path / "validation"),
            "--steps=2", "--group-size=2", "--device=cpu", "--advantage=dapo", "--policy-epochs=2",
            "--kl-coef=.02", "--kl-target=.01", "--dynamic-retries=1", "--difficulty-start=.25",
            "--normalize-tasks", "--verifier=mixed"]
    if adaptive:
        schedule = tmp_path/"schedule.json"
        schedule.write_text('[{"start_step":1,"weights":{"train":1}}]')
        args.extend(["--adaptive-tasks", "--sampling-schedule", str(schedule)])
    monkeypatch.setattr(sys, "argv", args)
    replies = iter(["3","0","0","1+1","0","2","1","2"])
    stop = tok.encode_special("<|assistant_end|>")
    monkeypatch.setattr(GPT, "generate", lambda *a, **kw: iter(tok.encode(next(replies)) + [stop]))

    class StopAfterUpdate:
        polls = iter([False, True])  # first poll precedes the update

        @property
        def requested(self):
            return next(self.polls)

        def install(self):
            pass

        def restore(self):
            pass

    with monkeypatch.context() as interrupt:
        interrupt.setattr("scripts.stage_train.StopSignals", StopAfterUpdate)
        with pytest.raises(SystemExit) as stopped:
            main("rlvr")
        assert stopped.value.code == 130
    cpu = torch.device("cpu")
    state = load_optimizer_checkpoint(out, 1, cpu, rank=0)
    assert 0 < state["rlvr_kl_coef"] < .02
    monkeypatch.setattr(sys, "argv", args + ["--resume-step=1"])
    main("rlvr")
    restored = load_optimizer_checkpoint(out, 2, cpu, rank=0)
    if adaptive:
        assert restored["adaptive_success"]["train"] == pytest.approx(.455)
    assert 0 < restored["rlvr_kl_coef"] < state["rlvr_kl_coef"]
    trained, _, meta = build_model(out, 2, cpu, "eval")
    assert meta["stage_training"]["after"]["validation"]["verified_accuracy"] == 1
    assert meta["stage_training"]["after"]["validation"]["verified_accuracy_math"] == 1
    assert any(not torch.equal(a,b) for a,b in zip(model.parameters(),trained.parameters()))
