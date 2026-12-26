"""Use the same signed decimal for fixed evaluation and RLVR verification."""
import json
import sys

import pytest
import torch

from eval.fixed_scoring import score_case
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.rewards import score
from scripts import stage_train
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("response,gold", [
    ("答案是-2", "-2"), ("答案为−2。", "-2"), ("答案是2", "2"),
    ("先得到 2，再算得－２．５米", "-2.5"), ("余额-.5元", "-0.5"),
])
def test_numeric_last_preserves_sign(response, gold):
    for answer, correct in [(gold, True), (str(-float(gold)), False)]:
        case = dict(metric="numeric_last", answer=answer)
        result = score_case(case, response)
        assert result["normalized_correct"] is correct
        assert score("numeric_last", [], response, answer, {}) == float(correct)
        assert result["scoring_rule"] == "numeric_last_v2"


@pytest.mark.parametrize("response", ["1e-2", "x-2", "--2", "1.0.2"])
def test_numeric_last_never_recovers_unsigned_suffix(response):
    assert score("numeric_last", [], response, "2", {}) == 0.


def test_mixed_rlvr_binds_numeric_rule_on_resume(tmp_path, monkeypatch):
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    config.sequence_len = 96
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        model = GPT(config)
        model.init_weights()
    src, out = tmp_path / "source", tmp_path / "out"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    args = ["rlvr", f"--source-dir={src}", "--source-step=0", "--steps=2", "--device=cpu",
            f"--output-dir={out}", "--verifier=mixed", "--group-size=2", "--reply-budget=32"]
    for split, prompt in [("train", "一加一"), ("validation", "二乘一")]:
        path = tmp_path / split
        path.write_text(json.dumps(dict(prompt=prompt, answer="2", verifier="numeric_last")))
        args.append(f"--{split}={path}")
    replies = iter(["答案是-2", "答案是2"] * 2)

    def generate(self, prefix, budget, *, temperature, seed):
        text = next(replies) if temperature else "答案是-2"
        return iter(tok.encode(text) + [tok.encode_special("<|assistant_end|>")])

    class StopAfterOne:
        polls = iter([False, True])
        requested = property(lambda self: next(self.polls))

        def install(self):
            pass

        def restore(self):
            pass

    monkeypatch.setattr(GPT, "generate", generate)
    monkeypatch.setattr(sys, "argv", args)
    with monkeypatch.context() as stop:
        stop.setattr(stage_train, "StopSignals", StopAfterOne)
        with pytest.raises(SystemExit) as interrupted:
            stage_train.main("rlvr")
        assert interrupted.value.code == 130
    _, _, meta = build_model(out, 1, torch.device("cpu"), "eval")
    assert meta["stage_training"]["before"]["validation"]["verified_accuracy"] == 0
    assert meta["stage_training"]["settings"]["numeric_last_rule"] == "numeric_last_v2"

    def legacy(*args, **kwargs):
        net, tokenizer, record = build_model(*args, **kwargs)
        if "stage_resume" in record:
            del record["stage_resume"]["contract"]["training"]["settings"]["numeric_last_rule"]
        return net, tokenizer, record

    monkeypatch.setattr(sys, "argv", [*args, "--resume-step=1"])
    with monkeypatch.context() as old:
        old.setattr(stage_train, "build_model", legacy)
        with pytest.raises(ValueError, match="Resume contract"):
            stage_train.main("rlvr")
    stage_train.main("rlvr")
    _, _, final = build_model(out, 2, torch.device("cpu"), "eval")
    assert final["stage_training"]["after"]["validation"]["verified_accuracy"] == 0


@pytest.mark.parametrize("text", ["1+2", "1-2", "1e-2", "先算得1，最后是1e-2"])
def test_numeric_last_does_not_reward_first_operand_or_exponent_fragment(text):
    assert score("numeric_last", [], text, "1", {}) == 0.


def test_numeric_last_old_rule_cannot_mislabel_new_scores():
    with pytest.raises(ValueError, match="Unknown scoring rule"):
        score_case(dict(metric="numeric_last", answer="2", scoring_rule="legacy_numeric_last_v1"), "答案是-2")
