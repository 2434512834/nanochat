"""An FP32-zero preference coefficient can leave only AdamW weight decay."""

import json
import sys

import pytest
import torch

from nanochat.checkpoint_manager import load_optimizer_checkpoint, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from scripts import post_train, stage_train
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("route", ["dpo", "ipo", "simpo", "orpo", "kto", "post"])
def test_invalid_preference_beta_rejected_before_loading(route, tmp_path, monkeypatch, capsys):
    common = ["--source-step=0", "--steps=1", "--train=train", "--device=cpu"]
    for beta in ("1e-50", "1e-40", "1e39", "0", "-1", "nan", "inf"):
        args = [*common, f"--beta={beta}"]
        with pytest.raises(SystemExit) as error:
            if route == "post":
                post_train.run("dpo", [*args, "--source=src", "--valid=valid", "--general=general",
                                       f"--output={tmp_path / 'out'}"])
            else:
                monkeypatch.setattr(sys, "argv", ["chat_dpo", *args, "--source-dir=src", "--validation=valid",
                                                  f"--preference={route}", f"--output-dir={tmp_path / 'out'}"])
                stage_train.main("dpo")
        assert error.value.code == 2
        assert "--beta" in capsys.readouterr().err.splitlines()[-1]
    assert not (tmp_path / "out").exists()


def test_dpo_beta_controls_real_gradient_not_just_decay(tmp_path, monkeypatch):
    tok = make_tokenizer()
    config = small_config(tok)
    config.sequence_len = 32
    config.compute_dtype = "float32"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = GPT(config)
        model.init_weights()
    source, output = tmp_path / "src", tmp_path / "out"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    args = ["chat_dpo", f"--source-dir={source}", "--source-step=0", "--steps=1",
            "--device=cpu", f"--output-dir={output}"]
    for split, prompt in (("train", "一"), ("validation", "四")):
        path = tmp_path / split
        path.write_text(json.dumps(dict(prompt=prompt, chosen="二", rejected="三")), encoding="utf-8")
        args.append(f"--{split}={path}")
    monkeypatch.setattr(sys, "argv", [*args, "--beta=1e-50"])
    with pytest.raises(SystemExit) as error:
        stage_train.main("dpo")
    assert error.value.code == 2 and not output.exists()
    monkeypatch.setattr(sys, "argv", [*args, "--beta=0.1"])
    stage_train.main("dpo")
    state = load_optimizer_checkpoint(output, 1, torch.device("cpu"), rank=0)["state"]
    assert any(moment["exp_avg"].count_nonzero() for moment in state.values())
