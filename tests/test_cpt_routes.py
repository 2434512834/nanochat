import json
import random
import sys
from dataclasses import replace

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.context_extension import extension_config
from nanochat.training_routes.fim import FillMiddle, MARKERS
from scripts import stage_train
from test_checkpoint_manager import make_tokenizer, small_config


def test_native_context_extension_can_be_repeated():
    cfg = replace(small_config(make_tokenizer()), long_window=8, short_window=4)
    first = extension_config(cfg, 16, "native")
    second = extension_config(first, 32, "auto")
    assert (cfg.sequence_len, second.long_window, second.short_window) == (8, 32, 4)
    assert second.rope_factor == 1 and second.rope_mode == "native"
    with pytest.raises(ValueError):
        extension_config(first, 32, "linear")
    with pytest.raises(ValueError):
        extension_config(cfg, 8, "auto")


def test_fim_alignment():
    tok = make_tokenizer()
    tokens = tok.encode("abcdefghijklmnop")
    route = FillMiddle(tok, 80, 1.)
    (x, y), = route.transform((([0], tokens),), random.Random(42))
    labels = [label for label in y if label != -100]
    prefix, suffix, middle, end = MARKERS
    prompt = tok.decode(x[1:len(y) - len(labels) + 1])
    left, right = prompt.removeprefix(prefix).removesuffix(middle).split(suffix)
    assert tok.decode(labels).endswith(end)
    assert left + tok.decode(labels).removesuffix(end) + right == "abcdefghijklmnop"
    assert len(x) == len(y) and x[-len(labels) + 1:] == labels[:-1]


def test_cpt_extension_kd_fim_resume(tmp_path, monkeypatch):
    tok = make_tokenizer()
    torch.manual_seed(42)
    for name, length in [("source", 8), ("teacher", 64), ("other", 64)]:
        cfg = replace(small_config(tok), sequence_len=length, compute_dtype="float32")
        model = GPT(cfg)
        model.init_weights()
        save_checkpoint(tmp_path / name, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    args = ["cpt", "--source-dir", str(tmp_path / "source"), "--source-step", "0",
            "--teacher-dir", str(tmp_path / "teacher"), "--teacher-step", "0",
            "--extra-teacher", str(tmp_path / "other"), "0", "0.5",
            "--device", "cpu", "--extend-context-to", "64", "--kd-loss", "topk",
            "--teacher-top-k", "8", "--fim-rate", "1", "--steps", "3",
            "--audit-domain-supervision"]
    for name, text in [("train", "xy" * 32), ("validation", "pq" * 32)]:
        path = tmp_path / name
        path.write_text(json.dumps({"text": text}), encoding="utf8")
        args += ["--" + name, str(path)]

    def run(name, extra=()):
        monkeypatch.setattr(sys, "argv", args + ["--output-dir", str(tmp_path / name), *extra])
        stage_train.main("cpt")

    run("full")
    with monkeypatch.context() as patch:
        # A signal before the first update correctly exits at step zero.
        # Request it after the optimizer commits the step we want to resume.
        signals = stage_train.StopSignals()
        patch.setattr(stage_train, "StopSignals", lambda: signals)
        patch.setattr(signals, "install", lambda: None)
        patch.setattr(signals, "restore", lambda: None)
        stage_settings = stage_train.stage_settings
        patch.setattr(stage_train, "stage_settings", lambda args: dict(stage_settings(args), extension_rope="native"))
        make_optimizer = stage_train.make_optimizer

        def interrupt_after_update(*args, **kwargs):
            optimizer = make_optimizer(*args, **kwargs)
            optimizer.register_step_post_hook(lambda *_: setattr(signals, "requested", True))
            return optimizer

        patch.setattr(stage_train, "make_optimizer", interrupt_after_update)
        with pytest.raises(SystemExit):
            run("resumed")
    run("resumed", ["--resume-step", "1"])
    cpu = torch.device("cpu")
    full, _, _ = build_model(tmp_path / "full", 3, cpu, "eval")
    resumed, _, meta = build_model(tmp_path / "resumed", 3, cpu, "eval")
    torch.testing.assert_close(full.state_dict(), resumed.state_dict(), rtol=0, atol=0)
    assert (resumed.config.rope_mode, resumed.config.rope_factor) == ("native", 1)
    assert resumed.context_policy.train_context_len == 64
    assert meta["stage_training"]["reference"]["step"] == 0
    assert meta["stage_training"]["settings"]["extra_teachers"][0]["weight"] == .5
    exposure = meta["stage_training"]["exposure"]
    assert exposure["fim_sequences"] == exposure["full_length_sequences"] == 3
    assert exposure["supervised_tokens"] < exposure["input_tokens"]
    assert exposure["corpus/train/supervised_tokens"] == exposure["supervised_tokens"]
    tokens = tok.encode("pq" * 32)
    loss = resumed(torch.tensor([[tok.get_bos_token_id()] + tokens[:-1]]), torch.tensor([tokens]))
    assert meta["stage_training"]["after"]["validation"]["loss"] == pytest.approx(loss.item())
    source, _, _ = build_model(tmp_path / "source", 0, cpu, "eval")
    assert source.config.sequence_len == 8
    with pytest.raises(SystemExit):
        run("short_teacher", ["--teacher-dir", str(tmp_path / "source")])
    (tmp_path / "train").write_text('{"text":"short"}', encoding="utf8")
    with pytest.raises(ValueError, match="training sample"):
        run("short_data")


def test_overlap_crosses_chunk_boundary():
    from nanochat.training_routes.overlap import ValidationOverlap
    guard = ValidationOverlap(5)
    tok = make_tokenizer()
    list(stage_train.encode_row({"text": "yycdefgzz"}, "cpt", tok, 4,
                                overlap=guard, validation=True))
    with pytest.raises(ValueError, match="Validation leakage"):
        list(stage_train.encode_row({"text": "abcdefghi"}, "cpt", tok, 4, overlap=guard))


def test_fim_chinese_boundaries():
    tok = make_tokenizer()
    route = FillMiddle(tok, 96, 1.)
    for seed in range(10):
        (x, y), = route.transform((([0], tok.encode("春夏秋冬，山河湖海")),), random.Random(seed))
        assert y[0] == -100
        assert "�" not in tok.decode(x[1:])
        assert "�" not in tok.decode([t for t in y if t >= 0])


def test_probability_mixture():
    from types import SimpleNamespace
    from nanochat.training_routes.teachers import TeacherMixture
    class Teacher:
        config = SimpleNamespace(sequence_len=16)

        def __init__(self, logits):
            self.logits = torch.tensor(logits, requires_grad=True)

        def __call__(self, x):
            return self.logits

    a, b = Teacher([1., 3.]), Teacher([5., -1.])
    result = TeacherMixture([(a, 1.), (b, 3.)], 2.)(None)
    assert not result.requires_grad
    expected = ((a.logits / 2).softmax(-1) + 3 * (b.logits / 2).softmax(-1)) / 4
    torch.testing.assert_close((result / 2).softmax(-1), expected)
