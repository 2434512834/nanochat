"""Targeted coverage for prompt separation, dynamic OPD and cross-BPE KL."""

import json
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.byte_distillation import ByteTeacher, bucket_log_probs
from nanochat.training_routes.conditional_kd import encode_conditional, sample_candidates
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.teachers import TeacherMixture
from scripts import stage_train
from test_checkpoint_manager import make_tokenizer, small_config


def correction(question):
    return dict(prompt=question, teacher="revision", response="奶奶最爱吃葡萄。",
                failed_response="我喜欢吃葡萄。", feedback="保留主语和程度。",
                demonstration="奶奶最喜欢葡萄。")


@pytest.mark.parametrize("method,field", [("sdpo", "feedback"), ("sdft", "demonstration")])
def test_context_is_teacher_only_and_preserved_during_opd(method, field, monkeypatch):
    tok = make_tokenizer()
    args = SimpleNamespace(self_distill=method, teacher_route=None, student_candidates=1,
                           online_max_tokens=128, online_attempts=2)
    row = correction("精简原句")
    ex, = encode_conditional(row, tok, 256, args, "train")
    assert row[field] in tok.decode(ex.info["teacher_prefix"])
    assert row[field] not in tok.decode(ex[0][0])
    with pytest.raises(ValueError):
        encode_conditional(row, tok, len(ex[0][0]), args, "train")
    with pytest.raises(ValueError):
        encode_conditional(dict(row, **{field: ""}), tok, 256, args, "train")

    def sample(model, tok, prefix, limit, rng, **kwargs):
        assert prefix == ex[0][0][:ex.info["student_prefix_len"]]
        assert limit - len(prefix) == 256 - len(ex.info["teacher_prefix"])
        return ((prefix + [42], [-100] * (len(prefix)-1) + [42, tok.encode_special("<|assistant_end|>")]),)

    monkeypatch.setattr("scripts.online_pair.sample_reply", sample)
    sampled = sample_candidates(None, tok, ex, 256, random.Random(0), args, None)
    assert sampled.info == ex.info and sampled[0][0][-1] == 42


def test_teacher_route_excludes_unselected_models_and_survives_opd(monkeypatch):
    calls = []

    class Expert:
        config = SimpleNamespace(sequence_len=256)

        def __init__(self, index):
            self.index = index

        def __call__(self, x):
            calls.append(self.index)
            return torch.full((*x.shape, 4), .3)

    tok = make_tokenizer()
    routes = {"writing": [1], "joint": [0, 1]}
    group = TeacherMixture([(Expert(0), 1.), (Expert(1), .5)], 1., routes)
    args = SimpleNamespace(self_distill=None, teacher_route=routes, student_candidates=1,
                           online_max_tokens=128, online_attempts=2)
    row = dict(correction("精简"), task="writing")
    ex, = encode_conditional(row, tok, 256, args, "train")
    monkeypatch.setattr("scripts.online_pair.sample_reply", lambda *a, **kw: tuple(ex))
    reply = sample_candidates(None, tok, ex, 256, random.Random(0), args, None)
    group(torch.tensor([reply[0][0]]), task=reply.info["teacher_task"])
    assert calls == [1]
    with pytest.raises(ValueError, match="No teacher route"):
        encode_conditional(dict(row, task="unknown"), tok, 256, args, "train")


@pytest.mark.parametrize("label", ["val", "valid", "dev", "validation"])
def test_conditional_kd_preserves_validation_role(label):
    tok = make_tokenizer()
    row = dict(correction("独立验证"), split=label)
    args = SimpleNamespace(self_distill="sdft", teacher_route=None)
    example, = encode_conditional(row, tok, 256, args, "validation", validation=True)
    assert example[0][0]
    with pytest.raises(ValueError, match="Forbidden declared split"):
        encode_conditional(row, tok, 256, args, "train")


def test_bucket_projection_matches_probability_sum_and_has_finite_gradients():
    scores = torch.tensor([[1000., 999., -1000., -1001.]], requires_grad=True)
    q = bucket_log_probs(scores, torch.tensor([0, 0, 1, 1]), 2, 1.)
    assert torch.isfinite(q).all()
    expected = scores.detach().softmax(-1).reshape(1, 2, 2).sum(-1)
    torch.testing.assert_close(q.exp(), expected)
    (-q[0, 1]).backward()
    assert torch.isfinite(scores.grad).all() and scores.grad.abs().sum() > 0


def test_cross_bpe_loss_has_gradients_only_on_student():
    tok, other = make_tokenizer(), make_tokenizer("rank")
    config = small_config(tok)
    config.sequence_len = 64
    config.compute_dtype = "float32"
    model, teacher = GPT(config), GPT(config)
    model.init_weights()
    teacher.init_weights()
    args = SimpleNamespace(kd_active_only=True, kd_loss="forward", temperature=1.)
    reference = ByteTeacher(teacher, other, tok, "cpu")
    ex, = reference.encode(dict(prompt="中文", response="aa葡萄", teacher="T"), 64)
    assert len(ex.info["teacher_positions"]) == sum(t != -100 for t in ex[0][1])
    assert ex.info["teacher_ids"] != ex[0][0]
    loss, _ = make_objective("distill", model, reference, args, "cpu")(ex)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


@pytest.mark.parametrize("method", ["sdpo", "sdft"])
def test_self_distill_entry_with_disk_storage(tmp_path, method, monkeypatch):
    tok = make_tokenizer()
    config = small_config(tok)
    config.sequence_len = 256
    config.compute_dtype = "float32"
    model = GPT(config)
    model.init_weights()
    # The default zero attention projection would ignore the entire teacher prompt.
    torch.nn.init.normal_(model.transformer.h[0].attn.c_proj.weight, std=.1)
    source, output = tmp_path / "source", tmp_path / "trained"
    save_checkpoint(source, 0, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    argv = ["distill", "--device", "cpu", "--source-dir", str(source), "--source-step", "0",
            "--output-dir", str(output), "--steps", "1", "--self-distill", method,
            "--on-policy-fraction", "0", "--example-storage", "disk"]
    for split in ("train", "validation"):
        path = tmp_path / f"{split}.jsonl"
        path.write_text(json.dumps(correction(split)) + "\n", encoding="utf-8")
        argv.extend([f"--{split}", str(path)])
    monkeypatch.setattr(sys, "argv", argv)
    stage_train.main("distill")
    trained, _, meta = build_model(output, 1, torch.device("cpu"), "eval")
    binding = meta["stage_training"]
    assert binding["settings"]["self_distill"] == method
    assert binding["source"] == binding["reference"]
    assert any(not torch.equal(trained.state_dict()[k], v) for k, v in model.state_dict().items())
