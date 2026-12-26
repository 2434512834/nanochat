"""Supervised-row KD chunking, including backward recomputation and resume contracts."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.stage_prefetch import pair_tensors
from tokenizer_test_helpers import make_tokenizer
from nanochat.training_routes.agent_examples import StageExample
from nanochat.training_routes.byte_distillation import ByteTeacher, bucket_log_probs
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.stage_options import stage_settings
from nanochat.training_routes.teachers import TeacherMixture
from scripts import stage_train
from scripts.mid_train import compile_plan
from test_checkpoint_manager import make_tokenizer, small_config


class _Tiny(torch.nn.Module):
    def __init__(self, width=7, vocab=32):
        super().__init__()
        self.config = SimpleNamespace(sequence_len=32)
        self.embed = torch.nn.Embedding(vocab, width)
        self.head = torch.nn.Linear(width, vocab, bias=False)
        self.calls = []
        self.sizes = []

    def forward(self, ids, *, logits_mode):
        assert logits_mode == "hidden"
        self.calls.append(ids.tolist())
        return self.embed(ids).cumsum(1)

    def _project_logits(self, states):
        self.sizes.append(len(states))
        return self.head(states)


def _options(**changes):
    return SimpleNamespace(**(dict(kd_loss="forward", temperature=1.4, soft_weight=.6,
                                  teacher_top_k=3, kd_active_only=True, kd_chunk_size=2) | changes))


def _byte_tokenizer():
    return make_tokenizer(merges=False)


@pytest.mark.parametrize("method", ["forward", "reverse"])
def test_unequal_byte_vocabularies_block_by_shared_boundaries(method):
    torch.manual_seed(143)
    tok, other = make_tokenizer(), _byte_tokenizer()
    student, teacher = _Tiny(7, tok.get_vocab_size()), _Tiny(9, other.get_vocab_size())
    dense = deepcopy(student)
    reference = ByteTeacher(teacher, other, tok, "cpu")
    example, = reference.encode(dict(prompt="Q", response="aa葡萄", teacher="T"), 32)
    ids, labels = example[0]
    positions = [i for i, label in enumerate(labels) if label != -100]
    teacher_pos = example.info["teacher_positions"]
    # Only the student merges aa. Both predict the first byte and assistant_end.
    assert len(positions) == len(teacher_pos) == 8
    assert teacher_pos[1] - teacher_pos[0] == 2 and positions[1] - positions[0] == 1
    assert labels[positions[-1]] == tok.encode_special("<|assistant_end|>")
    args = _options(cross_tokenizer=True, soft_weight=1., kd_chunk_size=3, kd_loss=method)

    def distribution(net, tokens, indices, buckets):
        rows = net(torch.tensor([tokens]), logits_mode="hidden")[0, indices]
        return bucket_log_probs(net._project_logits(rows), buckets, reference.size, args.temperature)

    with torch.no_grad():
        q = distribution(teacher, example.info["teacher_ids"], teacher_pos, reference.teacher_buckets)
    p = distribution(dense, ids, positions, reference.student_buckets)
    if method == "reverse":
        p, q = q, p
    expected = torch.nn.functional.kl_div(p, q, reduction="batchmean", log_target=True) * args.temperature**2
    expected.backward()
    teacher.calls.clear()
    teacher.sizes.clear()
    obj = make_objective("distill", student, reference, args, "cpu")
    loss, _ = obj(example, pair_tensors(example))
    assert student.sizes == teacher.sizes == [3, 3, 2]
    torch.testing.assert_close(loss, expected, atol=2e-6, rtol=2e-5)
    loss.backward()
    assert len(teacher.calls) == len(student.calls) == 1
    assert teacher.sizes == [3, 3, 2] and len(student.sizes) > 3 and max(student.sizes) == 3
    assert all(p.grad is None for p in teacher.parameters())
    for actual, control in zip(student.parameters(), dense.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, control.grad, atol=3e-6, rtol=2e-5)
    with torch.no_grad():
        torch.testing.assert_close(obj(example)[0], expected.detach(), atol=2e-6, rtol=2e-5)
    broken = StageExample(example, dict(example.info, teacher_positions=teacher_pos[:-1]))
    with pytest.raises(ValueError, match="shared byte boundaries"):
        obj(broken)
    for invalid in (dict(cross_tokenizer=False), dict(soft_weight=.5), dict(kd_loss="topk")):
        bad = SimpleNamespace(**(vars(args) | invalid))
        with pytest.raises(ValueError, match="KD chunking"):
            make_objective("distill", student, reference, bad, "cpu")


@pytest.mark.parametrize("method", ["forward", "reverse", "topk"])
@pytest.mark.parametrize("route", ["single", "mixture", "self"])
def test_uneven_blocks_recompute_heads_only_and_match_updates(method, route):
    torch.manual_seed(837)
    student = _Tiny()
    control = deepcopy(student)
    teachers = [_Tiny(width).eval() for width in (5, 9, 11)]
    reference = teachers[0]
    info = {}
    args = _options(kd_loss=method)
    if route == "mixture":
        reference = TeacherMixture(list(zip(teachers, [2., 1., .25], strict=True)), args.temperature,
                                   {"math": [2, 0]})
        info["teacher_task"] = "math"
    elif route == "self":
        args.self_distill = "sdft"
        info.update(teacher_prefix=[8, 9, 10, 11], student_prefix_len=2)
    example = StageExample((([0, 1, 2, 3, 4, 5, 6], [-100, 2, 3, -100, 5, 6, 7]),), info)
    baseline = _options(**(vars(args) | {"kd_chunk_size": 0}))
    expected, _ = make_objective("distill", control, reference, baseline, "cpu")(example)
    expected.backward()
    for net in teachers:
        net.calls.clear()
        net.sizes.clear()
    saved = []

    def pack(t):
        saved.append(t.shape)
        return t

    obj = make_objective("distill", student, reference, args, "cpu")
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        actual, _ = obj(example, pair_tensors(example))
    # Saving a distribution from each block would retain the full vocabulary cost.
    assert not any(len(shape) == 2 and shape[-1] == 32 for shape in saved)
    assert student.sizes == [2, 2, 1]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    actual.backward()
    for net in [student, teachers[0], *([teachers[2]] if route == "mixture" else [])]:
        assert len(net.calls) == 1
        assert len(net.sizes) > 3 and max(net.sizes) == 2
    if route == "self":
        assert teachers[0].calls == [[[8, 9, 10, 11, 2, 3, 4, 5, 6]]]
    assert not teachers[1].calls
    assert all(p.grad is None for net in teachers for p in net.parameters())
    for p, base in zip(student.parameters(), control.parameters(), strict=True):
        assert p.grad.norm() > 0
        torch.testing.assert_close(p.grad, base.grad, atol=1e-6, rtol=1e-5)
    for net in (student, control):
        torch.optim.SGD(net.parameters(), lr=.05).step()
    torch.testing.assert_close(student.state_dict(), control.state_dict(), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("size,k,dtype", [(1, 1, torch.bfloat16), (2, 32, torch.float32), (9, 3, torch.float32)])
def test_topk_ties_no_grad_nonfinite_and_empty(size, k, dtype):
    student, teacher = _Tiny(), _Tiny().to(dtype)
    args = _options(kd_chunk_size=size, teacher_top_k=k, kd_loss="topk", soft_weight=1.)
    example = [([1, 2, 3, 4], [2, 3, -100, 5])]
    obj = make_objective("cpt", student, teacher, args, "cpu")
    with torch.no_grad():
        teacher.head.weight.zero_()
        actual, _ = obj(example)
        assert sum(student.sizes) == 3 and max(student.sizes) <= size
        plain = _options(**(vars(args) | {"kd_chunk_size": 0}))
        expected, _ = make_objective("cpt", student, teacher, plain, "cpu")(example)
        torch.testing.assert_close(actual, expected)
        teacher.embed.weight[4].fill_(torch.nan)
        assert not torch.isfinite(obj(example)[0])
        assert torch.isfinite(obj([([1, 2, 3, 4], [2, 3, -100, -100])])[0])
    with pytest.raises(ValueError, match="no supervised"):
        obj([([1], [-100])])


def test_settings_reject_unaligned_positions_and_mid_misuse(tmp_path):
    assert stage_settings(SimpleNamespace(kd_chunk_size=0)) == {}
    assert stage_settings(SimpleNamespace(kd_chunk_size=4)) == {"kd_chunk_size": 4}
    for cfg in (dict(kd_chunk_size=-1), dict(kd_chunk_size=True), dict(kd_active_only=False),
                dict(cross_tokenizer=True)):
        with pytest.raises(ValueError, match="KD chunking"):
            make_objective("distill", _Tiny(), _Tiny(), _options(**cfg), "cpu")
    spec = json.loads(Path("runs/mid_training.json").read_bytes())
    first = spec["stages"][0]
    first["kd_chunk_size"] = 4
    with pytest.raises(ValueError, match="kd_chunk_size"):
        compile_plan(spec, tmp_path / "invalid")
    first.update(objective="kd", teacher={"dir": "teacher", "step": 0})
    stages = compile_plan(spec, tmp_path / "enabled")["stages"]
    args, = [stage["args"] for stage in stages if "--kd-chunk-size" in stage["args"]]
    assert "--kd-active-only" in args and args[args.index("--kd-chunk-size") + 1] == "4"


@pytest.mark.parametrize("mode", ["cpt", "distill"])
def test_kd_chunking_entry_and_resume(tmp_path, monkeypatch, mode):
    for name in ("source", "teacher"):
        tok = make_tokenizer("rank" if mode == "distill" and name == "teacher" else None)
        cfg = small_config(tok)
        cfg.compute_dtype = "float32"
        if mode == "distill":
            cfg.sequence_len = 32
        model = GPT(cfg)
        model.init_weights()
        save_checkpoint(tmp_path / name, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    argv = [mode, "--source-dir", str(tmp_path / "source"), "--source-step=0",
            "--teacher-dir", str(tmp_path / "teacher"), "--teacher-step=0", "--steps=2", "--device=cpu"]
    if mode == "distill":
        argv.extend(["--cross-tokenizer", "--kd-loss=reverse", "--example-storage=disk"])
    else:
        argv.extend(["--kd-active-only", "--kd-loss=topk", "--teacher-top-k=4"])
    for name, text in (("train", "abcdefg"), ("validation", "hijklmn")):
        path = tmp_path / name
        row = dict(text=text) if mode == "cpt" else dict(prompt=name, response="aa" + text, teacher="T")
        path.write_text(json.dumps(row), encoding="utf8")
        argv.extend(["--" + name, str(path)])

    def run(folder, chunk, *flags):
        monkeypatch.setattr(sys, "argv", [*argv, "--output-dir", str(folder), f"--kd-chunk-size={chunk}", *flags])
        stage_train.main(mode)

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run(full, 3)
    with monkeypatch.context() as stop:
        polls = iter([False, True])

        class Stop:
            requested = property(lambda self: next(polls))

            def install(self):
                pass

            def restore(self):
                pass

        stop.setattr(stage_train, "StopSignals", Stop)
        with pytest.raises(SystemExit) as error:
            run(resumed, 3)
        assert error.value.code == 130
    with pytest.raises(ValueError, match="Resume contract"):
        run(resumed, 2, "--resume-step=1")
    run(resumed, 3, "--resume-step=1")
    actual, state, meta = load_checkpoint(resumed, 2, "cpu", load_optimizer=True)
    expected, original, _ = load_checkpoint(full, 2, "cpu", load_optimizer=True)
    assert meta["stage_training"]["settings"]["kd_chunk_size"] == 3
    if mode == "distill":
        settings = meta["stage_training"]["settings"]
        assert settings["cross_tokenizer"] and settings["kd_active_only"] and settings["teacher_tokenizer_sha256"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(state, original, atol=0, rtol=0)
