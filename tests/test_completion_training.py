"""Regression tests for completion scoring, projection, and stage admission."""
import json
import os
import runpy
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat.checkpoint_manager import build_model, load_optimizer_checkpoint, save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.stage_objectives import completion_logps
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.stage_options import stage_settings
from nanochat.training_routes.teachers import TeacherMixture
from test_checkpoint_manager import make_tokenizer, small_config


DEVICE = os.getenv("NANOCHAT_STAGE_TEST_DEVICE", "cpu")


@pytest.mark.parametrize("flat_ce", [False, True])
def test_completion_rejects_broadcast_and_handles_empty_time(flat_ce):
    with pytest.raises(ValueError, match="matching"):
        completion_logps(torch.zeros(1, 2, 3), torch.zeros(2, 2, dtype=torch.long), flat_ce=flat_ce)
    x = torch.empty(2, 0, 3, requires_grad=True)
    scores = completion_logps(x, torch.empty(2, 0, dtype=torch.long), flat_ce=flat_ce)
    assert scores.tolist() == [0., 0.]
    scores.sum().backward()
    assert x.grad.shape == x.shape


def test_preference_diagnostics():
    from eval.stage_metrics import evaluate_stage

    model = torch.nn.Identity()
    metrics = evaluate_stage([1., -2., 0., 0.], mode="dpo", model=model,
                             validation_objective=lambda m: (torch.tensor(.75), torch.tensor(m)),
                             example_weight=lambda _: 1, tokenizer=None, limit=None,
                             args=None, rollout=None, tasks=None)
    assert metrics == dict(loss=.75, preference_accuracy=.5, preference_tie_rate=.5, preference_margin=-.25,
                           preference_count=4, preference_decisive_count=2, preference_win_rate=.25)
    assert model.training


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("flat_ce", [False, True])
def test_completion_mask_before_normalization(dtype, flat_ce):
    x = torch.randn(2, 5, 3, device=DEVICE, dtype=dtype).transpose(1, 2)
    x[:, 0] = float("nan")
    x[:, 2] = float("inf")
    x.requires_grad_()
    labels = torch.tensor([[-100, 2, -100], [-100] * 3], device=DEVICE)
    scores = completion_logps(x, labels, flat_ce=flat_ce)
    scores.sum().backward()
    ref = x[0, 1].detach().float().requires_grad_()
    expected = ref.log_softmax(0)[2]
    expected.backward()
    torch.testing.assert_close(scores[0], expected)
    assert scores[1] == 0 and not x.grad[labels == -100].any()
    torch.testing.assert_close(x.grad[0, 1], ref.grad.to(dtype))
    labels[0, 0] = 1
    assert not completion_logps(x, labels, flat_ce=flat_ce)[0].isfinite()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_completion_preserves_example_boundaries_and_gradients(dtype):
    # Both tensors are strided. The two sequences have different supervised spans.
    x = torch.linspace(-4, 4, 2 * 4 * 17, dtype=dtype, device=DEVICE).view(2, 4, 17)
    x = x[:, :, ::2].requires_grad_()
    labels = torch.tensor([[1, -100], [-100, 8], [0, 4], [-100, 2]], device=DEVICE).T
    actual = completion_logps(x, labels, flat_ce=True)
    ref = x.detach().float().requires_grad_()
    logp = ref.log_softmax(-1)
    expected = torch.stack([logp[0, 0, 1] + logp[0, 2, 0],
                            logp[1, 1, 8] + logp[1, 2, 4] + logp[1, 3, 2]])
    weights = actual.new_tensor([.5, -2.])
    actual.backward(weights)
    expected.backward(weights)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, ref.grad.to(dtype))


def make_model():
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len = 32
    cfg.compute_dtype = "float32"
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend(DEVICE, "sdpa")
    return model.to(DEVICE), tok


@pytest.mark.parametrize("preference", ["dpo", "ipo", "simpo"])
def test_flat_ce_scores_policy_and_reference(monkeypatch, preference):
    model, _ = make_model()
    teacher = None if preference == "simpo" else make_model()[0]
    pair = (([1, 2, 3], [-100, 3, 4]), ([1, 2], [-100, 5]))
    args = SimpleNamespace(preference=preference, beta=.2, simpo_margin=.5, flat_completion_ce=True)
    calls = []
    cross_entropy = torch.nn.functional.cross_entropy

    def record(logits, targets, **kwargs):
        calls.append((logits.shape, targets.shape, torch.is_grad_enabled()))
        return cross_entropy(logits, targets, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", record)
    loss, _ = make_objective("dpo", model, teacher, args, DEVICE)(pair)
    loss.backward()
    assert calls == [((t, model.config.vocab_size), (t,), grad)
                     for t in (3, 2) for grad in ([True] if teacher is None else [False, True])]
    assert torch.isfinite(loss) and model.lm_head.weight.grad.norm() > 0


@pytest.mark.parametrize("route", ["dpo", "ipo", "simpo", "forward", "reverse", "topk"])
def test_suffix_loss_gradients_and_projection_lengths(route):
    torch.manual_seed(74)
    model, _ = make_model()
    teacher, _ = make_model()
    preference = route in ("dpo", "ipo", "simpo")
    mode = "dpo" if preference else "distill"
    example = (([1, 2, 3, 4, 5, 6], [-100, -100, 4, -100, 6, 7]),)
    reference = teacher if route != "simpo" else None
    if preference:
        example += (([1, 2, 3], [-100, -100, 8]),)
    else:
        other, _ = make_model()
        reference = TeacherMixture([(teacher, 1e308), (other, 1e308)], 2.)
        x = torch.tensor([[1, 2, 3]], device=DEVICE)
        expected = ((teacher(x) / 2).softmax(-1) + (other(x) / 2).softmax(-1)) / 2
        torch.testing.assert_close((reference(x) / 2).softmax(-1), expected)
    args = SimpleNamespace(preference=route, beta=.2, simpo_margin=.5, kd_loss=route,
                           temperature=2., soft_weight=.6, teacher_top_k=4)

    option = "skip_prompt_logits" if preference else "kd_active_only"

    def run(skip):
        setattr(args, option, skip)
        assert (option in stage_settings(args)) == skip
        objective = make_objective(mode, model, reference, args, DEVICE)
        model.zero_grad(set_to_none=True)
        loss, margin = objective(example)
        loss.backward()
        assert all(p.grad is None for p in teacher.parameters())
        grads = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
        assert model.lm_head.weight.grad.norm() > 0
        return loss.detach(), margin, grads

    full = run(False)
    lengths = []
    model.lm_head.register_forward_pre_hook(lambda _, xs: lengths.append(xs[0].size(-2)))
    torch.testing.assert_close(run(True), full, atol=2e-6, rtol=2e-5)
    # Main's KD path also skips the masked hole inside the suffix.
    assert lengths == ([4, 1] if preference else [3])
    with pytest.raises(ValueError, match="supervised"):
        make_objective(mode, model, reference, args, DEVICE)((([1], [-100]),))


@pytest.mark.parametrize("entry,flat_ce,cache_size,batch_pairs,chunk_size", [
    ("chat_dpo", False, 0, False, 0), ("chat_dpo", True, 0, False, 0), ("chat_dpo", True, 8, False, 0),
    ("chat_dpo", True, 0, True, 0), ("distill_train", False, 0, False, 0), ("cpt_train", False, 0, False, 0),
    ("chat_dpo", False, 8, False, 2), ("chat_dpo", True, 0, True, 3),
    ("distill_train", False, 0, False, 2),
])
def test_stage_entry_and_resume(tmp_path, monkeypatch, entry, flat_ce, cache_size, batch_pairs, chunk_size):
    from scripts import stage_train

    model, tok = make_model()
    src = tmp_path / "source"
    save_checkpoint(src, 0, model.cpu().state_dict(), None, bind_model_config(model.config), tokenizer=tok)
    args = [entry, "--source-dir", str(src), "--source-step", "0", "--device", DEVICE,
            "--steps", "2", "--data-guard", "reject", "--example-storage", "disk"]
    text_response = entry == "distill_train" and chunk_size > 0
    if text_response:
        args.append("--cuda-graph=off")
    elif entry == "distill_train":
        args += ["--teacher-dir", str(src), "--teacher-step", "0"]
    for split in ("train", "validation"):
        path = tmp_path / split
        if entry == "cpt_train":
            row = dict(text="Ａ  b" if split == "train" else "A b")
        elif entry == "chat_dpo":
            row = dict(prompt=split, chosen="yes", rejected="no")
        else:
            row = dict(prompt=split, response="yes", teacher="local")
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        args.extend(["--" + split, str(path)])

    def execute(out, *extra):
        monkeypatch.setattr(sys, "argv", [*args, "--output-dir", str(out), *extra])
        runpy.run_module("scripts." + entry, run_name="__main__")

    out = tmp_path / "out"
    if entry == "cpt_train":
        with pytest.raises(ValueError, match="Validation leakage"):
            execute(out)
        assert not list(out.glob("meta_*.json"))
        return

    args.append("--retention-every=1")
    flag = "--skip-prompt-logits" if entry == "chat_dpo" else "--kd-active-only"
    if text_response:
        flag = "--response-active-only"
    full = tmp_path / "full"
    flags = [flag, "--flat-completion-ce"] if flat_ce else [flag]
    if batch_pairs:
        flags.append("--batch-preference-pairs")
    if cache_size:
        flags.append(f"--reference-cache-size={cache_size}")
    if chunk_size:
        flags.append(f"--loss-chunk-size={chunk_size}")
    execute(full, *flags)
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
            execute(out, *flags)
        assert error.value.code == 130
    with pytest.raises(ValueError, match="Resume contract"):
        execute(out, "--resume-step=1")
    if entry == "chat_dpo":
        if cache_size or batch_pairs or chunk_size:
            with pytest.raises(ValueError, match="Resume contract"):
                execute(out, *flags[:-1], "--resume-step=1")
        alternate = [flag] if flat_ce else [flag, "--flat-completion-ce"]
        with pytest.raises(ValueError, match="Resume contract"):
            execute(out, *alternate, "--resume-step=1")
    recovery = ("--resume", "--resume-step=1") if entry == "chat_dpo" else ("--resume-step=1",)
    execute(out, *flags, *recovery)
    cpu = torch.device("cpu")
    restored, _, meta = build_model(out, 2, cpu, "eval")
    expected, _, _ = build_model(full, 2, cpu, "eval")
    torch.testing.assert_close(restored.state_dict(), expected.state_dict(), atol=0, rtol=0)
    assert not torch.equal(restored.lm_head.weight, model.lm_head.weight)
    torch.testing.assert_close(load_optimizer_checkpoint(out, 2, cpu),
                               load_optimizer_checkpoint(full, 2, cpu), atol=0, rtol=0)
    training = meta["stage_training"]
    assert training["settings"][flag[2:].replace("-", "_")]
    assert training["settings"].get("loss_chunk_size", 0) == chunk_size
    if text_response:
        assert training["objective"] == "response_ce" and training["reference"] is None
    if entry == "chat_dpo":
        assert training["settings"].get("batch_preference_pairs", False) == batch_pairs
        assert training["settings"].get("reference_cache_size", 0) == cache_size
        assert ("flat_completion_ce" in training["settings"]) == flat_ce
        before = training["before"]["validation"]
        assert before["preference_margin"] == 0 and before["preference_tie_rate"] == 1
        assert training["after"]["validation"]["preference_margin"] > 0
        assert set(training["retention_best"]["validation"]) == {"loss", "preference_accuracy"}
