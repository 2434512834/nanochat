"""The short-input DSA training option must preserve forward and true dense gradients."""
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from scripts.stage_train import enable_exact_short_backward


def model_for_test(top_k=8, **kwargs):
    torch.manual_seed(131)
    config = GPTConfig(sequence_len=80, vocab_size=32, n_layer=2, n_head=4, n_kv_head=4,
                       n_embd=32, dsa_top_k=top_k, compute_dtype="float32", **kwargs)
    model = GPT(config)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.1)
    return model


def run(model, tokens):
    model.zero_grad(set_to_none=True)
    # A trainable mask changes automatic SDPA dispatch. Hold the implementation
    # fixed to isolate the gradient change for bitwise forward comparisons.
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        logits = model(tokens)
        (logits * torch.linspace(-1, 1, 32)).sum().backward()
    return logits.detach(), {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("length", [5, 8])
def test_exact_short_has_dense_backward_and_identical_logits(length, full):
    model = model_for_test()
    for block in model.transformer.h:
        block.attn.full_sequence_backend = full
    keys = list(model.state_dict())
    ids = torch.randint(32, (2, length))
    baseline, surrogate = run(model, ids)
    assert surrogate["transformer.h.0.attn.index_q.weight"].abs().max() > 0
    enable_exact_short_backward(model)
    actual, gradients = run(model, ids)
    assert list(model.state_dict()) == keys
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    assert not any(".index_" in k for k in gradients)
    for block in model.transformer.h:
        block.attn.dense_warmup = True
    dense, reference = run(model, ids)
    torch.testing.assert_close(actual, dense, atol=1e-6, rtol=1e-4)
    assert gradients.keys() == reference.keys()
    for k in reference:
        torch.testing.assert_close(gradients[k], reference[k], atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("length", [9, 70])
def test_short_option_preserves_long_sequence_gradients(length):
    model = model_for_test(64 if length == 70 else 8)
    ids = torch.randint(32, (2, length))
    baseline, original = run(model, ids)
    enable_exact_short_backward(model)
    actual, gradients = run(model, ids)
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    assert gradients.keys() == original.keys()
    for k in original:
        torch.testing.assert_close(gradients[k], original[k], atol=0, rtol=0)


def test_short_option_rejects_other_selectors_before_mutation():
    for model in (model_for_test(None), model_for_test(dsa_score_gap=1.),
                  model_for_test(dsa_index_pattern="FS")):
        with pytest.raises(ValueError, match="independent DSA"):
            enable_exact_short_backward(model)
        assert not any(getattr(b.attn, "exact_short_backward", False) for b in model.transformer.h)


def test_short_stage_resume_binds_option_and_restores_exact_weights(tmp_path, monkeypatch):
    import json
    import sys

    from nanochat.checkpoint_manager import build_model, save_checkpoint
    from nanochat.model_config import bind_model_config
    from scripts import stage_train
    from test_checkpoint_manager import make_tokenizer, small_config

    tok = make_tokenizer()
    config = small_config(tok)
    config.sequence_len = 64
    config.dsa_top_k = 32
    config.n_kv_head = config.n_head
    config.compute_dtype = "float32"
    m = GPT(config)
    m.init_weights()
    src = tmp_path / "source"
    save_checkpoint(src, 0, m.state_dict(), None, bind_model_config(config), tokenizer=tok)
    common = ["distill_train", "--source-dir", str(src), "--source-step", "0",
              "--device", "cpu", "--cuda-graph", "off", "--steps", "3", "--save-every", "1"]
    for split, answer in (("train", "ab"), ("validation", "cd")):
        row = {"messages": [{"role": "user", "content": "copy " + answer},
                            {"role": "assistant", "content": answer}]}
        path = tmp_path / (split + ".jsonl")
        path.write_text(json.dumps(row) + "\n", encoding="utf8")
        common.extend(["--" + split, str(path)])

    def invoke(directory, *opts):
        monkeypatch.setattr(sys, "argv", common + ["--output-dir", str(directory), *opts])
        stage_train.main("distill")

    class Interrupted(Exception):
        pass

    def interrupt(*args, **kwargs):
        save_checkpoint(*args, **kwargs)
        raise Interrupted

    flag = "--dsa-exact-short-backward"
    ref, run = tmp_path / "ref", tmp_path / "run"
    invoke(ref, flag)
    with monkeypatch.context() as context:
        context.setattr(stage_train, "save_checkpoint", interrupt)
        with pytest.raises(Interrupted):
            invoke(run, flag)
    with pytest.raises(ValueError, match="Resume contract"):
        invoke(run, "--resume-step", "1")
    invoke(run, flag, "--resume-step", "1")
    expected, _, _ = build_model(ref, 3, torch.device("cpu"), "eval")
    actual, _, meta = build_model(run, 3, torch.device("cpu"), "eval")
    assert meta["stage_training"]["settings"]["dsa_exact_short_backward"] is True
    torch.testing.assert_close(expected.state_dict(), actual.state_dict(), rtol=0, atol=0)

