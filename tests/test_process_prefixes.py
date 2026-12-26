"""Frozen process readout must keep original step means, labels and online rewards."""
import json
import sys

import pytest
import torch

from eval import reward_eval
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.readout import process_means, process_runs
from nanochat.rollout import InvalidReward
from scripts import reward_train, rlvr_train
from test_checkpoint_manager import make_tokenizer, small_config


def _model(device="cpu"):
    tok = make_tokenizer()
    cfg = small_config(tok)
    cfg.sequence_len = 128
    cfg.compute_dtype = "float32"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(92)
        model = GPT(cfg)
        model.init_weights()
    model.to(device).eval()
    model.configure_attention_backend(torch.device(device), "sdpa")
    return model, tok


def _row(prompt="question", last="三"):
    return dict(prompt=prompt, completions=["a", "b", last], labels=[1, 0, 1])


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_shared_process_steps_match_independent_prefixes_and_keep_order(device):
    model, tok = _model(device)
    history = [dict(role="user", content="first"), dict(role="assistant", content="earlier"),
               dict(role="user", content="second")]
    rows = [_row(history), _row("short"), _row("longer prompt", "next")]
    expected = reward_train.features(model, tok, rows, "process")
    calls, stats = [], {}
    hook = model.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[0]))
    actual = reward_train.features(model, tok, rows, "process", batch_size=2,
                                   share_process_prefixes=True, process_stats=stats)
    hook.remove()
    assert calls == [2, 1]
    assert stats == dict(sequences=3, forwards=2, features=9)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert actual[1].tolist() == [1., 0., 1.] * 3
    assert not actual[0].requires_grad and all(p.grad is None for p in model.parameters())
    changed = reward_train.features(model, tok, [_row(history, "different")], "process",
                                    share_process_prefixes=True)
    torch.testing.assert_close(changed[0][:2], actual[0][:2], atol=1e-5, rtol=1e-5)
    # The frozen vectors remain regular tensors suitable for the reward head's backward.
    fitted = reward_train.fit(actual, actual, "process", 2)
    assert fitted["example_visits"] == 18 and torch.isfinite(fitted["weight"]).all()


class _Retokenizing:
    """Appending a line changes the first token only at the first join."""
    def encode(self, text):
        return {"a": [7], "a\nb": [8, 9], "a\nb\nc": [8, 9, 10]}[text]

    def encode_special(self, name):
        return 11

    def render_for_completion(self, conversation):
        return [1, 2]

    def render_conversation(self, conversation):
        body = self.encode(conversation["messages"][-1]["content"])
        return [1, 2, *body, 11], [0, 0] + [1] * (len(body) + 1)


def test_changed_tokenization_starts_an_independent_run_offline_and_online():
    model, _ = _model()
    tok = _Retokenizing()
    rows = [_row(last="c")]
    expected = reward_train.features(model, tok, rows, "process")
    stats = {}
    actual = reward_train.features(model, tok, rows, "process", share_process_prefixes=True, process_stats=stats)
    assert stats == dict(sequences=2, forwards=2, features=3)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    weight = torch.linspace(-.5, .5, model.config.n_embd)
    head = dict(kind="process", bias=.1)
    calls = []
    hook = model.register_forward_pre_hook(lambda _, args: calls.append(args[0].tolist()))
    serial = rlvr_train.learned_score(tok, model, [1, 2], "a\nb\nc", head, weight)
    assert len(calls) == 3
    calls.clear()
    shared = rlvr_train.learned_score(tok, model, [1, 2], "a\nb\nc",
                                      dict(head, share_process_prefixes=True), weight)
    hook.remove()
    assert calls == [[[1, 2, 7, 11]], [[1, 2, 8, 9, 10, 11]]]
    assert shared == pytest.approx(serial, abs=1e-5)


def test_span_excludes_padding_terminator_and_prompt_and_rejects_bad_edges():
    hidden = torch.tensor([[torch.nan], [2.], [4.], [6.], [torch.inf], [torch.nan]])
    values = list(process_means(hidden, 1, 4, [(2, 0), (4, 1)]))
    assert [(v.item(), label) for v, label in values] == [(2., 0), (4., 1)]
    with pytest.raises(ValueError, match="boundary"):
        list(process_means(hidden, 1, 4, [(3, 1), (2, 0), (4, 1)]))
    with pytest.raises(ValueError, match="span"):
        list(process_runs([([1, 2], 1, 1, 0)]))


def test_online_process_minimum_cannot_hide_nonfinite_intermediate_score():
    model, tok = _model()
    head = dict(kind="process", bias=0., share_process_prefixes=True)
    weight = torch.zeros(model.config.n_embd)
    weight[0] = 2.

    def overflow(module, args, hidden):
        out = torch.zeros_like(hidden)
        out[0, 2, 0] = 3e38
        return out

    hook = model.register_forward_hook(overflow)
    with pytest.raises(InvalidReward, match="Nonfinite"):
        rlvr_train.learned_score(tok, model, [1, 2], "a\nb\nc", head, weight)
    hook.remove()
    assert rlvr_train.learned_score(tok, model, [1, 2], "", head, weight) == 0.


def test_process_sharing_requires_supported_model_and_head(tmp_path):
    model, tok = _model()
    with pytest.raises(ValueError, match="process reward"):
        reward_train.features(model, tok, [], "pair", share_process_prefixes=True)
    with pytest.raises(ValueError, match="evaluation mode"):
        reward_train.features(model.train(), tok, [_row()], "process", share_process_prefixes=True)
    model.eval().config.experts = 2
    with pytest.raises(ValueError, match="dense"):
        reward_train.features(model, tok, [_row()], "process", share_process_prefixes=True)
    path = tmp_path / "head.pt"
    for kind, value in (("process", 1), ("outcome", True)):
        torch.save(dict(kind=kind, source="id", weight=torch.ones(3), bias=0.,
                        share_process_prefixes=value), path)
        with pytest.raises(ValueError, match="prefix policy"):
            reward_train.load_head(path, "id", "cpu", ("process", "outcome"))


def test_process_train_and_eval_cli_inherit_head_policy(tmp_path, monkeypatch, capsys):
    model, tok = _model()
    src, head = tmp_path / "src", tmp_path / "head.pt"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(model.config), tokenizer=tok)
    for name in ("train", "validation", "held"):
        (tmp_path / name).write_text(json.dumps(_row(name)) + "\n", encoding="utf8")
    base = ["reward", "--source-dir", str(src), "--source-step=0", "--device=cpu"]
    monkeypatch.setattr(sys, "argv", [*base, "--kind=process", "--share-process-prefixes", "--epochs=2",
                                      "--train", str(tmp_path / "train"), "--validation", str(tmp_path / "validation"),
                                      "--output", str(head)])
    reward_train.main()
    state = torch.load(head, weights_only=True, map_location="cpu")
    assert state["share_process_prefixes"] is True
    assert state["process_readout"]["train"] == dict(sequences=1, forwards=1, features=3)
    monkeypatch.setattr(sys, "argv", [*base, "--data", str(tmp_path / "held"), "--head", str(head)])
    reward_eval.main()
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["share_process_prefixes"] is True and report["n"] == 3
    assert report["process_readout"] == state["process_readout"]["validation"]
