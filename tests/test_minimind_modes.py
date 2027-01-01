from types import SimpleNamespace

import pytest
import torch

from scripts import minimind_modes
from scripts.minimind_eval import _official_greedy


@pytest.mark.parametrize("official,text", [
    (True, "计算得到 12\n</think>\n12"),
    (False, "【推导】\n计算得到 12\n【答案】\n12"),
])
def test_thinking_distinguishes_parseable_cutoff_from_completed_correct_answer(official, text):
    cutoff = minimind_modes.score_completion(text, "12", "steps", "length", official=official)
    assert cutoff["format_valid"] and cutoff["answer_exact"]
    assert not cutoff["format_complete"] and not cutoff["strict_success"]
    complete = minimind_modes.score_completion(text, "12", "steps", "eos", official=official)
    assert complete["format_complete"] and complete["strict_success"]
    wrong = minimind_modes.score_completion(text, "21", "steps", "eos", official=official)
    assert wrong["format_valid"] and wrong["format_complete"] and not wrong["strict_success"]


def test_malformed_reasoning_does_not_pass_strict_mode():
    for text in ("计算得到 12", "<think>计算<think>错误</think>12", "推导</think>12</think>", "\ufffd</think>12"):
        grade = minimind_modes.score_completion(text, "12", "steps", "eos", official=True)
        assert not grade["format_valid"] and not grade["strict_success"]
    direct = minimind_modes.score_completion("21", "12", "direct", "eos", official=False)
    assert direct["format_complete"] and not direct["answer_exact"]
    copy = next(prompt for _, task, prompt, _ in minimind_modes.cases() if task == "instruction")
    assert copy.splitlines()[1] == "口令：柳七墨"


@pytest.mark.parametrize(("configuration", "expected_eos", "terminal"), [
    (None, 2, 2),
    ([], 2, 2),
    ([7, 9], [7, 9], 9),
])
def test_official_greedy_resolves_configured_and_fallback_eos(configuration, expected_eos, terminal):
    def generate(**options):
        assert options["eos_token_id"] == expected_eos
        assert options["pad_token_id"] == (7 if isinstance(expected_eos, list) else 2)
        assert options["do_sample"] is False
        assert options["attention_mask"].tolist() == [[1]]
        return torch.tensor([[1, 8, terminal]])

    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=configuration), generate=generate)
    tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=None)
    assert _official_greedy(model, tokenizer, torch.tensor([[1]]), 2) == ([8, terminal], "eos")
    model.generation_config.eos_token_id = None
    tokenizer.eos_token_id = None
    with pytest.raises(ValueError, match="valid EOS"):
        _official_greedy(model, tokenizer, torch.tensor([[1]]), 2)


def test_official_modes_record_sampled_and_visible_tokens_and_condition_separately(monkeypatch):
    monkeypatch.setattr(minimind_modes, "cases", lambda: iter([("question", "fixture", "题目", "12")]))
    calls = []

    def render(messages, *, open_thinking, **options):
        assert messages == [{"role": "user", "content": "题目"}]
        calls.append(open_thinking)
        return torch.tensor([[3 if open_thinking else 1]])

    def generate(**options):
        prompt = options["input_ids"][0, 0].item()
        return torch.tensor([[prompt, 4 if prompt == 3 else 6, 2]])

    def decode(tokens, **options):
        assert options == {"skip_special_tokens": False}
        return {(4,): "推导</think>12", (6,): "12"}[tuple(tokens)]

    tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0, apply_chat_template=render, decode=decode)
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=None), generate=generate)
    report = minimind_modes.evaluate(model, tokenizer, torch.device("cpu"), 4, 2, official=True)
    assert calls == [False, True]
    for row in report["cases"]:
        assert (row["sampled_tokens"], row["visible_tokens"], row["strict_success"]) == (2, 1, True)
    with pytest.raises(ValueError, match="context and output budget"):
        minimind_modes.evaluate(model, tokenizer, torch.device("cpu"), 2, 2, official=True)
