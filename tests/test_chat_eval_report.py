import pytest
import torch

from scripts.chat_eval import run_categorical_eval, run_generative_eval


class _Tokenizer:
    def render_for_completion(self, conversation):
        return [1, 2]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)

    def get_bos_token_id(self):
        return 0

    def encode(self, value):
        return [ord(value)]


class _Policy:
    def check_request(self, *args, **kwargs):
        pass

    def check_sequence_len(self, *args, **kwargs):
        pass


class _Model:
    def __init__(self, *, nonfinite=False):
        self.nonfinite = nonfinite

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, ids):
        logits = torch.zeros((*ids.shape, 68))
        logits[:, :, 65] = float("nan") if self.nonfinite else 4.0
        return logits


class _Task:
    def __init__(self, answer="A"):
        self.case = {"messages": [{"role": "user", "content": "只写 A"},
                                  {"role": "assistant", "content": answer}],
                     "letters": ["A", "B"]}

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return self.case

    def evaluate(self, conversation, completion):
        return completion == conversation["messages"][-1]["content"]


def test_generative_item_report_keeps_real_stop_and_tool_mode(monkeypatch):
    monkeypatch.setattr("scripts.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))

    class Engine:
        context_policy = _Policy()

        def generate_batch(self, prompt, **kwargs):
            assert kwargs["enable_tools"] is False
            assert kwargs["return_metadata"] is True
            return [prompt + [65]], [[0, 0, 1]], [{
                "finish_reason": "length", "generated_count": 1,
                "generated_token_ids": [65], "generated_sample_masks": [1],
                "terminal_token_id": None,
            }]

    accuracy, items = run_generative_eval(
        _Task(), _Tokenizer(), _Model(), Engine(), 1, 1, 0.0, 50,
        report_items=True, enable_tools=False,
    )
    assert accuracy == 1.0
    assert len(items) == 1
    assert items[0]["completions"] == ["A"]
    assert items[0]["generation"][0]["finish_reason"] == "length"
    assert len(items[0]["input_sha256"]) == 64


def test_categorical_item_report_and_nonfinite_gate(monkeypatch):
    monkeypatch.setattr("scripts.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))
    task, tokenizer, policy = _Task(), _Tokenizer(), _Policy()
    accuracy, items = run_categorical_eval(task, tokenizer, _Model(), 1,
                                           context_policy=policy, report_items=True)
    assert accuracy == 1.0
    assert items[0]["completion"] == "A"
    assert items[0]["answer"] == "A"
    with pytest.raises(ValueError, match="nonfinite scored logits"):
        run_categorical_eval(task, tokenizer, _Model(nonfinite=True), 1,
                             context_policy=policy, report_items=True)
