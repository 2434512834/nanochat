from dataclasses import asdict

import pytest
import torch

from nanochat.assistant_response import ToolEvent
from scripts.chat_eval import _tool_summary, run_categorical_eval, run_generative_eval


class _Tokenizer:
    def encode_special(self, symbol):
        return {"<|python_start|>": 256, "<|python_end|>": 257}[symbol]

    def render_for_completion(self, conversation, *, max_tokens=2048):
        assert max_tokens is None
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


class _CountingTask(_Task):
    def __init__(self, count=3):
        super().__init__()
        self.reads = [0] * count

    def __len__(self):
        return len(self.reads)

    def __getitem__(self, index):
        self.reads[index] += 1
        return self.case


class _CountingTokenizer(_Tokenizer):
    def __init__(self):
        self.renders = 0

    def render_for_completion(self, conversation, *, max_tokens=2048):
        self.renders += 1
        return super().render_for_completion(conversation, max_tokens=max_tokens)


def test_generative_item_report_keeps_real_stop_and_tool_mode(monkeypatch):
    monkeypatch.setattr("scripts.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))

    class Engine:
        context_policy = _Policy()

        def generate_batch(self, prompt, **kwargs):
            assert kwargs["enable_tools"] is False
            assert kwargs["return_metadata"] is True
            assert kwargs["seed"] == 99
            return [prompt + [65]], [[0, 0, 1]], [{
                "finish_reason": "length", "generated_count": 1,
                "generated_token_ids": [65], "generated_sample_masks": [1],
                "terminal_token_id": None,
            }]

    accuracy, items = run_generative_eval(
        _Task(), _Tokenizer(), _Model(), Engine(), 1, 1, 0.0, 50,
        report_items=True, enable_tools=False, seed=99,
    )
    assert accuracy == 1.0
    assert len(items) == 1
    assert items[0]["completions"] == ["A"]
    assert items[0]["generation"][0]["finish_reason"] == "length"
    assert items[0]["responses"][0]["content"] == "A"
    assert len(items[0]["input_sha256"]) == 64


def test_generative_tool_report_scores_only_assistant_text(monkeypatch):
    monkeypatch.setattr("scripts.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))
    names = ("<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>")
    control = dict(zip(names, range(256, 260), strict=True))
    expression = (49, 43, 49)
    generated = [256, *expression, 257, 258, 50, 259, 65]
    masks = [1, 1, 1, 1, 1, 0, 0, 0, 1]

    class Tokenizer(_Tokenizer):
        def encode_special(self, symbol):
            return control[symbol]

    class Engine:
        context_policy = _Policy()

        def generate_batch(self, prompt, **kwargs):
            return [prompt + generated], [[0, 0, *masks]], [{
                "finish_reason": "length", "generated_token_ids": generated, "generated_sample_masks": masks,
                "tool_events": [asdict(ToolEvent(0, 7, "success", True, expression, (50,)))],
            }]

    tokenizer = Tokenizer()
    raw_completion = tokenizer.decode(generated)
    accuracy, items = run_generative_eval(
        _Task("A"), tokenizer, _Model(), Engine(), 1, 9, 0.0, 50, report_items=True,
    )
    assert accuracy == 1.0
    assert items[0]["completions"] == ["A"]
    assert items[0]["raw_completions"] == [raw_completion]
    assert run_generative_eval(_Task("A"), tokenizer, _Model(), Engine(), 1, 9, 0.0, 50) == 1.0
    assert items[0]["responses"][0]["content"] == "A"
    assert items[0]["responses"][0]["tool_calls"][0]["expression"] == "1+1"
    assert items[0]["responses"][0]["tool_results"][0]["status"] == "success"
    assert _tool_summary(items) == {"calls": 1, "successes": 1, "failures": 0}
    assert run_generative_eval(_Task(raw_completion), tokenizer, _Model(), Engine(), 1, 9, 0.0, 50) == 0.0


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


@pytest.mark.parametrize(("cache_bytes", "expected_reads"), [
    (64 * 1024 * 1024, 1), (0, 2),
])
def test_generative_preflight_reuses_bounded_local_examples(monkeypatch, cache_bytes, expected_reads):
    monkeypatch.setattr("scripts.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))
    monkeypatch.setattr("scripts.chat_eval._PREFLIGHT_CACHE_BYTES", cache_bytes)
    task, tokenizer = _CountingTask(), _CountingTokenizer()

    class Engine:
        context_policy = _Policy()

        def generate_batch(self, prompt, **kwargs):
            return [prompt + [65]], [[0, 0, 1]], [{
                "finish_reason": "length", "generated_token_ids": [65], "generated_sample_masks": [1],
            }]

    accuracy = run_generative_eval(task, tokenizer, _Model(), Engine(), 1, 1, 0.0, 50)
    assert accuracy == 1.0
    assert task.reads == [expected_reads] * len(task)
    assert tokenizer.renders == expected_reads * len(task)


def test_categorical_preflight_reuses_batched_examples(monkeypatch):
    monkeypatch.setattr("scripts.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))
    task, tokenizer = _CountingTask(), _CountingTokenizer()
    accuracy, items = run_categorical_eval(task, tokenizer, _Model(), 2,
                                           context_policy=_Policy(), report_items=True)
    assert accuracy == 1.0
    assert len(items) == len(task)
    assert task.reads == [1] * len(task)
    assert tokenizer.renders == len(task)


@pytest.mark.parametrize("evaluation", ["generative", "categorical"])
def test_full_prompt_is_rejected_before_scoring(monkeypatch, evaluation):
    monkeypatch.setattr("scripts.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))

    class TruncatingTokenizer(_Tokenizer):
        def render_for_completion(self, conversation, *, max_tokens=4):
            full = [1] * conversation["prompt_length"]
            return full if max_tokens is None else full[:max_tokens]

    class Task(_Task):
        def __getitem__(self, index):
            return {**self.case, "prompt_length": 6}

    class LimitedPolicy(_Policy):
        def check_request(self, prompt_length, budget, **kwargs):
            if prompt_length + budget > 5:
                raise ValueError("above context limit")

        def check_sequence_len(self, prompt_length, **kwargs):
            if prompt_length > 4:
                raise ValueError("above context limit")

    class NoScoringModel(_Model):
        def __call__(self, ids):
            raise AssertionError("model scoring started before context preflight")

    class NoGenerationEngine:
        context_policy = LimitedPolicy()

        def generate_batch(self, prompt, **kwargs):
            raise AssertionError("generation started before context preflight")

    task, tokenizer, model = Task(), TruncatingTokenizer(), NoScoringModel()
    with pytest.raises(ValueError, match=r"Context preflight rejected 1/1 selected examples.*No examples were skipped or scored"):
        if evaluation == "generative":
            run_generative_eval(task, tokenizer, model, NoGenerationEngine(), 1, 1, 0.0, 50)
        else:
            run_categorical_eval(task, tokenizer, model, 1, context_policy=LimitedPolicy())
