from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from nanochat.assistant_response import ToolEvent
from scripts.chat_eval import _tool_summary, run_categorical_eval, run_generative_eval
from eval.gsm8k import run_gsm8k_eval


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


@pytest.mark.parametrize("actual", [0, 1, 3])
def test_evaluators_reject_incorrect_candidate_count(monkeypatch, actual):
    monkeypatch.setattr("scripts.chat_eval.get_dist_info", lambda: (False, 0, 0, 1))

    class Engine:
        context_policy = _Policy()

        def generate_batch(self, prompt, **kwargs):
            assert kwargs["num_samples"] == 2
            result = ([prompt + [65]] * actual, [[0, 0, 1]] * actual)
            if kwargs.get("return_metadata"):
                return *result, [{"finish_reason": "length", "generated_token_ids": [65],
                                  "generated_sample_masks": [1]}] * actual
            return result

    with pytest.raises(ValueError, match="2 candidates"):
        run_generative_eval(_Task(), _Tokenizer(), _Model(), Engine(), 2, 1, 0.0, 50)
    with pytest.raises(ValueError, match="2 candidates"):
        list(run_gsm8k_eval(
            _Task(), _Tokenizer(), Engine(), ddp_rank=0, ddp_world_size=1,
            eval_policy=_Policy(), model=_Model(), device_batch_size=2,
            eval_settings=SimpleNamespace(enable_tools=False, seed=1),
            max_completion_tokens=1, num_samples=2,
        ))


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_core_replaces_report_without_modifying_linked_checkpoint(tmp_path, monkeypatch, link):
    import sys
    from eval import base_eval

    checkpoint = tmp_path / "base_checkpoints" / "d2" / "model_000002.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "base_eval" / "base_model_000002.csv"
    output.parent.mkdir()
    if link == "symlink":
        output.symlink_to(checkpoint)
    else:
        output.hardlink_to(checkpoint)
    monkeypatch.setattr(sys, "argv", ["base_eval", "--eval=core", "--device-type=cpu"])
    monkeypatch.setattr(base_eval, "get_base_dir", lambda: str(tmp_path))
    monkeypatch.setattr(base_eval, "ensure_core_bundle", lambda: None)
    monkeypatch.setattr(base_eval, "compute_init", lambda dev: (False, 0, 0, 1, "cpu"))
    monkeypatch.setattr(base_eval, "compute_cleanup", lambda: None)
    monkeypatch.setattr(base_eval, "load_model", lambda *a, **kw: (
        None, None, {"step": 2, "model_config": {"sequence_len": 8}},
    ))
    scores = {"results": {}, "core_metric": 0.5}
    monkeypatch.setattr(base_eval, "evaluate_core", lambda *a, **kw: scores)
    for metric in (0.5, 0.75):
        scores["core_metric"] = metric
        base_eval.main()
        assert checkpoint.read_bytes() == b"checkpoint"
        assert not output.is_symlink()
        assert output.read_text().strip().endswith(f"{metric:.6f}")
    scores["results"] = {"bad_row": 0.5}
    with pytest.raises(KeyError, match="centered_results"):
        base_eval.main()
    assert output.read_text().strip().endswith("0.750000")
    assert list(output.parent.iterdir()) == [output]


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
