import json
import math

import numpy as np
import pytest
import torch

from scripts.minimind_eval import _encode_boundary, _native_lm, _portable_metrics, paired_accuracy


class CharacterTokenizer:
    def encode(self, text):
        return [ord(character) - ord("a") + 1 for character in text]

    def get_bos_token_id(self):
        return 0

    def render_for_completion(self, conversation):
        assert conversation["messages"][-1] == {"role": "assistant", "content": ""}
        return [0, 5, 6]


def request(kind, *args):
    pytest.importorskip("lm_eval")
    from lm_eval.api.instance import Instance

    return Instance(request_type=kind, doc={}, arguments=args, idx=0, metadata=("fixture", 0, 1))


def test_boundary_merge_preserves_foreground_answer_tokens():
    def encode(text):
        return [9] if text == "ab" else [ord(letter) for letter in text]

    assert _encode_boundary(encode, "a", "b") == ([ord("a")], [ord("b")], True)
    assert _encode_boundary(encode, "a \n\n", "b") == ([ord("a"), 32, 10, 10], [ord("b")], False)

    def merge_newline(text):
        return [9] if text == "\nb" else [ord(letter) for letter in text]

    assert _encode_boundary(merge_newline, "\n", "b") == ([10], [ord("b")], True)


def test_native_likelihood_batches_causal_spans_and_reuses_one_token_choices():
    class Model:
        def __init__(self):
            self.inputs = []
            self.projected_rows = []

        def __call__(self, tokens, *, logits_mode):
            assert logits_mode == "hidden"
            self.inputs.append(tokens.tolist())
            return tokens[..., None]

        def _project_logits(self, states):
            self.projected_rows.append(len(states))
            return torch.nn.functional.one_hot((states[:, 0] + 1) % 8, 8).float() * 2

    requests = [request("loglikelihood", *pair) for pair in (
        ("a", "b"), ("ab", "cd"), ("a", "c"), ("abcdef", "f"), ("", "a"), ("x", ""),
    )]
    model = Model()
    lm = _native_lm(model, CharacterTokenizer(), "fixture", torch.device("cpu"), capacity=4, batch_size=2)
    scores, exact = zip(*lm.loglikelihood(requests), strict=True)
    correct = 2 - math.log(math.exp(2) + 7)
    wrong = correct - 2
    assert scores == pytest.approx([correct, 2 * correct, wrong, wrong, correct, 0])
    assert exact == (True, True, False, False, True, True)
    assert model.inputs == [[[3, 4, 5, 6], [1, 2, 3, 0]], [[1], [0]]]
    assert model.projected_rows == [3, 2]
    assert lm.truncated == 1


def test_rolling_scores_every_token_once_and_uses_no_next_document_context():
    requests = [request("loglikelihood_rolling", text) for text in ("abcdabcd", "", "ab")]
    windows = []

    def model(tokens):
        windows.append(tokens.tolist()[0])
        return torch.nn.functional.one_hot((tokens + 1) % 8, 8).float() * 2

    lm = _native_lm(model, CharacterTokenizer(), "fixture", torch.device("cpu"), capacity=3)
    scores = lm.loglikelihood_rolling(requests)
    normalizer = math.log(math.exp(2) + 7)
    assert scores == pytest.approx([7 * 2 - 8 * normalizer, 0.0, 2 * (2 - normalizer)])
    assert windows == [[0, 1, 2], [3, 4, 1], [1, 2, 3], [0, 1]]
    assert lm.truncated == 0


def test_generate_accepts_native_chat_templates_budget_and_earliest_stop(monkeypatch):
    from eval import fixed_scoring
    from nanochat import engine

    kwargs = {"until": ["late", "stop"], "max_gen_toks": 2, "do_sample": False}
    sample = request("generate_until", "abcdefg", kwargs)
    calls = []

    def collect(_engine, prompt, _tokenizer, **options):
        calls.append((prompt, options))
        return {"completion": "visiblestopthenlate", "finish_reason": "length"}

    monkeypatch.setattr(engine, "Engine", lambda *args: object())
    monkeypatch.setattr(fixed_scoring, "collect_generation", collect)
    lm = _native_lm(None, CharacterTokenizer(), "fixture", torch.device("cpu"), capacity=6)
    messages = [{"role": "user", "content": "example"}]
    wrapped = request("generate_until", lm.apply_chat_template(messages), kwargs)
    assert lm.generate_until([sample, wrapped]) == ["visible", "visible"]
    assert calls == [([4, 5, 6, 7], {"max_tokens": 2, "enable_tools": False, "temperature": 0.0}),
                     ([0, 5, 6], {"max_tokens": 2, "enable_tools": False, "temperature": 0.0})]
    assert kwargs == {"until": ["late", "stop"], "max_gen_toks": 2, "do_sample": False}
    assert lm.generation_truncated_prompts == 1
    assert lm.generation_text_stops == 2
    assert lm.generation_finishes == {"length": 2}
    with pytest.raises(ValueError, match="greedy"):
        lm.generate_until([request("generate_until", "a", {"do_sample": True})])
    with pytest.raises(ValueError, match="at least one context token"):
        lm.generate_until([request("generate_until", "a", {"max_gen_toks": 6})])


def test_paired_exact_match_binds_the_filter():
    left = {"math": [{"doc_id": 0, "doc_hash": "fixed", "filter": "strict", "exact_match": 1}]}
    right = {"math": [{"doc_id": 0, "doc_hash": "fixed", "filter": "strict", "exact_match": 0}]}
    assert paired_accuracy(left, right)["math"]["exact_match"]["nanochat_only"] == 1
    right["math"][0]["filter"] = "flexible"
    with pytest.raises(ValueError, match="Benchmark inputs differ"):
        paired_accuracy(left, right)


def test_paired_accuracy_requires_matching_answer_options_and_unique_complete_rows():
    row = {"doc_id": 0, "doc_hash": "doc", "filter": "none", "target_hash": "target", "acc": 1,
           "arguments": [["native prompt", "a"], ["native prompt", "b"]]}
    official = {**row, "arguments": [["official prompt", "a"], ["official prompt", "b"]]}
    assert paired_accuracy({"task": [row]}, {"task": [official]})["task"]["acc"]["n"] == 1
    for changed in ({"target_hash": "other"}, {"arguments": list(reversed(official["arguments"]))}):
        with pytest.raises(ValueError, match="Benchmark inputs differ"):
            paired_accuracy({"task": [row]}, {"task": [{**official, **changed}]})
    with pytest.raises(ValueError, match="Duplicate benchmark sample"):
        paired_accuracy({"task": [row, row]}, {"task": [official, official]})
    with pytest.raises(ValueError, match="Incomplete or nonbinary paired acc"):
        paired_accuracy({"task": [row]}, {"task": [{**official, "acc": None}]})


def test_paired_metrics_keep_strict_and_flexible_results_separate():
    strict = {"doc_id": 0, "doc_hash": "fixed", "filter": "strict", "exact_match": np.int64(1)}
    flexible = {**strict, "filter": "flexible", "exact_match": np.int64(0)}
    native = {"math": [strict, flexible]}
    official = {"math": [{**strict, "exact_match": 0}, {**flexible, "exact_match": 1}]}
    result = paired_accuracy(native, official)["math"]
    assert result["exact_match,strict"]["difference"] == 1
    assert result["exact_match,flexible"]["difference"] == -1
    metrics = _portable_metrics({"metrics": [np.int64(1), np.float32(0.5)], "paired": result})
    assert json.loads(json.dumps(metrics, allow_nan=False)) == {"metrics": [1, 0.5], "paired": result}
    with pytest.raises(ValueError, match="Out of range float values"):
        json.dumps(_portable_metrics({"metric": np.float64("nan")}), allow_nan=False)
