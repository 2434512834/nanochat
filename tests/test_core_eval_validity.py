import json
import random
from unittest.mock import patch

import pytest
import torch

from nanochat import core_eval


_META = {"task_type": "multiple_choice", "num_fewshot": 0,
         "continuation_delimiter": " "}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("start", [0, 1, 6])
def test_core_suffix_matches_full_reference(dtype, start):
    generator = torch.Generator().manual_seed(32)
    ids = torch.randint(17, (3, 8), generator=generator)
    logits = torch.randn(3, 17, 8, generator=generator).to(dtype).transpose(1, 2)
    logits[:, :start] = float("nan")

    def model(x):
        assert x is ids
        return logits

    expected = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, 17), ids[:, 1:].reshape(-1), reduction="none"
    ).view(3, 7)
    for predict in (False, True):
        loss, pred = core_eval.forward_model(model, ids, start, predict)
        torch.testing.assert_close(loss[:, :-1], expected[:, start:], atol=0, rtol=0)
        assert torch.isnan(loss[:, -1]).all()
        if predict:
            assert torch.equal(pred, logits[:, start:].argmax(-1))
        else:
            assert pred is None


def test_core_cached_templates_preserve_distinct_examples_and_reject_missing_fields():
    from jinja2 import UndefinedError
    for query in ("a", "b", "中文"):
        item = dict(query=query, choices=["A", "B"])
        assert core_eval.render_prompts_mc(item, " ") == [query + " A", query + " B"]
    assert core_eval.render_prompts_schema(dict(context_options=["ab", "z"], continuation="c"), "") == ["abc", "zc"]
    assert core_eval.render_prompts_lm(dict(context=" hi ", continuation="ok"), " ") == ["hi", "hi ok"]
    with pytest.raises(UndefinedError):
        core_eval.render_prompts_mc({"choices": ["A", "B"]}, " ")


def test_core_invalid_lm_prefix_is_never_silently_scored():
    class Tokenizer(_Tokenizer):
        def __call__(self, prompts, *, prepend):
            return [[prepend, 1], [prepend, 2, 3]]
    with pytest.raises(ValueError, match="exact token prefix"):
        core_eval.batch_sequences_lm(Tokenizer(), ["a", "ab"])


@pytest.mark.parametrize("size,index,count", [
    (1, 0, 0), (1, -1, 1), (2, 1, 1), (17, 0, 5),
    (17, 8, 5), (17, 16, 5), (100_000, 47_520, 3),
])
def test_fewshot_indices_match_previous_seeded_sampling(size, index, count):
    expected = random.Random(1234 + index).sample(
        [candidate for candidate in range(size) if candidate != index], count,
    )
    actual = core_eval.sample_fewshot_indices(size, index, count)
    assert actual == expected
    assert len(actual) == len(set(actual))


def test_fewshot_indices_keep_oversubscribed_failure():
    with pytest.raises(ValueError, match="larger than population"):
        core_eval.sample_fewshot_indices(2, 0, 2)


class _Tokenizer:
    def get_bos_token_id(self):
        return 0


def test_core_rejects_empty_task():
    with pytest.raises(ValueError, match="no examples"):
        core_eval.evaluate_task(None, None, [], torch.device("cpu"), _META)


@pytest.mark.parametrize("scored_loss,valid", [(1.0, True), (float("nan"), False)])
def test_core_checks_only_the_scoring_span(monkeypatch, scored_loss, valid):
    monkeypatch.setattr(core_eval, "render_prompts_mc", lambda *args: ["option"])
    monkeypatch.setattr(core_eval, "batch_sequences_mc",
                        lambda *args: ([[0, 1, 2]], [1], [2]))
    monkeypatch.setattr(core_eval, "forward_model",
                        lambda *args: (torch.tensor([[scored_loss, float("nan"), float("nan")]]),
                                       torch.zeros((1, 3), dtype=torch.int64)))
    data = [{"gold": 0}]
    if valid:
        assert core_eval.evaluate_example(0, object(), _Tokenizer(), data,
                                          torch.device("cpu"), _META)
    else:
        with pytest.raises(ValueError, match="NaN or Inf at a scored position"):
            core_eval.evaluate_example(0, object(), _Tokenizer(), data,
                                       torch.device("cpu"), _META)


def test_core_rejects_empty_candidate_span(monkeypatch):
    monkeypatch.setattr(core_eval, "render_prompts_mc", lambda *args: ["option"])
    monkeypatch.setattr(core_eval, "batch_sequences_mc",
                        lambda *args: ([[0, 1]], [1], [1]))
    with pytest.raises(ValueError, match="empty or invalid scoring span"):
        core_eval.evaluate_example(0, object(), _Tokenizer(), [{"gold": 0}],
                                   torch.device("cpu"), _META)


def test_core_remote_rank_failure_is_reported_before_score_reduction(monkeypatch):
    monkeypatch.setattr(core_eval, "evaluate_example", lambda *args: True)

    def gather(statuses, local):
        statuses[:] = [local, (local[0], "example 0: ValueError: bad score")]

    with patch.object(core_eval.dist, "is_initialized", return_value=True), \
         patch.object(core_eval.dist, "get_rank", return_value=0), \
         patch.object(core_eval.dist, "get_world_size", return_value=2), \
         patch.object(core_eval.dist, "all_gather_object", side_effect=gather), \
         patch.object(core_eval.dist, "all_reduce") as reduce:
        with pytest.raises(ValueError, match="rank 1: example 0"):
            core_eval.evaluate_task(None, None, [{}], torch.device("cpu"), _META)
        reduce.assert_not_called()


def test_core_bundle_rejects_empty_task_list(tmp_path, monkeypatch):
    from scripts import base_eval

    (tmp_path / "core.yaml").write_text("icl_tasks: []\n", encoding="utf-8")
    monkeypatch.setattr(base_eval, "ensure_core_bundle", lambda: str(tmp_path))
    with pytest.raises(ValueError, match="no evaluation tasks"):
        base_eval.evaluate_core(None, None, torch.device("cpu"))


def test_core_subsample_excludes_test_demonstrations(tmp_path, monkeypatch):
    from scripts import base_eval

    (tmp_path / "eval_data").mkdir()
    (tmp_path / "core.yaml").write_text(json.dumps({"icl_tasks": [{
        "label": "demo", "dataset_uri": "demo.jsonl",
        "icl_task_type": "multiple_choice", "num_fewshot": [2],
    }]}), encoding="utf-8")
    (tmp_path / "eval_meta_data.csv").write_text(
        "Eval Task,Random baseline\ndemo,50\n", encoding="utf-8",
    )
    rows = [{"query": f"Question {index}?", "choices": ["A", "B"], "gold": 0}
            for index in range(10)]
    (tmp_path / "eval_data" / "demo.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8",
    )
    monkeypatch.setattr(base_eval, "ensure_core_bundle", lambda: str(tmp_path))
    rendered = []
    original_render = core_eval.render_prompts_mc

    def render(item, delimiter, fewshot):
        rendered.append((item, fewshot))
        return original_render(item, delimiter, fewshot)

    monkeypatch.setattr(core_eval, "render_prompts_mc", render)

    class Tokenizer:
        def get_bos_token_id(self):
            return 0

        def __call__(self, prompts, *, prepend):
            return [[prepend, *prompt.encode("utf-8")] for prompt in prompts]

    class Model:
        def __call__(self, tokens):
            # Equal option likelihoods select the first option, the reference.
            return torch.zeros((*tokens.shape, 256), device=tokens.device)

    results = base_eval.evaluate_core(Model(), Tokenizer(), torch.device("cpu"), max_per_task=1)
    assert results["results"] == {"demo": 1.0}
    assert len(rendered) == 1
    query, fewshot = rendered[0]
    assert fewshot == []


def test_core_score_limit_keeps_the_same_fewshot_prompts(monkeypatch):
    data = list(range(10))
    observed = []

    def evaluate(index, model, tokenizer, pool, device, meta):
        assert pool is data
        observed.append((index, core_eval.sample_fewshot_indices(len(pool), index, 2)))
        return index % 2 == 0

    monkeypatch.setattr(core_eval, "evaluate_example", evaluate)
    core_eval.evaluate_task(None, None, data, torch.device("cpu"), _META)
    full_prompts = observed[:]
    observed.clear()
    score = core_eval.evaluate_task(None, None, data, torch.device("cpu"), _META, max_examples=3)
    assert observed == full_prompts[:3]
    assert score == pytest.approx(2 / 3)


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_core_distributed_score_limit_covers_only_selected_queries(monkeypatch, rank):
    visited = []

    def evaluate(index, *args):
        visited.append(index)
        return index == 0

    def gather(statuses, local):
        assert local == ((5, 2), None)
        statuses[:] = [local] * 3

    def reduce(correct, op):
        assert tuple(correct.shape) == (2,)
        correct.copy_(torch.tensor([1., 0.]))

    monkeypatch.setattr(core_eval, "evaluate_example", evaluate)
    with patch.object(core_eval.dist, "is_initialized", return_value=True), \
         patch.object(core_eval.dist, "get_rank", return_value=rank), \
         patch.object(core_eval.dist, "get_world_size", return_value=3), \
         patch.object(core_eval.dist, "all_gather_object", side_effect=gather), \
         patch.object(core_eval.dist, "all_reduce", side_effect=reduce):
        score = core_eval.evaluate_task(None, None, [{}] * 5, torch.device("cpu"),
                                        _META, max_examples=2)
    assert visited == list(range(rank, 2, 3))
    assert score == 0.5


def test_core_distributed_score_limit_mismatch_is_rejected_before_reduction(monkeypatch):
    monkeypatch.setattr(core_eval, "evaluate_example", lambda *args: True)

    def gather(statuses, local):
        statuses[:] = [local, ((5, 3), None)]

    with patch.object(core_eval.dist, "is_initialized", return_value=True), \
         patch.object(core_eval.dist, "get_rank", return_value=0), \
         patch.object(core_eval.dist, "get_world_size", return_value=2), \
         patch.object(core_eval.dist, "all_gather_object", side_effect=gather), \
         patch.object(core_eval.dist, "all_reduce") as reduce:
        with pytest.raises(ValueError, match="ranks disagree on task size"):
            core_eval.evaluate_task(None, None, [{}] * 5, torch.device("cpu"),
                                    _META, max_examples=2)
        reduce.assert_not_called()
