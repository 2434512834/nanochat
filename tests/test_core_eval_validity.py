import random
from unittest.mock import patch

import pytest
import torch

from nanochat import core_eval


_META = {"task_type": "multiple_choice", "num_fewshot": 0,
         "continuation_delimiter": " "}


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
        statuses[:] = [local, (1, "example 0: ValueError: bad score")]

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
