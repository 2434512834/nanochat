"""Native autoregressive scoring with one common answer path per request."""
import json
from unittest.mock import patch

import pytest
import torch

from nanochat.reasoning.phrases import rank, score_pairs
from scripts import rank_replies
from test_ar_candidates import engine


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs GPU"))])
@pytest.mark.parametrize("chunk,batch", [(1, 1), (3, 2), (128, 6)])
def test_shared_scores_mixed_lengths_and_request_local_cache(device, chunk, batch):
    e = engine(device)
    net = e.model
    prompt = [2, 3, 4]
    # Mixed order, repeated choices, a strict prefix, and a partial final batch.
    answers = [[7, 6, 5, 3, 9], [7, 6, 4], [7, 6, 5, 2, 8], [7, 6, 4, 7], [7, 6, 5, 3, 9]]
    pairs = [(prompt, a) for a in answers]
    expected = score_pairs(net, pairs)
    with (patch.object(net, "forward", wraps=net.forward) as calls,
          patch.object(net, "_project_logits", wraps=net._project_logits) as head):
        actual = score_pairs(net, iter(pairs), batch_size=batch, projection_chunk=chunk,
                             share_answer_prefix=True)
    assert actual == pytest.approx(expected, abs=1e-5)
    assert calls.call_args_list[0].args[0].tolist() == [prompt + [7, 6]]
    suffixes = sum(len(a) - 3 for a in answers)
    assert sum(c.args[0].numel() for c in calls.call_args_list) == len(prompt) + 2 + suffixes
    rows = [c.args[0].size(0) for c in head.call_args_list]
    assert max(rows) <= chunk and sum(rows) == 3 + suffixes
    assert not e.prefix_cache.entries
    assert score_pairs(net, pairs) == expected


@pytest.mark.parametrize("answers", [
    [[3], [5], [3]], [[3, 7, 8], [3, 7, 9]], [[3, 7, 8], [3, 7, 8]],
])
def test_shared_last_distribution_needs_no_branch_cache(answers):
    net = engine().model
    prompt = [2] * (net.config.sequence_len - len(answers[0]))
    pairs = [(prompt, a) for a in answers]
    expected = score_pairs(net, pairs)
    with (patch("nanochat.reasoning.phrases._cache", side_effect=AssertionError),
          patch.object(net, "forward", wraps=net.forward) as calls):
        actual = score_pairs(net, pairs, share_answer_prefix=True, projection_chunk=1)
    assert calls.call_count == 1
    assert calls.call_args.args[0].size(1) == net.config.sequence_len - 1
    assert actual == pytest.approx(expected, abs=1e-5)


def test_shared_request_checks_all_candidates_and_nonfinite_scores():
    e = engine()
    net = e.model
    pairs = [([1], [3]), ([1], [3, 4]), ([1], [5, 2])]
    assert score_pairs(net, pairs, share_answer_prefix=True, batch_size=2) == pytest.approx(
        score_pairs(net, pairs), abs=1e-5)
    with patch.object(net, "forward", side_effect=AssertionError):
        assert score_pairs(net, [], share_answer_prefix=True) == []
        for pair in (([3], [4]), ([1], []), ([1], [2] * net.config.sequence_len)):
            with pytest.raises(ValueError):
                score_pairs(net, [([1], [2]), pair], share_answer_prefix=True)
        with pytest.raises(ValueError, match="boolean"):
            e.rank_replies("q", ["a"], draft="a", share_answer_prefix=1)
        kept = e.rank_replies("q", ["a", "b"], draft="a", share_answer_prefix=True)
        assert kept["reason"] == "retained"
    with torch.no_grad():
        net.lm_head.weight.zero_()
    assert [r["ids"] for r in rank(net, [1], [[3], [2]], share_answer_prefix=True)] == [(3,), (2,)]
    with torch.no_grad():
        # An unrelated invalid vocabulary row still poisons the full denominator.
        net.lm_head.weight[6].fill_(torch.nan)
    with pytest.raises(ValueError, match="finite"):
        score_pairs(net, [([1], [3]), ([1], [2])], share_answer_prefix=True)


def test_rank_cli_preserves_eligibility_lengths_and_terminator(monkeypatch, capsys):
    e = engine()
    options = ["材料已发", "材料已到", "材料已发", "拒绝"]
    expected = e.rank_replies("进度", options, check=lambda s: s != "拒绝", length_power=.5)
    monkeypatch.setattr(rank_replies, "build_model", lambda *a, **kw: (
        e.model, e.tokenizer, {"checkpoint_id": "demo"}))
    args = ["--source-dir=.", "--source-step=3", "--prompt=进度", "--device=cpu", "--length-power=.5",
            "--forbid=拒绝", "--share-answer-prefix", "--batch-size=2", "--projection-chunk=2"]
    capsys.readouterr()
    with patch.object(e.model, "forward", wraps=e.model.forward) as calls:
        rank_replies.main(args + ["--choice=" + s for s in options])
    result = json.loads(capsys.readouterr().out)
    assert calls.call_args_list[0].args[0].size(1) > len(e.tokenizer.render_next_turn("进度"))
    assert result["checkpoint"] == "demo" and result["filtered"] == 1
    by_text = {row["answer"]: row for row in result["candidates"]}
    assert len(by_text) == 2
    for row in expected["candidates"]:
        actual = by_text[row["answer"]]
        assert actual["tokens"] == len(e.tokenizer.encode(row["answer"])) + 1
        assert actual["logp"] == pytest.approx(row["logp"], abs=1e-5)
        assert actual["score"] == pytest.approx(row["score"], abs=1e-5)
