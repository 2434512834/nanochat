"""Candidate scoring never appends tokens to a live chat."""
from collections import Counter
from unittest.mock import patch

import pytest
import torch

from experiments.ar_lab.events import cases
from experiments.ar_lab.phrases import rank as reference
from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat.reasoning.phrases import rank, score_pairs
from test_checkpoint_manager import make_tokenizer


def engine(device="cpu"):
    torch.manual_seed(43)
    tok = make_tokenizer()
    config = GPTConfig(sequence_len=96, n_layer=2, n_embd=32, n_head=4, n_kv_head=2,
                       vocab_size=tok.get_vocab_size(), compute_dtype="float32")
    model = GPT(config).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    return Engine(model.eval(), tok, prefix_cache_bytes=100000)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mixed_lengths_and_sparse_projection(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs GPU")
    e = engine(device)
    tok, net = e.tokenizer, e.model
    prefix = tok.render_next_turn("选一个")
    replies = ["甲乙", "甲丙", "aa", "甲", "甲乙"]
    end = tok.encode_special("<|assistant_end|>")
    ids = [tok.encode(x)+[end] for x in replies]
    expected = reference(net, prefix, ids, length_power=.5)
    assert rank(net, prefix, ids, length_power=.5) == expected
    with patch.object(net, "_project_logits", wraps=net._project_logits) as project:
        actual = e.rank_replies("选一个", replies, batch_size=8, length_power=.5)
    sizes = [call.args[0].size(0) for call in project.call_args_list]
    answer_lengths = Counter(map(len, ids[:-1]))
    assert sorted(sizes) == sorted(length * count for length, count in answer_lengths.items())
    assert not e.prefix_cache.entries
    assert len(actual["candidates"]) == len(expected) == 4
    for a, b in zip(actual["candidates"], expected, strict=True):
        assert tok.encode(a["answer"])+[end] == list(b["ids"])
        assert a["score"] == pytest.approx(b["score"], abs=1e-5)
        assert a["logp"] == pytest.approx(b["logp"], abs=1e-5)
    # Different prefix lengths in the same forward, including a one-token final choice.
    data = [([1, 2], [3, 4, 5]), ([6, 7, 8, 9], [9]), ([2], [6])]
    values = score_pairs(net, data, batch_size=3)
    for (p, y), v in zip(data, values, strict=True):
        assert v == pytest.approx(reference(net, p, [y])[0]["logp"], abs=1e-5)


def test_repair_and_strict_eligibility():
    e = engine()
    options = ["寄出", "计划寄出", "未寄出"]
    with patch.object(e.model, "forward", side_effect=AssertionError):
        kept = e.rank_replies("状态", options, draft="未寄出")
        assert kept["reason"] == "retained" and kept["answer"] == "未寄出"
        rejected = e.rank_replies("状态", options, check=lambda _: False, draft="未寄出")
        assert rejected["reason"] == "empty" and rejected["answer"] is None
    result = e.rank_replies("状态", options, draft="寄出", check=lambda t: "计划" in t)
    assert result["answer"] == "计划寄出" and result["filtered"] == 2
    assert e.rank_replies("状态", options, min_margin=1e6)["answer"] is None
    with torch.no_grad():
        e.model.lm_head.weight.zero_()
    assert e.rank_replies("状态", ["甲","乙"])["reason"] == "ambiguous"


def test_preflight_failures_and_nonfinite():
    e = engine()
    m = e.model
    with patch.object(m, "forward", side_effect=AssertionError):
        for kwargs in ({"batch_size":True}, {"length_power": float("nan")},
                       {"min_margin":-1}, {"check":lambda _: 1}):
            with pytest.raises(ValueError):
                e.rank_replies("q", ["ab"], **kwargs)
        for bad in ([], [True], [m.config.vocab_size], [1]*97):
            with pytest.raises(ValueError):
                rank(m, [2], [[3], bad])
        with pytest.raises(ValueError):
            e.rank_replies("q", ["x"*98], draft="x"*98)
    with pytest.raises(ValueError):
        rank(m,[2],[[3]],bonus=lambda *_:float("inf"))
    with torch.no_grad():
        m.lm_head.weight.fill_(float("nan"))
    with pytest.raises(ValueError):
        rank(m,[2],[[3]])
    with pytest.raises(ValueError):
        rank(m.train(),[2],[[3]])


def test_invalid_candidates_cannot_advance_cache():
    e = engine()
    e.rank_replies("状态", ["开", "关"])
    assert not e.prefix_cache.entries
    with pytest.raises(ValueError, match="Batch size"):
        e.rank_replies("状态", ["开", "关"], batch_size=0)
    assert not e.prefix_cache.entries


def test_event_split_and_option_coverage():
    train, test, rewrite = [list(cases(s)) for s in ("train","test","rewrite")]
    assert (len(train), len(test), len(rewrite)) == (420,120,120)
    def pairs(rows):
        return {frozenset(options[:2]) for _,options,_ in rows}
    assert not pairs(train) & pairs(test) and pairs(test) == pairs(rewrite)
    assert len({p for p,_,_ in train+test+rewrite}) == 660
    assert all(g in options and options[0][0] == options[1][0] for _,options,g in train+test)
    assert sum(g not in options[1:] for _,options,g in test) == 40


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_replay_with_optimizer_and_batch_rng(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs GPU")

    def initialize():
        net = engine(device).model.train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
        return net, optimizer

    rng = torch.Generator().manual_seed(17)
    def update(net, optimizer):
        seq = torch.randint(0, 128, (4, 9), generator=rng).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = net(seq[:, :-1], seq[:, 1:])
        assert loss.isfinite()
        loss.backward()
        params = optimizer.param_groups[0]["params"]
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        assert norm > 0 and net.lm_head.weight.grad.norm() > 0
        optimizer.step()
        return loss.detach()

    net, opt = initialize()
    update(net, opt)
    initial = net.lm_head.weight.detach().clone()
    path = tmp_path/"snapshot.pt"
    torch.save((net.state_dict(), opt.state_dict(), rng.get_state()), path)
    loss = update(net, opt)
    assert (initial-net.lm_head.weight).norm() > 0
    assert opt.state[net.lm_head.weight]["step"].item() == 2
    other, resumed = initialize()
    model_state, optim_state, generator_state = torch.load(path, weights_only=True)
    other.load_state_dict(model_state)
    resumed.load_state_dict(optim_state)
    rng.set_state(generator_state)
    again = update(other, resumed)
    torch.testing.assert_close(loss, again, rtol=0, atol=0)
    for before, after in ((net, other), (opt, resumed)):
        torch.testing.assert_close(before.state_dict(), after.state_dict(), rtol=0, atol=0)
