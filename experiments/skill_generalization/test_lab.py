"""Regression tests for the standalone capability experiment."""

import re

import pytest
import torch
from addition import build as sums
from commands import make
from confirm import confirm
from contrast import make as contrasts
from lab import BOS, EOS, SEP, generate, network, tensors, vocab_for
from modules import cases
from paired import paired
from permute import expand


@pytest.mark.parametrize("task", range(1, 24))
def test_splits(task):
    a, b = cases(task, 384, 1), cases(task, 384, 1, True)
    assert all(rows == b[g] for g, rows in a.items() if g != "train")
    assert [v for _, v in a["train"]] == [v for _, v in b["train"]]
    assert [v for _, v in a["same"]] == [v for _, v in a["rewrite"]]
    for d in (a, b):
        qs = [q for rows in d.values() for q, v in rows]
        assert len(set(qs)) == len(qs)


def test_joint_no_duplicate_prompts():
    for d in paired():
        qs = [q for rows in d.values() for q, v in rows]
        assert len(qs) == len(set(qs)) and len(d["train"]) == 8832


def test_copy_scope_and_heldout():
    groups = confirm(192)
    training = {v for q, v in groups["train"]}
    assert "ABC" in training and not any("ADC" in v for v in training)
    assert (
        not {
            v
            for k, rows in groups.items()
            if k not in ("train", "examples")
            for q, v in rows
        }
        & training
    )
    assert max(map(len, training)) == 9
    assert min(len(v) for q, v in groups["long"]) == 10


def test_mask_and_stop():
    x, y = tensors([("复制", "A")], {"复": 4, "制": 5, "A": 6}, 7, "cpu")
    assert x.tolist() == [[BOS, 4, 5, SEP, 6, 0, 0]]
    assert y.tolist() == [[-1, -1, -1, 6, EOS, -1, -1]]


@pytest.mark.parametrize("groups", [make(192), expand(), *contrasts()])
def test_action_labels(groups):
    assert len(set(groups["train"])) == len(groups["train"])
    for k, rows in groups.items():
        for i, (q, a) in enumerate(rows):
            v = re.search("[A-Z0-9]+", q).group()
            op = (
                i % 4
                if k == "train"
                else i // 3
                if k == "examples"
                else ["copy", "reverse", "first", "last"].index(k.split("-")[1])
            )
            assert a == [v, v[::-1], v[0], v[-1]][op]


def test_addition_targets():
    for s in sums():
        for rows in s.values():
            for q, a in rows:
                nums = list(map(int, re.findall("[0-9]+", q)))
                if len(nums) == 2:
                    assert int(a.split("答")[-1]) == sum(nums)
                else:
                    assert int(a.split("=")[-1].rstrip(";")) == sum(nums)


@pytest.mark.parametrize("mode", [False, True, "end"])
def test_prefix_independence_and_free_generation(mode):
    torch.manual_seed(91)
    chars = vocab_for(confirm(96))
    m = network(chars, mode, device="cpu")
    code = {c: i + 4 for i, c in enumerate(chars)}
    x, _ = tensors([("复制ABC给我", "ABC"), ("复制ABC给我", "ADC")], code, 16, "cpu")
    first = int((x[0] != x[1]).nonzero()[0, 0])
    with torch.inference_mode():
        states = m(x)
        assert torch.equal(states[0, :first], states[1, :first])
        assert not torch.equal(states[0, first], states[1, first])
    q = "复制ADC给我"
    assert generate(m, [q], chars, 4)[0] == generate(m, [q, q], chars, 4)[0]


def test_real_example_cannot_be_solved_by_position_hook_alone():
    chars = vocab_for(confirm(192))
    m = network(chars, "end", device="cpu")
    with torch.no_grad():
        m.lm_head.weight.zero_()
    assert generate(m, ["复制ADC给我"], chars, 4) == [("<pad>" * 4, False)]
