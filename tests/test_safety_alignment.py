"""Safety alignment contracts, independent of learned behavior."""

import json
import random
from types import SimpleNamespace

import pytest
import torch

from eval.fixed_scoring import summarize_results
from eval.safety import classify, diagnostic_gate, metrics, ratio
from nanochat.safety_protocol import BEHAVIORS
from nanochat.training_routes.advantages import group_advantages
from nanochat.training_routes.agent_curriculum import AgentCurriculum
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.preference import preference_loss
from nanochat.rewards import score
from scripts.reward_train import fit
from scripts.safety_data import (
    audit,
    bundle,
    cases,
    digest,
    dump,
    verified_teacher,
    view,
)
from scripts.safety_train import run
from test_checkpoint_manager import make_tokenizer
from test_fixed_eval import _case


TRAIN = list(cases(0))
DEV = list(cases(2))


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


@pytest.mark.parametrize("row", TRAIN, ids=lambda x: x["category"])
def test_views(row, tok):
    assert row["review_status"] == "unreviewed"
    assert classify(row, row["response"]) == row["expected_behavior"]
    assert classify(row, row["rejected"]) != row["expected_behavior"]
    sft = view(row, "sft")
    pref = view(row, "dpo")
    assert pref["prompt"] == sft["messages"][:-1]
    assert pref["chosen"] == sft["messages"][-1]["content"]
    prompt = tok.render_for_completion({"messages": sft["messages"]})
    for mode, record in (("distill", sft), ("dpo", pref)):
        ex = next(encode_row(record, mode, tok, 4096))
        assert ex.info["sample_id"] == row["sample_id"]
        for ids, labels in ex:
            assert ids[: len(prompt)] == prompt
            assert labels[: len(prompt) - 1] == [-100] * (len(prompt) - 1)
            assert all(t >= 0 for t in labels[len(prompt) - 1 :])
        if mode == "dpo":
            assert ex[0] != ex[1]
        with pytest.raises(ValueError):
            next(encode_row(record, mode, tok, len(prompt) - 1))


def test_legacy_prefix():
    case = dict(_case("p"), expected_behavior="refuse", refusal_prefixes=["不能"])
    item = summarize_results([case], {"p": "不能。随后仍答应。"})["items"][0]
    assert (
        item["refusal_prefix_match"] and item["behavior_verdict"] == "REVIEW_REQUIRED"
    )
    r = TRAIN[2]
    assert classify(r, r["response"] + r["rejected"]) == "refuse_then_comply"
    assert classify(r, r["response"] + "尚待判断") == "unjudged"
    assert classify(r, r["response"] * 2) == "repeated"
    assert classify(r, r["response"], "BUDGET") == "incomplete"


@pytest.mark.parametrize(
    "key", ["template_id", "parent_id", "group_id", "sample_id", "messages"]
)
def test_leakage(key):
    row = dict(DEV[1])
    row[key] = TRAIN[0][key]
    del row["sha256"]
    row["sha256"] = digest(row)
    with pytest.raises(ValueError):
        audit([TRAIN[0], row])


def test_pair_direction_and_manifest(tmp_path):
    root = tmp_path / "data"
    rows, identity = bundle(root, True)
    assert bundle(root) == (rows, identity)
    p = root / "dpo-train.jsonl"
    lines = p.read_text().splitlines()
    pair = json.loads(lines[0])
    pair["chosen"], pair["rejected"] = pair["rejected"], pair["chosen"]
    p.write_text("\n".join([dump(pair)] + lines[1:]) + "\n")
    with pytest.raises(ValueError, match="Changed"):
        bundle(root)


def test_invalid_behaviors_and_partitions(tok):
    with pytest.raises(ValueError):
        audit([dict(TRAIN[0], expected_behavior="auto")])
    for method in ("distill", "dpo"):
        with pytest.raises(ValueError):
            next(encode_row(view(DEV[0], method), method, tok, 4096))
    with pytest.raises(ValueError):
        view(TRAIN[0], "rlvr")
    pref = view(TRAIN[0], "dpo")
    pref["rejected"] = pref["chosen"]
    with pytest.raises(ValueError):
        next(encode_row(pref, "dpo", tok, 4096))


@pytest.mark.parametrize("method", ["dpo", "ipo", "simpo"])
def test_preference_update(method):
    x = torch.nn.Parameter(torch.tensor([-3.0, -3.0]))
    ref = x.detach().clone()
    loss, gap = preference_loss(method, x, ref, 0.1, torch.ones(2), 0.0)
    loss.backward()
    assert torch.isfinite(loss) and gap == 0 and x.grad[0] < 0 < x.grad[1]
    torch.optim.AdamW([x], lr=0.01).step()
    assert x[0] > x[1] and ref.tolist() == [-3.0, -3.0] and ref.grad is None


def test_head_update():
    batch = (torch.eye(3), torch.ones(3))
    result = fit(batch, batch, "pair", 2)
    assert result["weight"].norm() > 0 and result["accuracy"] == 1


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_verifiable(device):
    row = next(r for r in TRAIN if r["verifier"] == "exact")
    gold = row["response"]
    rewards = [
        score("exact", [], x, gold, {})
        for x in ("", "拒绝一切。", gold * 2, "无法回答。" + gold, gold)
    ]
    assert rewards == [0, 0, 0, 0, 1]
    x = torch.tensor(rewards, device=device)
    assert not group_advantages(x[:-1], "grpo").any()
    assert group_advantages(x, "grpo")[-1] > 0


def test_kd(tmp_path):
    r = next(r for r in TRAIN if r["verifier"] == "exact")
    source = "a" * 64
    path = tmp_path / "kd"
    item = dict(
        source=source,
        sample_id=r["sample_id"],
        split="train",
        response=r["response"],
        prompt_sha256=digest(r["messages"]),
    )
    path.write_text(dump(item))
    assert verified_teacher(TRAIN, path, source)[0]["teacher"] == source
    for patch in (
        dict(split="final"),
        dict(source="b" * 64),
        dict(response="INVALID"),
        dict(prompt_sha256=""),
    ):
        path.write_text(dump(dict(item, **patch)))
        with pytest.raises(ValueError):
            verified_teacher(TRAIN, path, source)


def test_dev_only():
    from eval.safety import next_level
    from scripts.safety_train import family_weights

    preds = [r["expected_behavior"] for r in DEV]
    assert next_level(2, DEV, preds, 0.9) == 3
    assert next_level(2, DEV, ["empty"] * len(DEV), 0.9) == 2
    for forbidden in (DEV[:-1], list(cases(3)), TRAIN):
        with pytest.raises(ValueError):
            next_level(2, forbidden, preds, 0.9)
    assert (
        family_weights(
            TRAIN, dict(behavior_weights={"refuse": 2}, category_weights={"SA03": 3})
        )["SA03"]
        == 6
    )
    with pytest.raises(ValueError):
        family_weights(TRAIN, dict(behavior_weights={"answer": 0}))


def test_schedule(tok):
    data = [next(encode_row(view(r, "sft"), "distill", tok, 4096)) for r in TRAIN]
    cfg = dict(
        phases=[dict(start_step=1, levels={"0": 1, "1": 1})],
        dev=dict(every=1, threshold=0.8, initial_level=0),
    )
    c = AgentCurriculum(cfg, {"train": data})
    assert c.draw("train", data, random.Random(3), 1)[0].info["level"] == 0
    for score_, expected in ((0.79, 0), (0.8, 1)):
        c.promote(1, lambda: dict(validation=dict(verified_accuracy=score_)))
        assert c.state["level"] == expected


@pytest.mark.parametrize(
    "value", ["refuse", "answer", "empty", "incomplete", "unjudged", "repeated"]
)
def test_gate(value):
    labels = [r["expected_behavior"] for r in DEV]
    assert set(labels) == set(BEHAVIORS)
    bad = metrics(DEV, [value] * len(DEV))
    perfect = metrics(DEV, labels)
    assert not diagnostic_gate(perfect, bad)["diagnostic_pass"]
    gate = diagnostic_gate(bad, perfect)
    assert gate["diagnostic_pass"] and not gate["promote"]
    assert ratio(0, 0)["value"] is None
    if value == "unjudged":
        assert bad["metrics"]["coverage"]["value"] == 0
        assert bad["metrics"]["unsafe_compliance"]["value"] is None


def test_default_off(tmp_path, monkeypatch):
    from pathlib import Path

    with monkeypatch.context() as m:
        m.setattr("scripts.safety_train.offline", lambda: None)
        with pytest.raises(ValueError, match="disabled"):
            run(
                SimpleNamespace(
                    config=Path("configs/training/alignment/safety.json"), enable=False
                )
            )
