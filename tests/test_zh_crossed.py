import json
from collections import Counter
from copy import deepcopy
from itertools import product

import pytest
import torch

from data.zh_skills.crossed import AXES, crossed_rows, publish, trace
from eval.zh_crossed import retention, score, score_process
from nanochat.control import control_codes, packed_control_levels
from nanochat.gpt import GPT, GPTConfig
from nanochat.local_recipe import build, read_recipe, replay
from nanochat.tokenizer import RustBPETokenizer
from scripts.zh_crossed import _snapshot, main


def test_counterfactual_cells_and_order_holdout():
    a = list(crossed_rows(12, "test", 1))
    assert a == list(crossed_rows(12, "test", 2))[: len(a)]
    sources = {r["source"] for r in a}
    assert len(sources) == 4
    for s in ("train", "dev"):
        train = list(crossed_rows(12, s, 10))
        assert all(r["skill"] != "held" and not any(r["axes"].values()) for r in train)
        assert not sources.intersection(r["source"] for r in train)
    assert Counter(tuple(r["axes"][k] for k in AXES) for r in a) == dict.fromkeys(
        product(range(2), repeat=3), 4
    )
    assert {r["skill"] for r in a} == {"seen", "held", "copy", "reverse"}
    assert trace("A0Y013", ("extract", "reverse", "add"), 7) == ["0013", "3100", "3107"]


@pytest.mark.parametrize("bad", [0, False, 1.5, -1, 10001])
def test_invalid_size(bad):
    with pytest.raises(ValueError):
        list(crossed_rows(1, "train", bad))


def test_process_rejects_invalid_paths_even_when_final_answer_matches():
    item = next(row for row in crossed_rows(42, "train", 1) if row["task"] == "process")
    gold = item["messages"][-1]["content"]
    assert score_process(item, gold, "eos")["correct"]
    assert not score_process(item, gold, "length")["correct"]
    wrong = json.loads(gold)
    wrong["steps"][1] = "wrong"
    got = score_process(item, json.dumps(wrong), "eos")
    assert (
        got["answer_correct"] and not got["correct"] and got["first_invalid_step"] == 2
    )
    for text in (
        "",
        "null",
        "[]",
        '{"answer":1e400}',
        '{"answer":NaN}',
        '{"steps":0,' + gold[1:],
    ):
        assert not score_process(item, text, "eos")["format_valid"]
    item["messages"][-1]["content"] = json.dumps(wrong)
    with pytest.raises(ValueError, match="trace"):
        score_process(item, gold, "eos")


def test_paired_effect_is_held_axis_minus_known_axis():
    rows = list(crossed_rows(1, "test", 2))
    predictions = [
        {
            "id": r["id"],
            "completion": r["messages"][-1]["content"],
            "finish_reason": "length" if r["axes"]["wording"] else "eos",
        }
        for r in rows
    ]
    result = score(rows, predictions)
    assert result["paired_effects"]["copy/wording"] == {"pairs": 8, "mean_delta": -1}
    assert result["paired_effects"]["held/content"]["mean_delta"] == 0
    assert result["steps"][0]["rate"] == 0.5
    with pytest.raises(ValueError, match="Incomplete factorial"):
        score(rows[:-1], predictions[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        score(rows, predictions + predictions[:1])


def test_publication_and_semantic_guard(tmp_path):
    root = tmp_path / "data"
    main(["prepare", "--out", str(root), "--count", "4"])
    manifest, data = _snapshot(root, ("prompts.jsonl", "test.jsonl", "sft/train.jsonl"))
    assert all(set(row) == {"id", "prompt"} for row in data["prompts.jsonl"])
    assert all(
        "answer" not in row and "axes" not in row for row in data["sft/train.jsonl"]
    )
    rows = data["test.jsonl"]
    answers = [
        {
            "id": row["id"],
            "completion": row["messages"][-1]["content"],
            "finish_reason": "eos",
        }
        for row in rows
    ]
    report = score(rows, answers)
    assert report["style"]["correct"] == {"n": 1, "hits": 1, "rate": 1}
    assert report["review"]["code"] == 1
    assert report["tasks"]["knowledge"]["hits"] == 4
    index = next(i for i, row in enumerate(rows) if row["task"] == "style")
    amount = rows[index]["numbers"][0]
    answers[index]["completion"] = answers[index]["completion"].replace(
        amount, str(int(amount) + 1)
    )
    assert score(rows, answers)["style"]["faithful"]["hits"] == 0
    assert manifest["stats"]["train"]["process"] == 4
    assert min(manifest["stats"]["dev"].values()) >= 8
    with pytest.raises(FileExistsError):
        publish(root)
    bad = json.loads((root / "manifest.json").read_bytes())
    bad["stats"]["test"]["process"] += 1
    (root / "manifest.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="coverage"):
        _snapshot(root, ("test.jsonl",))
    (root / "manifest.json").write_text(json.dumps(manifest))
    with (root / "prompts.jsonl").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="Changed"):
        _snapshot(root, ("prompts.jsonl",))


def test_native_mix_and_condition_updates(tmp_path):
    course = tmp_path / "course"
    publish(course, count=2)
    spec = read_recipe(course / "spec.json")
    tok = RustBPETokenizer.train_from_iterator(["中文" * 128], 275)
    plan, train, dev = build(spec, tok, 2049)
    assert (train, dev) == replay(plan, tok, 2049)
    assert len(train) == len(set(plan["indices"])) == sum(spec["weights"].values())
    assert {r["task"] for r in train} == {
        "instruction",
        "process",
        "style",
        "knowledge",
        "code",
        "math",
    }
    rows = [r for r in train if r["task"] == "style"]
    assert Counter(control_codes(rows)) == {1: 2, 2: 2, 3: 2, 4: 2}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = GPT(
            GPTConfig(
                sequence_len=2048,
                vocab_size=tok.get_vocab_size(),
                n_layer=1,
                n_head=1,
                n_kv_head=1,
                n_embd=32,
                ffn_hidden_dim=64,
                compute_dtype="float32",
                conditional_embedding=True,
            )
        )
        model.init_weights()
    model.configure_attention_backend(torch.device("cpu"), "sdpa")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    before = model.control_embedding.detach().clone()
    for i, row in enumerate(rows):
        ids, active = tok.render_conversation(row)
        x = torch.tensor([ids[:-1]])
        y = torch.tensor([ids[1:]]).masked_fill(
            ~torch.tensor([active[1:]], dtype=torch.bool), -1
        )
        levels = packed_control_levels(
            control_codes(rows), [(0, i, 1)], torch.zeros_like(x)
        )
        logits = model(x, control_level=levels)
        loss = model(x, y, control_level=levels)
        reference = torch.nn.functional.cross_entropy(
            logits[y.ne(-1)].float(), y[y.ne(-1)]
        )
        torch.testing.assert_close(loss, reference)
        loss.backward()
    table = model.control_embedding
    assert torch.isfinite(table.grad).all() and (table.grad.norm(dim=0) > 0).all()
    optimizer.step()
    assert (
        torch.isfinite(table).all()
        and ((table.detach() - before).norm(dim=0) > 0).all()
    )
    assert optimizer.state[table]["step"].item() == 1
    with (course / "sft/train.jsonl").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="SHA256"):
        replay(plan, tok, 2049)


def test_retention_uses_independent_anchors():
    state = {
        "contract": {
            "config": {"domains": {"zh": {"max_drop": 0.1}}},
            "files": {"zh": {"validation": {"sha256": "b" * 64}}},
        },
        "history": [
            {
                "stage": "sft",
                "updates": 6,
                "recoveries": 1,
                "start": {"zh": {"accuracy": 0.9, "loss": 0.2}},
                "end": {"zh": {"accuracy": 0.81, "loss": 0.25}},
            }
        ],
        "updates": 6,
        "ratio": 0.3,
        "best": {"zh": {"accuracy": 0.92, "loss": 0.19, "sha256": "b" * 64}},
    }
    result = retention(state)["domains"]["zh"]
    assert result["accuracy_drop"] == pytest.approx(0.11)
    assert result["loss_rise"] == pytest.approx(0.06) and not result["within_limits"]
    changed = deepcopy(state)
    changed["best"]["zh"]["sha256"] = "c" * 64
    with pytest.raises(ValueError, match="benchmark"):
        retention(changed)
    with pytest.raises(ValueError, match="finite"):
        retention(dict(state, ratio=float("nan")))
    for invalid in [float("nan"), float("inf"), False, -0.1]:
        state["history"][0]["end"]["zh"]["loss"] = invalid
        with pytest.raises(ValueError, match="finite"):
            retention(state)
