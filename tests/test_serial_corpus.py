"""Coverage and leakage tests for D01.001. Never read production blind rows."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from experiments.serial_text import corpus


def test_training_prefix_and_domain():
    rows = corpus.train(512)
    assert rows == corpus.train(8192)[:512]
    assert len(set(r["input"] for r in rows)) == len(set(r["target"] for r in rows)) == 512
    assert {len(r["target"]) for r in rows} == set(range(1, 13))
    assert {r["family_id"] for r in rows} == set(corpus.TRAIN)
    targets = [r["target"] for r in rows]
    assert any(x.isdigit() and x.startswith("0") and len(x) > 1 for x in targets)
    assert any("  " in x for x in targets)
    assert any(x != x.strip() for x in targets)
    assert any(any(a == b for a, b in zip(x, x[1:])) for x in targets)
    assert any(any(c in corpus.MARKS for c in x) for x in targets)
    assert set("".join(targets)) & set(corpus.HAN)
    assert all(r["context"] == [] and r["target"] in r["input"] for r in rows)
    with ThreadPoolExecutor(2) as executor:
        assert list(executor.map(corpus.train, [512] * 2)) == [rows, rows]


def test_public_checks_and_development():
    rows, dev, public = corpus.train(512), corpus.dev(), corpus.public()
    result = corpus.audit(rows, {"dev": dev, "public": public})
    assert json.loads(json.dumps(result))["sets"]["public"]["shared_train_prompts"] == 1
    assert [(r["input"], r["target"]) for r in public[:3]] == [
        ("把ABC复制给我", "ABC"), ("请把ABC复制给我一下", "ABC"), ("请把ADC复制给我", "ADC"),
    ]
    assert not any("请把" in r["input"] or r["target"] == "ADC" for r in rows + dev)
    assert public[-1]["target"] == "a  B-03!"
    assert Counter(r["group"] for r in dev) == dict.fromkeys("ABCDE", 50)
    assert {len(r["target"]) for r in dev if r["group"] == "E"} == set(range(13, 25))
    assert result["sets"]["dev"]["shared_train_prompts"] == 0
    for group, summary in result["sets"]["dev"]["groups"].items():
        assert summary["shared_train_targets"] == (50 if group == "B" else 0)
        assert bool(summary["shared_train_templates"]) == (group in "AE")
        if group in "BCD":
            assert summary["max_template_similarity"] < .8


def test_partition_rules_on_disposable_seed(monkeypatch):
    # Exercise source routing on a disposable seed, outside real blind runs.
    monkeypatch.setattr(corpus, "SEED", 1034)
    training = corpus.train(512)
    held = {"dev": corpus.dev(), "public": corpus.public()}
    for side in (1, 2):
        controls = corpus.controls(side)
        assert len(controls) == len({r["target"] for r in controls}) == 100
        assert all(r["target"] != r["target"][::-1] for r in controls)
        held[f"control{side}"] = controls
        for batch in range(1, corpus.BATCHES + 1):
            panel = corpus.blind(batch, side)
            assert Counter(r["group"] for r in panel) == dict.fromkeys("ABCDE", 100)
            familiar = [r["target"] for r in panel if r["group"] == "B"]
            assert len(set(familiar)) == 50 and set(Counter(familiar).values()) == {2}
            difficult = [r for r in panel if r["group"] == "D"]
            assert all(r["distractor"] and r["quotes"] for r in difficult)
            assert sum(r["input"].index(r["target"]) < r["input"].index(r["distractor"])
                       for r in difficult) == 50
            assert {len(r["target"]) for r in panel if r["group"] == "E"} == set(range(13, 25))
            held[f"{batch}-{side}"] = panel
    corpus.audit(training, held)
    for rows in [training, *held.values()]:
        assert max(len(r["input"]) for r in rows) <= 48
        assert set("".join(r["input"] for r in rows)) <= set(corpus.ALPHABET)


@pytest.mark.parametrize("bad", [0, -1, True, 262145, 1.5])
def test_invalid_sizes(bad):
    with pytest.raises(ValueError):
        corpus.train(bad)
    with pytest.raises(ValueError):
        corpus.blind(bad, 1)
    with pytest.raises(ValueError):
        corpus.controls(bad)


@pytest.mark.parametrize("changes", [
    dict(task_id="D01.002"), dict(target=""), dict(input=""), dict(context=["example"]),
    dict(split="dev"), dict(validator="loose"), dict(data_version="future"),
    dict(target="1" * 13, content_id="1" * 13, input="把" + "1" * 13 + "复制给我", difficulty=13),
    dict(template="请把{x}复制给我一下", input="请把ABC复制给我一下"),
])
def test_reject_mismatched_training(changes):
    rows = corpus.train(512)
    rows[0].update(changes)
    with pytest.raises(ValueError):
        corpus.audit(rows, {})


def test_reject_split_leakage_and_missing_records():
    training, dev = corpus.train(512), corpus.dev()
    with pytest.raises(ValueError):
        corpus.audit(training, {"dev": dev[:-1]})
    with pytest.raises(ValueError):
        corpus.audit(training, {"dev": dev, "leaked": dev})
    with pytest.raises(ValueError):
        corpus.audit(training + training[:1], {})
    dev[0].update(target="ABC", content_id="ABC", difficulty=3, quotes="",
                  template="把{x}复制给我", family_id="ba_copy", input="把ABC复制给我")
    with pytest.raises(ValueError):
        corpus.audit(training, {"dev": dev})
