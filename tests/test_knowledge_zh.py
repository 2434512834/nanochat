"""Regression coverage for the optional knowledge course and its native consumers."""
from collections import Counter
from hashlib import sha256
import json

import pytest

from data import knowledge_zh as course
from eval.zh_scoring import load_rows, score_turn
from nanochat.chat_protocol import render_supervised_conversation
from nanochat.local_recipe import build, read_recipe, replay
from nanochat.tokenizer import RustBPETokenizer
from nanochat.training_routes.encoding import encode_row


def test_published_splits_and_evaluation(tmp_path):
    root = tmp_path / "course"
    manifest = course.publish(root)
    assert manifest["counts"] == {
        "sft/train.jsonl": 36, "sft/dev.jsonl": 6, "mid/knowledge.jsonl": 12,
        "mid/knowledge_val.jsonl": 2, "cases.jsonl": 12,
    }
    for name, expected in manifest["files"].items():
        assert sha256((root / name).read_bytes()).hexdigest() == expected
    cases = load_rows(root / "cases.jsonl", manifest["files"]["cases.jsonl"])
    assert Counter(r["scoring"] for r in cases) == {"exact": 4, "review": 8}
    assert max(len(r["messages"]) for r in cases) == 12
    for row in cases:
        answer = row["messages"][-1]["content"]
        for stop in ("eos", "length"):
            prediction = dict(completion=answer, finish_reason=stop)
            result = score_turn(row, answer, prediction)
            assert result["correct"] is (None if row["scoring"] == "review" else stop == "eos")
    with pytest.raises(FileExistsError):
        course.publish(root)
    assert read_recipe(root / "manifest.json") == manifest


def test_local_epoch_masks_cpt_and_source_binding(tmp_path):
    root = tmp_path / "course"
    course.publish(root)
    spec = read_recipe(root / "mixture.json")
    tok = RustBPETokenizer.train_from_iterator(["这是中文分词样例。" * 40], 275)
    plan, train, dev = build(spec, tok, 2049)
    assert replay(plan, tok, 2049) == (train, dev)
    assert len({r["sample_id"] for r in train}) == len(train) == 36
    assert len(dev) == 6
    assert {r["group_id"] for r in train}.isdisjoint(r["group_id"] for r in dev)
    assert Counter(r["domain"] for r in train) == dict(standard=12, plain=12, followup=12)
    eos = tok.encode_special("<|assistant_end|>")
    for row in train + dev:
        ids, mask, _ = render_supervised_conversation(tok, row)
        expected = [token for turn in row["messages"][1::2] for token in [*tok.encode(turn["content"]), eos]]
        assert [token for token, keep in zip(ids, mask, strict=True) if keep] == expected
        assert sum(mask) == row["supervised"] > 0
    article = json.loads((root / "mid/knowledge.jsonl").read_text(encoding="utf8").splitlines()[0])
    targets = [token for ((_, labels),) in encode_row(article, "cpt", tok, 32) for token in labels]
    assert targets == tok.encode(article["text"])
    with pytest.raises(ValueError, match="overlong"):
        build(spec, tok, 1)
    with (root / "sft/train.jsonl").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        replay(plan, tok, 2049)


@pytest.mark.parametrize("fault", ["empty", "id", "incomplete", "blank", "heldout", "near", "surrogate"])
def test_invalid_topics_never_published(tmp_path, fault):
    topics = read_recipe(course.TOPICS)
    sample = topics["train"][0]
    if fault == "empty":
        topics["dev"] = []
    elif fault == "id":
        sample["id"] = topics["dev"][0]["id"]
    elif fault == "incomplete":
        sample["followup"].pop()
    elif fault == "blank":
        sample["plain"][1] = "  "
    elif fault == "heldout":
        question = json.loads(course.CASES.read_text(encoding="utf8").splitlines()[0])["messages"][0]["content"]
        sample["followup"][-2] = " ".join(question)
    elif fault == "near":
        sample["standard"][0] = "读者问：" + topics["dev"][0]["standard"][0]
    elif fault == "surrogate":
        sample["text"] = "\ud800"
    path = tmp_path / "topics.json"
    path.write_text(json.dumps(topics), encoding="utf8")
    with pytest.raises(ValueError):
        course.publish(tmp_path / "out", topics=path)
    assert not (tmp_path / "out").exists()


def test_source_change_aborts_publication(tmp_path, monkeypatch):
    path = tmp_path / "topics.json"
    path.write_bytes(course.TOPICS.read_bytes())
    scan = course.scan_near_overlap

    def change_source(*args, **kwargs):
        path.write_bytes(path.read_bytes() + b" ")
        return scan(*args, **kwargs)

    monkeypatch.setattr(course, "scan_near_overlap", change_source)
    with pytest.raises(ValueError, match="sources changed"):
        course.publish(tmp_path / "out", topics=path)
    assert not (tmp_path / "out").exists()
