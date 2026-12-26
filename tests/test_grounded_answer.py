import json

import pytest

from scripts.grounded_answer import LocalIndex, answer, verify


def test_evidence_and_revision(tmp_path):
    db = tmp_path / "library"
    db.write_text(
        '{"id":"A","text":"东门营业到下午三点。"}\n{"id":"B","text":"西门早晨开门。"}\n'
    )
    index = LocalIndex(db)
    q = "东门营业到什么时候"
    hit = index.search(q, k=1)
    assert hit[0]["id"] == "A" and 0 < hit[0]["score"] <= 1
    for bad in [
        '{"answer":"五点","citation":"A"}',
        '{"answer":"三点","citation":"B"}',
        '{"answer":"三点","citation":"A","citation":"B"}',
        "{}",
        "[]",
    ]:
        assert verify(bad, hit)[0] is None
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return json.dumps(
            {"citation": "A", "answer": "五点" if len(prompts) == 1 else "下午三点"}
        )

    result = answer(index, q, generate, k=1)
    assert "unsupported_quote" in prompts[-1] and result["status"] == "quoted"
    start, end = result["result"]["span"]
    assert hit[0]["text"][start:end] == "下午三点"
    assert answer(index, "xyz", generate)["attempts"] == []
    assert answer(index, q, lambda _: "not JSON")["status"] == "abstained"
    db.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        answer(index, q, generate)


def test_corpus_errors(tmp_path):
    path = tmp_path / "docs"
    for text in ["", '{"id":"a","text":"?"}', '{"id":"a","text":"a"}\n' * 2]:
        path.write_text(text)
        with pytest.raises(ValueError):
            LocalIndex(path)
