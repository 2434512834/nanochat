"""Short renderer-only fixtures for the long-context evaluation protocol."""
import json
from types import SimpleNamespace

import pytest

from scripts.validation import context


def render(messages):
    assert len(messages) == 1 and messages[0]["role"] == "user"
    return list(map(ord, messages[0]["content"]))


@pytest.mark.parametrize("kind", context.KINDS)
def test_same_question_moves_without_truncating(kind):
    positions = []
    answers = set()
    for pos in context.POSITIONS:
        ids, case = context.fit(render, kind, pos, 240, seed=42)
        assert len(ids) == case["actual_input_tokens"] == case["target_input_tokens"] == 240
        assert case["distractors"] >= 2
        text = "".join(map(chr, ids))
        assert text[case["focal_char"]:].startswith("资料甲")
        assert text[case["remote_char"]:].startswith("资料乙")
        assert "问题：" in text
        answers.add(case["answer"])
        positions.append(case["focal_char"])
        assert context.fit(render, kind, pos, 240, 42) == (ids, case)
    assert len(answers) == 1 and positions[0] < positions[1] < positions[2]


def test_context_budget_exhaustion():
    with pytest.raises(ValueError, match="Minimum"):
        context.fit(render, "binding", "middle", 5, 42)
    with pytest.raises(ValueError, match="preserve"):
        context.fit(lambda _: [2, 3], "summary", "tail", 8, 42)


def test_literal_answers_require_eos_and_clean_text():
    row = {"answer": "林夏/12345/南宁"}
    correct = dict(finish_reason="eos", completion=row["answer"],
                   generated_tokens=12, replacement_character_count=0)
    assert context.score(row, correct)["correct"]
    for wrong in ("", "林夏/12345/", "林夏/12346/南宁", row["answer"] * 2, "答案：" + row["answer"]):
        assert not context.score(row, dict(correct, completion=wrong))["correct"]
    assert not context.score(row, dict(correct, finish_reason="length"))["correct"]
    assert not context.score(row, dict(correct, replacement_character_count=1))["correct"]


def test_wrong_answers_preserve_separate_inference_result(tmp_path):
    received = []

    def predict(ids, cap):
        received.append((len(ids), cap))
        return dict(finish_reason="eos", completion="?", generated_tokens=2, replacement_character_count=0)

    ctx = SimpleNamespace(seed=42, output=tmp_path, max_new_tokens=16, context_repeats=1)
    item = {}
    context.comprehension(ctx, SimpleNamespace(render=render, tokens=predict), 256, item)
    assert item["inferred"] == "PASS" and item["understood"] == "FAIL"
    assert received == [(240, 16)] * (3 * len(context.KINDS))
    assert set(item["by_position"]) == {"head", "middle", "tail"}


def test_synthetic_sweep_cannot_claim_model_comprehension(tmp_path, monkeypatch):
    from scripts import probe_native_context

    assert context.native(SimpleNamespace(dtype="fp32", device="cuda"))["status"] == "BLOCKED"
    ctx = SimpleNamespace(dtype="fp32", device="cpu", output=tmp_path, contexts=[16], seed=21)

    def synthetic_update(length, device, seed):
        assert (length, device, seed) == (16, "cpu", 21)
        return {"validated_update": True}

    monkeypatch.setattr(probe_native_context, "probe", synthetic_update)
    result = context.native(ctx)
    assert result == {"status": "PASS", "metrics": {"synthetic_updates": 1},
                      "reason": "Synthetic native updates only"}
    assert json.loads((tmp_path / "native.jsonl").read_bytes()) == {"validated_update": True}
