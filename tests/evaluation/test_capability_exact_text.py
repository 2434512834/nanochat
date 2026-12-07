import pytest

from nanochat.post_training.rejection_distillation import build_distilled_sft_record
from nanochat.protocol.text_operations import copy_span, replace_literal
from tasks.p0_cases import verify_case
from tasks.sft.behavior_eval import evaluate_cases
from tasks.verifiers import DEFAULT_VERIFIER_REGISTRY


@pytest.mark.parametrize("kind", ["exact_text", "exact_bytes", "span_copy", "poetry_exact"])
def test_strict_verifiers_preserve_unicode_and_whitespace(kind):
    expected = " 中文e\u0301🙂\r\n "
    spec = {"type": kind, "expected": expected, "expected_utf8_hex": expected.encode().hex(),
            "source": f"[{expected}]", "start": 1, "end": len(expected) + 1}
    verifier = DEFAULT_VERIFIER_REGISTRY.build(spec, online_safe_only=True)
    assert verifier.verify("copy", expected).correct
    for changed in (expected.strip(), expected.replace("e\u0301", "é"), expected.replace("\r\n", "\n")):
        assert not verifier.verify("copy", changed).correct
    assert DEFAULT_VERIFIER_REGISTRY.build({"type": "exact", "expected": expected}).verify(
        "copy", expected.strip()
    ).correct


def test_deterministic_text_operations():
    text = "🙂e\u0301 中文"
    assert copy_span(text, 1, 3) == "e\u0301"
    assert replace_literal(text, "中文", "English") == "🙂e\u0301 English"
    with pytest.raises(ValueError):
        copy_span(text, -1, 2)


def test_p0_code_execution_requires_an_actual_runner():
    case = {"id": "copy", "suite": "code_execution", "prompt": "copy",
            "verifier": {"type": "exact", "expected": "pass"}, "score_target": "completion"}
    with pytest.raises(ValueError, match="isolated execution runner"):
        verify_case(case, "pass")
    case.update(suite="instruction_following", score_target="final_answer",
                verifier={"type": "exact_text", "expected": " pass "})
    with pytest.raises(ValueError, match="score_target=completion"):
        verify_case(case, " pass ")


def test_exact_copy_behavior_and_distillation_use_the_raw_completion():
    verifier = {"type": "exact_text", "expected": " e\u0301\n"}
    case = {"id": "copy", "kind": "exact_copy", "prompt": "copy", "answer_verifier": verifier}
    result = evaluate_cases([case], lambda _case, **_: " e\u0301\n")
    assert result["metrics"]["exact_copy_accuracy"] == 1.0
    row = build_distilled_sft_record(
        {"prompt": "copy", "verifier": verifier, "candidates": ["e\u0301", " e\u0301\n"]},
        selector="verifier", require_verifier=True, verify_candidates=True,
    )
    assert row["messages"][-1]["content"] == " e\u0301\n"
