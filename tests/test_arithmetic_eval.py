from types import SimpleNamespace

import pytest

from data.arithmetic_corpus import make_case
from data.reasoning_corpus import teacher_completion
from scripts.reasoning_eval import _arithmetic_metrics, _score_response


def response(text, finish="eos"):
    return SimpleNamespace(visible_content=text, content=text, finish_reason=finish,
                           raw_token_ids=[], content_token_ids=[], sample_masks=[],
                           format_valid=True, tool_results=[], reason_code=None,
                           truncated=finish != "eos", step_count=3)


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_strict_shell_distinguishes_answer_content_from_termination(arm):
    case = make_case(("addition", 8, -5), arm, "test")
    text = teacher_completion(case)
    assert _score_response(case, response(text))["complete_success"]
    stopped = _score_response(case, response(text, "length"))
    assert stopped["arithmetic_answer_content_correct"]
    assert not stopped["complete_success"] and not stopped["final_answer_correct"]


def test_required_steps_remain_in_denominator_on_empty_generation():
    case = make_case(("addition", 8, -5), "C", "test")
    item = _score_response(case, response("", "length"))
    metrics = _arithmetic_metrics([item | {"arithmetic_arm": "C", "output_mode": "steps", "group_id": "a"}])
    assert metrics["required_steps"] == 3 and metrics["step_accuracy"] == 0
    assert metrics["plan_accuracy"] == 0 and metrics["verification_accuracy"] == 0
