import json

import pytest

from data.arithmetic_corpus import make_case
from data.reasoning_corpus import teacher_completion
from nanochat.reasoning.verifier import score_completion


@pytest.mark.parametrize("problem,answer", [
    (("addition", 8, 5), "13"), (("addition", -8, -5), "-13"),
    (("addition", 8, -5), "3"), (("subtraction", 8, -3), "11"), (("subtraction", -8, -3), "-5"),
    (("multiplication", 8, -3), "-24"), (("multiplication", -8, -3), "24"),
    (("multiplication", 8, 0), "0"), (("multiplication", 0, 0), "0"),
    (("division", 8, -2), "-4"), (("division", -8, -2), "4"),
])
@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_valid_arithmetic_cases(problem, answer, arm):
    case = make_case(problem, arm, "train")
    grade = score_completion(case, teacher_completion(case))
    assert grade["reason_code"] == "ok"
    assert case["answer"] == answer
    assert grade["final_answer_correct"]
    assert all(grade["arithmetic_step_correct"])
    if arm == "C":
        assert grade["arithmetic_plan_correct"] and grade["arithmetic_verification_correct"]


@pytest.mark.parametrize("divisor", [0, 3])
def test_division_rejects_invalid_or_fractional_divisor(divisor):
    with pytest.raises(ValueError, match="exact integer quotient"):
        make_case(("division", 8, divisor), "C", "train")


@pytest.mark.parametrize("edit,reason", [
    (lambda s: s.replace('"result":8', '"result":9', 1), "wrong_step_result"),
    (lambda s: s.replace('"inputs":["fact:a"]', '"inputs":["step:s2"]', 1), "invalid_step_dependency"),
    (lambda s: s.replace('"id":"s2"', '"id":"s1"'), "invalid_step_dependency"),
    (lambda s: s.replace('"inputs":["fact:a"]', '"inputs":["fact:b"]', 1).replace('"result":8', '"result":5', 1),
     "invalid_step_dependency"),
    (lambda s: s.replace('"strategy":"opposite_signs"', '"strategy":"two_positive"'), "missing_or_wrong_plan"),
    (lambda s: "\n".join(line for line in s.splitlines() if "【校验】" not in line and '"method"' not in line),
     "missing_or_wrong_verification"),
    (lambda s: s.replace('"method":"subtract_right"', '"method":"reconstruct_dividend"'), "missing_or_wrong_verification"),
    (lambda s: s.rsplit("\n", 1)[0] + "\n1", "wrong_final_answer"),
])
def test_each_failure_is_separate(edit, reason):
    case = make_case(("addition", 8, -5), "C", "train")
    grade = score_completion(case, edit(teacher_completion(case)))
    assert grade["reason_code"] == reason
    if reason == "wrong_final_answer":
        assert grade["process_status"] == "correct" and not grade["final_answer_correct"]
    else:
        assert grade["final_answer_correct"]


def test_rejects_shortcut_and_appendage():
    case = make_case(("addition", 8, -5), "B", "train")
    shortcut = json.dumps({"id": "s1", "op": "add", "inputs": ["fact:a", "fact:b"], "result": 3})
    assert not score_completion(case, f"【推导】\n{shortcut}\n【答案】\n3")["arithmetic_dependency_correct"]
    full = teacher_completion(case).replace("【答案】", shortcut.replace('"s1"', '"s8"') + "\n【答案】")
    assert score_completion(case, full)["reason_code"] == "unexpected_extra_steps"
