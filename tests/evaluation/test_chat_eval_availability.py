import pytest

from scripts.evaluation.chat_eval import (
    CHATCORE_TASKS,
    CHAT_TASKS,
    UNIVERSITY_GATE_TASKS,
    resolve_task_plan,
)


def test_unavailable_code_tasks_are_not_selected_implicitly():
    tasks, limits = resolve_task_plan(
        None,
        eval_profile="development",
        include_chinese_gate=True,
        include_university_gate=True,
        max_problems=None,
        chinese_smoke_problems=32,
    )
    assert "HumanEval" not in tasks and "MBPP" not in tasks
    assert set(tasks) == set(limits)
    assert set(tasks) <= set(CHAT_TASKS)
    assert not set(CHATCORE_TASKS) <= set(tasks)
    assert not set(UNIVERSITY_GATE_TASKS) <= set(tasks)


@pytest.mark.parametrize("task", ["HumanEval", "MBPP"])
def test_explicit_unavailable_task_is_not_silently_dropped(task):
    tasks, _ = resolve_task_plan(
        task,
        eval_profile="release",
        include_chinese_gate=True,
        include_university_gate=True,
        max_problems=None,
        chinese_smoke_problems=32,
    )
    assert tasks == [task]
    assert task not in CHAT_TASKS
