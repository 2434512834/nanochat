from types import SimpleNamespace

import pytest

from data.arithmetic_corpus import make_case
from data.reasoning_corpus import teacher_completion
from scripts.reasoning_eval import _arithmetic_metrics, _score_response


def test_no_gold_and_scoring_after_generation(monkeypatch):
    from nanochat.generation_config import GenerationConfig
    from scripts import reasoning_eval as evaluation

    events = []
    cases = [make_case(("addition", a, -5), "A", "test") for a in (8, 9)]

    def render(conversation):
        user, placeholder = conversation["messages"]
        assert user["role"] == "user" and placeholder == {"role": "assistant", "content": ""}
        return [1]

    def generate(prompt, **kwargs):
        assert prompt == [1] and kwargs["pure_llm_mode"] and not kwargs["enable_tools"]
        events.append("generate")
        return iter(())

    tokenizer = SimpleNamespace(encode_special=lambda _: 2, render_for_completion=render)
    engine = SimpleNamespace(generate_steps=generate, model=None, context_policy=SimpleNamespace(
        check_request=lambda *a, **kw: None))
    monkeypatch.setattr(evaluation, "AssistantResponseParser", lambda *a, **kw: SimpleNamespace(
        close=lambda: None, response=SimpleNamespace(history_token_ids=[7])))
    monkeypatch.setattr(evaluation, "_score_response", lambda *a: events.append("score") or {})
    config = GenerationConfig(0, None, 8, pure_llm_mode=True)
    with pytest.raises(ValueError, match="gold history"):
        evaluation.evaluate_cases(cases, engine, tokenizer, config, history_mode="gold")
    evaluation.evaluate_cases(cases, engine, tokenizer, config)
    assert events == ["generate", "generate", "score", "score"]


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
