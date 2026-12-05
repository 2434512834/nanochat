from types import SimpleNamespace

import pytest

from tasks import chat_eval


@pytest.mark.parametrize("mode", ["direct", "thinking"])
def test_generative_response_mode(monkeypatch, mode):
    monkeypatch.setattr(chat_eval, "get_dist_info", lambda: (False, 0, 0, 1))
    prompt = [100]
    judged = []

    def render(conversation, *, assistant_prefill_mode="direct"):
        assert assistant_prefill_mode == mode
        return prompt

    def evaluate(conversation, answer):
        judged.append(answer)
        return answer == "42"

    def generate(tokens, **kwargs):
        assert tokens == prompt
        if mode == "direct":
            return [prompt + [42]], None
        return [
            prompt + [42],              # The correct value occurs in unclosed reasoning.
            prompt + [42, 99],          # Closed reasoning with no answer.
            prompt + [42, 99, 7],       # Correct reasoning value, wrong final answer.
            prompt + [99, 42],          # Empty reasoning, correct final answer.
        ], None

    class Task:
        eval_type = "generative"

        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert index == 0
            return {"messages": []}

        def evaluate(self, conversation, answer):
            return evaluate(conversation, answer)

    tokenizer = SimpleNamespace(
        render_for_completion=render,
        encode_special={"</think>": 99}.__getitem__,
        decode=lambda tokens: " ".join(map(str, tokens)),
    )
    stats = {}
    passed, total = chat_eval.run_generative_eval(
        Task(),
        tokenizer,
        SimpleNamespace(get_device=lambda: "cpu"),
        SimpleNamespace(generate_batch=generate),
        num_samples=1 if mode == "direct" else 4,
        max_new_tokens=16,
        temperature=0.0,
        top_k=50,
        top_p=1.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        response_mode=mode,
        thinking_stats=stats,
    )
    assert (passed, total) == (1, 1)
    if mode == "direct":
        assert judged == ["42"]
        assert stats == {}
    else:
        assert judged == ["7", "42"]
        assert stats == {
            "samples": 4,
            "closed": 3,
            "nonempty_reasoning": 2,
            "closed_without_answer": 1,
            "closed_rate": 0.75,
            "nonempty_reasoning_rate": 0.5,
            "closed_without_answer_rate": 0.25,
        }
