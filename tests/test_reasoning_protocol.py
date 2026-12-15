"""Reasoning rendering, visible parsing and honest generation accounting."""

from types import SimpleNamespace

import pytest

from nanochat.assistant_response import AssistantResponseParser
from nanochat.engine import GenerationStep
from nanochat.generation_config import GenerationConfig
from nanochat.reasoning.protocol import REGION_IDS, condition_prompt, parse_completion
from nanochat.tokenizer import RustBPETokenizer


@pytest.fixture
def tokenizer():
    return RustBPETokenizer.train_from_iterator(["结论🧮：50元。\n【推导】先核验。\n" * 30], 275)


def _messages(parts):
    return {"messages": [{"role": "user", "content": "计算🧮"}, {"role": "assistant", "content": parts}]}


def test_render_labels_body_format_end_and_tool_provenance(tokenizer):
    parts = [{"type": "plan", "text": "先求50元。"}, {"type": "reasoning", "text": "得到50元。"},
             {"type": "python", "text": "100/2"}, {"type": "python_output", "text": "50"},
             {"type": "verification", "text": "50元。🧮"}, {"type": "final", "text": "50元。"}]
    case = _messages(parts)
    ids, mask, regions = tokenizer.render_supervised_conversation(case)
    rendered = tokenizer.decode(ids)
    assert rendered.endswith("\n【答案】\n50元。<|assistant_end|>")
    assert len(ids) == len(mask) == len(regions)
    assert mask == [int(region != REGION_IDS["ignore"]) for region in regions]
    text_by_region = {region: tokenizer.decode([token for token, value in zip(ids, regions) if value == code])
                      for region, code in REGION_IDS.items()}
    assert text_by_region["format"] == "【拆解】\n\n【推导】\n\n【校验】\n\n【答案】\n"
    assert text_by_region["reasoning"] == "得到50元。"
    assert text_by_region["verification"] == "50元。🧮"
    assert text_by_region["answer"] == "50元。"
    assert text_by_region["tool_call"] == "<|python_start|>100/2<|python_end|>"
    assert "<|output_start|>50<|output_end|>" in text_by_region["ignore"]
    assert text_by_region["end"] == "<|assistant_end|>"
    assert tokenizer.render_complete_supervised_prefix(case, len(ids), ids[-1]) == (ids, mask, regions, 0)
    assert tokenizer.render_complete_supervised_prefix(case, len(ids) - 1, ids[-1]) is None
    direct = _messages([{"type": "final", "text": "50元。"}])
    assert tokenizer.decode(tokenizer.render_supervised_conversation(direct)[0]).endswith("50元。<|assistant_end|>")
    assert "【答案】" not in tokenizer.decode(tokenizer.render_supervised_conversation(direct)[0])
    assert tokenizer.decode(tokenizer.render_for_completion(case)).endswith("计算🧮<|user_end|><|assistant_start|>")


def _generation(tokenizer, text, reason):
    tokens = tokenizer.encode(text)
    if reason == "eos":
        tokens.append(tokenizer.encode_special("<|assistant_end|>"))
    for index, token in enumerate(tokens):
        last = index == len(tokens) - 1
        yield GenerationStep([token], [1], [True], [not last], [reason if last else None], [index + 1])


def test_structured_parser_buffers_and_retains_tokens_without_accepting_truncation(tokenizer):
    text = "【推导】\n求50元🧮。\n【答案】\n50元。"
    assert parse_completion(text, "steps").content == "50元。"
    assert not parse_completion(text + "\n【答案】\n51元。", "steps").format_valid
    assert not parse_completion(text, "direct").format_valid
    assert parse_completion(text.replace("求50元", "a\nb"), "steps", max_steps=1).reason_code == "step_limit"
    parser = AssistantResponseParser(tokenizer, stream=True, answer_mode="steps", enable_tools=False)
    assert set(parser.feed(step) for step in _generation(tokenizer, text, "eos")) == {""}
    assert parser.close() == ""
    assert parser.response.content == "50元。" and parser.response.reasoning_content == "求50元🧮。"
    assert parser.response.history_token_ids == tuple(tokenizer.encode(text))
    truncated = AssistantResponseParser(tokenizer, answer_mode="steps", enable_tools=False)
    for step in _generation(tokenizer, text, "length"):
        truncated.feed(step)
    truncated.close()
    assert truncated.response.truncated and truncated.response.content == ""
    assert truncated.response.raw_token_ids == tuple(tokenizer.encode(text))


def test_eval_uses_exact_generated_history_and_keeps_failed_turns(tokenizer):
    from scripts.reasoning_eval import evaluate_cases, summarize

    prompts = []

    class FakeEngine:
        model = None
        context_policy = SimpleNamespace(check_request=lambda *a, **kw: None)

        def generate_steps(self, prompt, **kwargs):
            prompts.append(prompt)
            answer = "正确" if len(prompts) == 1 else "仍正确"
            yield from _generation(tokenizer, answer, "eos" if len(prompts) == 1 else "length")

    base = {"output_mode": "chat", "group_id": "g", "task": "ordinary", "slice": "fresh", "episode_id": "e"}
    first = {**base, "sample_id": "1", "turn_index": 0, "answer": "正确",
             "messages": _messages("参考")["messages"]}
    second_messages = [*first["messages"], *_messages("另一参考")["messages"]]
    second = {**base, "sample_id": "2", "turn_index": 1, "answer": "仍正确", "messages": second_messages}
    report = summarize(evaluate_cases([first, second], FakeEngine(), tokenizer, GenerationConfig(0, None, 32)))
    expected_history = [*prompts[0], *tokenizer.encode("正确"), tokenizer.encode_special("<|assistant_end|>")]
    assert prompts[1][:len(expected_history)] == expected_history
    assert report["summary"]["total"] == 2 and report["summary"]["complete_success_rate"] == .5
    assert report["items"][1]["truncated"] and not report["items"][1]["final_answer_correct"]
    assert condition_prompt("原文", "direct").startswith("原文\n\n")
