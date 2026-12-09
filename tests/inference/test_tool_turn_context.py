from types import SimpleNamespace

import pytest

from chat.chat import ChatSession
from chat.tool_runtime import ToolTurnError, run_tool_turn
from nanochat.protocol.tool_calls import parse_tool_result, render_tool_call


class ToolTokenizer:
    def get_eos_token_id(self):
        return 0

    def get_stop_token_ids(self):
        return [0]

    def render_for_completion(self, conversation, **_kwargs):
        return [1] * (self.followup_prompt if len(conversation["messages"]) > 2 else 4)

    def decode_single_token_bytes(self, token):
        return self.output[token].encode("utf-8")


@pytest.mark.parametrize("followup_prompt", [28, 33])
@pytest.mark.parametrize("exhausts_first_budget", [False, True])
def test_tool_turn_rebudgets_each_prompt_and_accepts_a_call_at_the_limit(
    followup_prompt, exhausts_first_budget,
):
    tokenizer = ToolTokenizer()
    tokenizer.followup_prompt = followup_prompt
    call = render_tool_call({"id": "sum", "name": "add", "arguments": {"a": 1, "b": 2}})
    tokenizer.output = {2: call, 3: "", 4: "3"}
    budgets = []

    def generate(prompt, *, max_tokens, **_kwargs):
        assert len(prompt) + max_tokens - 1 <= 32
        budgets.append(max_tokens)
        if len(budgets) > 1:
            tokens = [4, 0]
        elif exhausts_first_budget:
            tokens = [2] + [3] * (max_tokens - 1)
        else:
            tokens = [2, 0]
        for token in tokens:
            yield [token], [1]

    engine = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(sequence_len=32)),
                             generate=generate)
    session = ChatSession(engine, tokenizer)
    messages = [{"role": "user", "content": "Add one and two."}]
    tools = {"add": lambda a, b: a + b}
    if followup_prompt > 32:
        with pytest.raises(ToolTurnError, match="context budget"):
            run_tool_turn(session, messages, tools=tools, max_tokens=29)
        assert budgets == [29]
    else:
        reply, transcript = run_tool_turn(session, messages, tools=tools, max_tokens=29)
        assert budgets == [29, 5]
        assert reply.text == "3"
        assert parse_tool_result(transcript[2]["content"])["result"] == 3
