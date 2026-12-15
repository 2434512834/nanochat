import json
from dataclasses import asdict

import pytest

from nanochat.assistant_response import AssistantResponseParser, ToolEvent, parse_generation_metadata
from nanochat.engine import GenerationStep


class ByteTokenizer:
    controls = {"<|python_start|>": 256, "<|python_end|>": 257, "<|output_start|>": 258, "<|output_end|>": 259}

    def encode_special(self, name):
        return self.controls[name]

    def decode_single_token_bytes(self, token_id):
        if token_id < 256:
            return bytes([token_id])
        return next(key.encode("ascii") for key, value in self.controls.items() if value == token_id)

    def decode(self, ids):
        return b"".join(self.decode_single_token_bytes(token) for token in ids).decode("utf-8", errors="replace")


def _step(index, token, mask, reason=None, event=None):
    return GenerationStep([token], [mask], [True], [reason is None], [reason], [index + 1],
                          (event,) if event is not None else ())


def test_streaming_batches_keep_unicode_raw_history_and_provenance():
    tokenizer = ByteTokenizer()
    answer = "A测👩\u200d💻"
    tokens = [*answer.encode(), 256, 49, 257, 258, 49, 259, 66, 0xe4, 260]
    masks = [1] * (len(tokens) - 9) + [1, 1, 1, 0, 0, 0, 1, 1, 1]
    result_index = len(tokens) - 4
    event = ToolEvent(0, result_index, "success", True, (49,), (49,))
    parser = AssistantResponseParser(tokenizer, stream=True)
    chunks = [parser.feed(_step(index, token, mask, "eos" if index == len(tokens) - 1 else None,
                               event if index == result_index else None))
              for index, (token, mask) in enumerate(zip(tokens, masks, strict=True))]
    chunks.append(parser.close())
    response = parser.response
    assert "".join(chunks) == response.content == answer + "B\ufffd"
    assert response.content_token_ids == (*answer.encode(), 66, 0xe4)
    assert response.completion == answer + "<|python_start|>1<|python_end|><|output_start|>1<|output_end|>B\ufffd"
    assert response.raw_token_ids == tuple(tokens)
    assert response.history_token_ids == tuple(tokens[:-1])
    assert response.sample_masks == tuple(masks)
    assert response.terminal_token_id == 260
    assert response.provenance[result_index].source == "tool"
    assert response.provenance[-1].terminal
    assert response.reasoning_content is None
    assert response.tool_calls[0].expression == "1"
    metadata = json.loads(json.dumps({"finish_reason": "eos", "generated_token_ids": tokens,
                                      "generated_sample_masks": masks, "tool_events": [asdict(event)]}))
    assert parse_generation_metadata(metadata, tokenizer) == response


def test_parser_rejects_success_claims_for_model_sampled_or_partial_output():
    tokenizer = ByteTokenizer()
    for tokens, masks in [([258, 49, 259], [1, 1, 1]), ([258, 49], [0, 0])]:
        with pytest.raises(ValueError, match="complete Engine-injected result"):
            parse_generation_metadata({
                "finish_reason": "length", "generated_token_ids": tokens, "generated_sample_masks": masks,
                "tool_events": [asdict(ToolEvent(0, len(tokens) - 1, "success", True, (49,), (49,)))],
            }, tokenizer)
