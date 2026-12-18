"""Parse Engine token provenance and tool outcomes without re-encoding history."""

import codecs
from dataclasses import dataclass
from typing import Literal

from nanochat.reasoning.protocol import ANSWER_MODES, parse_completion


@dataclass(frozen=True)
class ToolEvent:
    call_id: int
    token_index: int
    status: Literal["success", "error", "incomplete", "budget_exceeded"]
    complete: bool
    expression_token_ids: tuple[int, ...]
    result_token_ids: tuple[int, ...] = ()
    reason: str | None = None
    event_type: str = "tool_result"
    tool_name: str = "calculator"


@dataclass(frozen=True)
class ToolCall:
    call_id: int
    tool_name: str
    expression: str
    expression_token_ids: tuple[int, ...]


@dataclass(frozen=True)
class TokenProvenance:
    token_id: int
    source: Literal["model", "tool"]
    terminal: bool


@dataclass(frozen=True)
class AssistantResponse:
    content: str
    completion: str
    tool_calls: tuple[ToolCall, ...]
    tool_results: tuple[ToolEvent, ...]
    finish_reason: str
    raw_token_ids: tuple[int, ...]
    sample_masks: tuple[int, ...]
    terminal_token_id: int | None
    provenance: tuple[TokenProvenance, ...]
    reasoning_content: str | None = None
    content_token_ids: tuple[int, ...] = ()
    visible_content: str = ""
    verification_content: str | None = None
    plan_content: str | None = None
    format_valid: bool = True
    truncated: bool = False
    step_count: int = 0
    reason_code: str | None = None

    @property
    def history_token_ids(self):
        """Original nonterminal IDs; callers add their own assistant boundary."""
        return self.raw_token_ids if self.terminal_token_id is None else self.raw_token_ids[:-1]


class AssistantResponseParser:
    """Accumulate one candidate from Engine steps or serialized batch metadata."""

    def __init__(self, tokenizer, *, enable_tools=True, row=0, stream=False, answer_mode="chat", max_steps=None):
        if answer_mode not in ANSWER_MODES:
            raise ValueError(f"Invalid answer mode: {answer_mode!r}")
        self.tokenizer = tokenizer
        self.enable_tools = enable_tools
        self.row = row
        self.answer_mode = answer_mode
        self.max_steps = max_steps
        # Structured answers are released after uniqueness, format and budgets are known.
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace") if stream and answer_mode == "chat" else None
        self._tool_start = tokenizer.encode_special("<|python_start|>") if enable_tools else None
        self._tool_end = tokenizer.encode_special("<|python_end|>") if enable_tools else None
        self._in_tool = False
        self._tokens = []
        self._masks = []
        self._content_ids = []
        self._provenance = []
        self._tool_results = []
        self._finish_reason = None
        self.response = None

    def feed(self, step):
        """Return newly decoded ordinary answer text for an active step."""
        if not step.active_mask[self.row]:
            return ""
        tool_event = step.tool_events[self.row] if step.tool_events else None
        return self._consume(step.token_ids[self.row], step.token_masks[self.row],
                             step.finish_reason[self.row], tool_event)

    def _consume(self, token_id, mask, finish_reason, tool_event):
        if not self.enable_tools and (mask != 1 or tool_event is not None):
            raise ValueError("unexpected tool provenance with tools disabled")
        if self._finish_reason is not None:
            raise ValueError("received another active token after generation stopped")
        terminal = finish_reason in ("eos", "bos")
        self._tokens.append(token_id)
        self._masks.append(mask)
        self._provenance.append(TokenProvenance(token_id, "model" if mask else "tool", terminal))
        self._finish_reason = finish_reason
        if tool_event is not None:
            self._record_tool_event(tool_event)
        if terminal or not mask:
            return ""
        if token_id == self._tool_start:
            self._in_tool = True
        elif token_id == self._tool_end:
            self._in_tool = False
        elif not self._in_tool:
            self._content_ids.append(token_id)
            if self._decoder is not None:
                return self._decoder.decode(self.tokenizer.decode_single_token_bytes(token_id))
        return ""

    def _record_tool_event(self, event):
        if (not self.enable_tools or event.call_id != len(self._tool_results)
                or event.token_index != len(self._tokens) - 1):
            raise ValueError("tool event does not match the active generation step")
        if event.status == "success":
            frame = [self.tokenizer.encode_special("<|output_start|>"), *event.result_token_ids,
                     self.tokenizer.encode_special("<|output_end|>")]
            if not event.complete or self._tokens[-len(frame):] != frame or any(self._masks[-len(frame):]):
                raise ValueError("tool success is missing a complete Engine-injected result")
        self._tool_results.append(event)

    def close(self):
        """Finalize the response and return any final streaming decoder text."""
        if self.response is not None:
            return ""
        if self._finish_reason not in ("eos", "bos", "length"):
            raise RuntimeError("Generation ended without a terminal reason")
        terminal = self._provenance[-1].terminal
        tool_calls = tuple(ToolCall(
            event.call_id, event.tool_name, self.tokenizer.decode(list(event.expression_token_ids)),
            event.expression_token_ids,
        ) for event in self._tool_results)
        visible_content = self.tokenizer.decode(self._content_ids)
        parsed = parse_completion(visible_content, self.answer_mode, max_steps=self.max_steps)
        invalid_text = self.answer_mode != "chat" and "\ufffd" in visible_content
        complete_reasoning = parsed.format_valid and self._finish_reason == "eos" and not invalid_text
        content = visible_content if self.answer_mode == "chat" else (parsed.content if complete_reasoning else "")
        self.response = AssistantResponse(
            content=content,
            completion=self.tokenizer.decode(self._tokens[:-1] if terminal else self._tokens),
            tool_calls=tool_calls,
            tool_results=tuple(self._tool_results),
            finish_reason=self._finish_reason,
            raw_token_ids=tuple(self._tokens),
            sample_masks=tuple(self._masks),
            terminal_token_id=self._tokens[-1] if terminal else None,
            provenance=tuple(self._provenance),
            content_token_ids=tuple(self._content_ids),
            visible_content=visible_content,
            reasoning_content=parsed.reasoning_content,
            verification_content=parsed.verification_content,
            plan_content=parsed.plan_content,
            format_valid=parsed.format_valid and not invalid_text,
            truncated=self._finish_reason == "length",
            step_count=parsed.step_count,
            reason_code=parsed.reason_code or ("invalid_text" if invalid_text else None),
        )
        return self._decoder.decode(b"", final=True) if self._decoder is not None else ""


def parse_generation_metadata(metadata, tokenizer, *, enable_tools=True, answer_mode="chat", max_steps=None):
    """Reconstruct the same response from Engine.generate_batch metadata."""
    parser = AssistantResponseParser(tokenizer, enable_tools=enable_tools, answer_mode=answer_mode, max_steps=max_steps)
    tokens = metadata["generated_token_ids"]
    masks = metadata["generated_sample_masks"]
    events = {}
    for item in metadata.get("tool_events", ()):
        event = ToolEvent(**(item | {
            "expression_token_ids": tuple(item["expression_token_ids"]),
            "result_token_ids": tuple(item["result_token_ids"]),
        }))
        if event.token_index in events or not 0 <= event.token_index < len(tokens):
            raise ValueError("invalid tool event position in batch metadata")
        events[event.token_index] = event
    for i, (token, mask) in enumerate(zip(tokens, masks, strict=True)):
        reason = metadata["finish_reason"] if i == len(tokens) - 1 else None
        parser._consume(token, mask, reason, events.get(i))
    parser.close()
    return parser.response
