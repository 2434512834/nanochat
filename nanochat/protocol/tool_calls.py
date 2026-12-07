"""Versioned text envelopes for tool calls without new tokenizer tokens."""

import json
import re

from nanochat.fingerprints import strict_json_loads

CALL_PREFIX = "tool_call.v1:"
RESULT_PREFIX = "tool_result.v1:"
_IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,63}")


def _encode(prefix, payload):
    return prefix + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _decode(text, prefix, fields):
    if not text.startswith(prefix) or len(text) > 65536:
        raise ValueError(f"expected a bounded {prefix} envelope")
    try:
        payload = strict_json_loads(text[len(prefix):], source=prefix)
    except RecursionError as exc:
        raise ValueError(f"{prefix} envelope exceeds JSON nesting limit") from exc
    if not isinstance(payload, dict) or set(payload) != fields:
        raise ValueError(f"invalid fields in {prefix} envelope")
    for key in fields & {"id", "name"}:
        if not isinstance(payload[key], str) or not _IDENTIFIER.fullmatch(payload[key]):
            raise ValueError(f"invalid tool {key}")
    return payload


def parse_tool_call(text):
    if not text.startswith(CALL_PREFIX):
        return None
    call = _decode(text, CALL_PREFIX, {"id", "name", "arguments"})
    if not isinstance(call["arguments"], dict):
        raise ValueError("tool arguments must be an object")
    return call


def parse_tool_result(text):
    result = _decode(text, RESULT_PREFIX, {"id", "ok", "result"})
    if not isinstance(result["ok"], bool):
        raise ValueError("tool result ok must be a boolean")
    return result


def render_tool_call(call):
    text = _encode(CALL_PREFIX, call)
    parse_tool_call(text)
    return text


def tool_result_message(call_id, *, ok, result):
    text = _encode(RESULT_PREFIX, {"id": call_id, "ok": ok, "result": result})
    parse_tool_result(text)
    return {"role": "tool", "content": text}
