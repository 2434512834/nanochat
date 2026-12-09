"""Opt-in, bounded tool execution for a stateless ChatSession turn."""

import math
import operator
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from nanochat.protocol.tool_calls import parse_tool_call, tool_result_message

_OPERATIONS = {"add": operator.add, "subtract": operator.sub,
               "multiply": operator.mul, "divide": operator.truediv}
_UNITS = {"m": ("length", 1.0), "cm": ("length", 0.01), "km": ("length", 1000.0),
          "g": ("mass", 1.0), "kg": ("mass", 1000.0), "mg": ("mass", 0.001),
          "s": ("time", 1.0), "min": ("time", 60.0), "h": ("time", 3600.0)}


class ToolTurnError(ValueError):
    """A generated tool exchange could not be completed."""


def _finite_number(value):
    if type(value) not in (int, float) or abs(value) > 1e100 or not math.isfinite(value):
        raise ValueError("expected a bounded finite number")
    return value


def calculate(operation, left, right):
    if not isinstance(operation, str) or operation not in _OPERATIONS:
        raise ValueError("unsupported calculator operation")
    return _finite_number(_OPERATIONS[operation](_finite_number(left), _finite_number(right)))


def convert_units(value, source, target):
    if not isinstance(source, str) or not isinstance(target, str):
        raise ValueError("unit names must be strings")
    source_dimension, source_factor = _UNITS[source]
    target_dimension, target_factor = _UNITS[target]
    if source_dimension != target_dimension:
        raise ValueError("units must have the same dimension")
    return _finite_number(_finite_number(value) * source_factor / target_factor)


def current_datetime(timezone, *, reference_time=None):
    if not isinstance(timezone, str) or not timezone or len(timezone) > 64:
        raise ValueError("expected an IANA timezone name")
    try:
        zone = ZoneInfo(timezone)
        current = datetime.now(zone) if reference_time is None else reference_time.astimezone(zone)
        return current.isoformat(timespec="seconds")
    except ZoneInfoNotFoundError as exc:
        raise ValueError("unknown or unavailable timezone") from exc


def builtin_tools(*, reference_time=None):
    if reference_time is not None and reference_time.utcoffset() is None:
        raise ValueError("tool reference time must include a UTC offset")

    def get_datetime(timezone):
        return current_datetime(timezone, reference_time=reference_time)

    return {"calculator": calculate, "convert_units": convert_units, "current_datetime": get_datetime}


def run_tool_turn(session, messages, *, tools=None, max_calls=3, max_tokens=256, **generation):
    """Generate calls and final text using only explicitly registered functions."""
    if type(max_calls) is not int or not 0 <= max_calls <= 16:
        raise ValueError("max_calls must be between zero and sixteen")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    registry = builtin_tools() if tools is None else dict(tools)
    history = list(messages)
    if not history or history[-1].get("role") != "user":
        raise ValueError("a new tool turn must end with a user message")
    used_ids = set()
    for message in history:
        if message.get("role") == "assistant":
            previous = parse_tool_call(message["content"])
            if previous is not None:
                used_ids.add(previous["id"])
    model_context = session.get_model_context_tokens()
    requested_context = generation.get("max_context_tokens")
    context = model_context
    if requested_context is not None and requested_context > 0:
        context = requested_context
    for calls_used in range(max_calls + 1):
        prompt = session.render_messages_for_completion(history)
        budget = max_tokens if context is None else min(max_tokens, context - len(prompt) + 1)
        if budget < 1:
            error_type = ToolTurnError if calls_used else ValueError
            raise error_type("tool turn exceeds the model context budget")
        fit = session.fit_prompt_tokens(prompt, max_context_tokens=requested_context, max_new_tokens=budget)
        response = session.generate_messages_reply(history, prompt_fit=fit, max_tokens=budget, **generation)
        content = response.text.strip()
        try:
            call = parse_tool_call(content)
        except ValueError as exc:
            raise ToolTurnError("model emitted an invalid tool call") from exc
        history.append({"role": "assistant", "content": content})
        if call is None:
            return response, history
        # ChatSession appends a protocol terminator even when generation uses
        # the whole budget without sampling EOS.
        tokens = response.token_ids
        content_tokens = len(tokens) - bool(tokens and tokens[-1] == session.assistant_end)
        if content_tokens > budget:
            raise ToolTurnError("tool call did not complete within the token budget")
        if calls_used == max_calls or call["id"] in used_ids:
            raise ToolTurnError("tool call budget exhausted or call ID repeated")
        used_ids.add(call["id"])
        handler = registry.get(call["name"])
        if handler is None:
            message = tool_result_message(call["id"], ok=False, result="unknown tool")
        else:
            try:
                result = handler(**call["arguments"])
                message = tool_result_message(call["id"], ok=True, result=result)
            except TimeoutError:
                message = tool_result_message(call["id"], ok=False, result="tool timed out")
            except (TypeError, ValueError, KeyError, ArithmeticError):
                message = tool_result_message(call["id"], ok=False, result="invalid tool arguments or result")
        history.append(message)
