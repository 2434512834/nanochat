"""Normalize and validate SFT examples independently of their storage format."""

from nanochat.protocol.chatml import ChatProtocolMixin
from nanochat.protocol.tool_calls import parse_tool_call, parse_tool_result
from nanochat.data_quality.text_cleaning import (
    DEFAULT_SFT_TEXT_PROFILE,
    normalize_text_content,
    validate_text_characters,
    validate_text_profile,
)

ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "prompter": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
    "system": "system",
    "tool": "tool",
    "developer": "developer",
    "用户": "user",
    "人类": "user",
    "提问者": "user",
    "提问": "user",
    "问题": "user",
    "助手": "assistant",
    "助理": "assistant",
    "机器人": "assistant",
    "模型": "assistant",
    "回答": "assistant",
    "回复": "assistant",
    "系统": "system",
    "开发者": "developer",
}

INSTRUCTION_ROLES = {"system", "developer"}
MESSAGE_LIST_KEYS = ("messages", "conversations", "conversation", "对话", "会话", "消息")
ROLE_KEYS = ("role", "from", "speaker", "角色", "身份")
CONTENT_KEYS = ("content", "value", "text", "内容", "文本", "消息")
REASONING_CONTENT_KEY = "reasoning_content"
MESSAGE_ALIASES = set(ROLE_KEYS + CONTENT_KEYS)
COT_PROMPT_MODES = {"zero_shot", "few_shot"}
COT_OUTPUT_FORMATS = {"freeform", "structured"}
SFT_OPTION_FIELDS = {"truncation", "source", "problem_id", "cot_prompt_mode", "cot_output_format"}
INPUT_KEYS = ("input", "输入", "上下文", "context")
INSTRUCTION_KEYS = ("instruction", "指令", "任务")
PROMPT_KEYS = ("prompt", "question", "query", "问题", "提问", "问")
OUTPUT_KEYS = ("completion", "response", "output", "answer", "答案", "回答", "回复", "输出")


def normalize_record(
    record, fmt="auto", source="<record>", text_profile=DEFAULT_SFT_TEXT_PROFILE,
    *, trim_unanswered_user=False,
):
    if not isinstance(record, dict):
        raise ValueError(f"{source}: expected object, got {type(record).__name__}")
    text_profile = validate_text_profile(text_profile)

    if fmt == "auto":
        try:
            fmt = detect_format(record)
        except ValueError as exc:
            raise ValueError(f"{source}: {exc}") from exc

    if fmt in {"messages", "sharegpt"}:
        messages = normalize_messages(
            _unambiguous_value(record, MESSAGE_LIST_KEYS, source=source, field="message list"),
            source=source,
            text_profile=text_profile,
        )
    elif fmt == "prompt_completion":
        messages = normalize_prompt_completion(record, source=source, text_profile=text_profile)
    else:
        raise ValueError(f"{source}: unknown local SFT format {fmt!r}")

    for index, message in enumerate(messages):
        if not message["content"].strip():
            raise ValueError(f"{source}: message {index} has empty content")
    if trim_unanswered_user and messages and messages[-1]["role"] == "user":
        messages = messages[:-1]
    validate_turns(messages, source=source)
    normalized: dict[str, object] = {"messages": messages}
    if "sft_options" in record:
        normalized["sft_options"] = normalize_sft_options(record["sft_options"], source=source)
    return normalized


def normalize_sft_options(options, source="<record>"):
    if not isinstance(options, dict):
        raise ValueError(f"{source}: sft_options must be an object")
    unsupported = sorted(options.keys() - SFT_OPTION_FIELDS)
    if unsupported:
        raise ValueError(f"{source}: unsupported sft_options fields: {', '.join(unsupported)}")
    truncation = options.get("truncation", "truncate")
    if not isinstance(truncation, str) or truncation not in {"truncate", "error"}:
        raise ValueError(f"{source}: sft_options.truncation must be 'truncate' or 'error'")
    normalized = {"truncation": truncation}
    for name in ("source", "problem_id"):
        if name in options:
            value = options[name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{source}: sft_options.{name} must be non-empty text")
            normalized[name] = value.strip()
    for name, choices in (("cot_prompt_mode", COT_PROMPT_MODES), ("cot_output_format", COT_OUTPUT_FORMATS)):
        if name in options:
            value = options[name]
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{source}: sft_options.{name} must be one of {sorted(choices)}")
            normalized[name] = value
    return normalized


def detect_format(record):
    if has_any_key(record, MESSAGE_LIST_KEYS):
        return "messages"
    if (
        has_any_key(record, PROMPT_KEYS)
        or has_any_key(record, INPUT_KEYS)
        or has_any_key(record, INSTRUCTION_KEYS)
    ) and has_any_key(record, OUTPUT_KEYS):
        return "prompt_completion"
    raise ValueError(f"Could not auto-detect SFT record format. Keys: {sorted(record)}")


def has_any_key(record, keys):
    return first_key(record, keys) is not None


def first_key(record, keys):
    for key in keys:
        if key in record:
            return key
    lowered = {str(key).lower(): key for key in record}
    for key in keys:
        found = lowered.get(str(key).lower())
        if found is not None:
            return found
    return None


def first_present(record, keys, default=None):
    key = first_key(record, keys)
    if key is None:
        return default
    return record[key]


def _unambiguous_value(record, keys, *, source, field):
    value = first_present(record, keys)
    for key, alias_value in record.items():
        if isinstance(key, str) and key.lower() in keys and alias_value != value:
            raise ValueError(f"{source}: conflicting aliases for {field}")
    return value


def normalize_role(raw_role):
    if raw_role is None:
        return None
    return ROLE_ALIASES.get(str(raw_role).strip().lower())


def _normalize_sft_text(text, *, source, profile):
    validate_text_characters(text, source=source, allow_initial_bom=True)
    return normalize_text_content(text, profile=profile)


def normalize_messages(raw_messages, source="<record>", text_profile=DEFAULT_SFT_TEXT_PROFILE):
    text_profile = validate_text_profile(text_profile)
    if not isinstance(raw_messages, list):
        raise ValueError(f"{source}: messages/conversations must be a list")
    messages = []
    for i, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            raise ValueError(f"{source}: message {i} must be an object")
        unsupported = sorted(
            key for key in message
            if key != REASONING_CONTENT_KEY and key.lower() not in MESSAGE_ALIASES
        )
        if unsupported:
            raise ValueError(f"{source}: unsupported fields at message {i}: {', '.join(unsupported)}")
        message_source = f"{source}: message {i}"
        raw_role = _unambiguous_value(message, ROLE_KEYS, source=message_source, field="role")
        raw_content = _unambiguous_value(message, CONTENT_KEYS, source=message_source, field="content")
        role = normalize_role(raw_role)
        if role is None:
            raise ValueError(f"{source}: unknown role {raw_role!r} at message {i}")
        if raw_content is None:
            raise ValueError(f"{source}: missing content/value at message {i}")
        if not isinstance(raw_content, str):
            raise ValueError(f"{source}: message content must be a string at message {i}")
        is_tool_envelope = (
            role == "tool" and parse_tool_result(raw_content) is not None
        ) or (role == "assistant" and parse_tool_call(raw_content) is not None)
        normalized_message = {
            "role": role,
            "content": raw_content if is_tool_envelope else _normalize_sft_text(
                raw_content, source=f"{source}: message {i}", profile=text_profile
            ),
        }
        if REASONING_CONTENT_KEY in message:
            if role != "assistant":
                raise ValueError(
                    f"{source}: only assistant messages may contain "
                    f"{REASONING_CONTENT_KEY} at message {i}"
                )
            raw_reasoning_content = message[REASONING_CONTENT_KEY]
            if not isinstance(raw_reasoning_content, str):
                raise ValueError(
                    f"{source}: {REASONING_CONTENT_KEY} must be a string at message {i}"
                )
            normalized_message[REASONING_CONTENT_KEY] = _normalize_sft_text(
                raw_reasoning_content,
                source=f"{source}: message {i} reasoning_content",
                profile=text_profile,
            )
        messages.append(normalized_message)
    # project exposes one leading system channel. Preserve the ordered semantics
    # of common system/developer exports by folding their leading instruction
    # block into that channel; later instruction messages remain visible so
    # validate_turns/validate_prompt_messages can reject them.
    instruction_count = 0
    while (
        instruction_count < len(messages)
        and messages[instruction_count]["role"] in INSTRUCTION_ROLES
    ):
        instruction_count += 1
    if instruction_count:
        instruction_text = "\n\n".join(
            message["content"]
            for message in messages[:instruction_count]
            if message["content"].strip()
        )
        messages = (
            [{"role": "system", "content": instruction_text}] if instruction_text else []
        ) + messages[instruction_count:]
    return messages


def normalize_prompt_completion(record, source="<record>", text_profile=DEFAULT_SFT_TEXT_PROFILE):
    text_profile = validate_text_profile(text_profile)
    prompt = _unambiguous_value(record, PROMPT_KEYS, source=source, field="prompt")
    instruction = _unambiguous_value(record, INSTRUCTION_KEYS, source=source, field="instruction")
    optional_input = _unambiguous_value(record, INPUT_KEYS, source=source, field="input")
    body = ""
    if prompt is None and instruction is not None:
        if not isinstance(instruction, str):
            raise ValueError(f"{source}: Alpaca instruction must be a string")
        if optional_input is not None and not isinstance(optional_input, str):
            raise ValueError(f"{source}: Alpaca input must be a string when present")
        prompt = instruction
        if optional_input:
            body = _normalize_sft_text(optional_input, source=f"{source}: input", profile=text_profile)
    elif prompt is None:
        prompt = optional_input
    completion = _unambiguous_value(record, OUTPUT_KEYS, source=source, field="completion")
    if not isinstance(prompt, str):
        raise ValueError(f"{source}: prompt_completion record needs string prompt/question/input")
    if not isinstance(completion, str):
        raise ValueError(
            f"{source}: prompt_completion record needs string completion/response/output"
        )
    prompt = _normalize_sft_text(prompt, source=f"{source}: prompt", profile=text_profile)
    if body.strip():
        prompt = f"{prompt}\n\n{body}" if prompt.strip() else body
    completion = _normalize_sft_text(completion, source=f"{source}: completion", profile=text_profile)
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}]


def drop_empty_messages(messages):
    return [message for message in messages if message["content"].strip()]


def validate_turns(messages, source="<record>"):
    if any(
        message["role"] == "tool"
        or (message["role"] == "assistant" and parse_tool_call(message["content"]) is not None)
        for message in messages
    ):
        ChatProtocolMixin._validate_chat_message_sequence(messages)
        if messages[-1]["role"] != "assistant" or parse_tool_call(messages[-1]["content"]):
            raise ValueError(f"{source}: tool conversations must end with an assistant answer")
        return

    first_turn_index = 0
    while (
        first_turn_index < len(messages) and messages[first_turn_index]["role"] in INSTRUCTION_ROLES
    ):
        first_turn_index += 1

    turn_messages = messages[first_turn_index:]
    if len(turn_messages) < 2:
        raise ValueError(f"{source}: conversation must contain at least user+assistant")
    if len(turn_messages) % 2 != 0:
        raise ValueError(f"{source}: conversation must end with an assistant message")
    for i, message in enumerate(turn_messages):
        expected = "user" if i % 2 == 0 else "assistant"
        if message["role"] in INSTRUCTION_ROLES:
            raise ValueError(
                f"{source}: instruction messages are only supported before the first user message"
            )
        if message["role"] != expected:
            message_index = first_turn_index + i
            raise ValueError(
                f"{source}: message {message_index} has role {message['role']!r}, expected {expected!r}"
            )
