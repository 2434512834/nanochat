"""
Local JSON, JSONL, and Parquet supervised fine-tuning datasets.

This adapter keeps nanochat's internal SFT contract simple: every row becomes
{"messages": [{"role": "user", "content": ...}, {"role": "assistant", ...}]}.
It accepts common local JSON formats such as messages, ShareGPT exports,
prompt/completion rows, and common Chinese field/role names.
"""

import os
from pathlib import Path

from data.parquet_records import iter_records as iter_parquet_records
from nanochat.fingerprints import strict_json_loads
from nanochat.text import (
    TEXT_PROFILE_PROSE as TEXT_PROFILE_PROSE,
)
from nanochat.text import (
    normalize_text_content as normalize_text_content,
)
from nanochat.text import (
    DEFAULT_SFT_TEXT_PROFILE,
    validate_text_characters,
    validate_text_profile,
)
from tasks.common import Task

ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "prompter": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
    "system": "system",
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
SFT_OPTION_FIELDS = {"truncation", "allow_undeclared_tools", "source"}
INPUT_KEYS = ("input", "输入", "上下文", "context")
INSTRUCTION_KEYS = ("instruction", "指令", "任务")
PROMPT_KEYS = ("prompt", "question", "query", "问题", "提问", "问")
OUTPUT_KEYS = ("completion", "response", "output", "answer", "答案", "回答", "回复", "输出")


class LocalSFT(Task):
    def __init__(
        self, path, fmt="auto", start=0, stop=None, step=1, text_profile=DEFAULT_SFT_TEXT_PROFILE
    ):
        super().__init__(start=start, stop=stop, step=step)
        self.path = path
        self.fmt = fmt
        self.text_profile = validate_text_profile(text_profile)
        self.rows = [
            normalize_record(
                row,
                fmt=fmt,
                source=source,
                text_profile=self.text_profile,
            )
            for source, row in iter_records(path)
        ]
        if not self.rows:
            raise ValueError(f"No valid SFT conversations found in {path}")

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        return self.rows[index]

    def evaluate(self, problem, completion):
        raise NotImplementedError(
            "LocalSFT is a training/eval-data adapter, not a scored benchmark"
        )


def load_records(path):
    return [row for _, row in iter_records(path)]


def iter_records(path, *, exclude_path=None):
    path = os.fspath(path)
    if exclude_path is not None and Path(path).resolve() == exclude_path:
        return
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith((".json", ".jsonl", ".parquet")):
                yield from iter_records(os.path.join(path, name), exclude_path=exclude_path)
        return
    if path.endswith(".parquet"):
        yield from iter_parquet_records(path, stage="sft", source=path)
        return
    if path.endswith(".jsonl"):
        with open(path, "rb") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if line:
                    source = f"{path}:{line_number}"
                    yield source, strict_json_loads(line, source=source)
        return
    if path.endswith(".json"):
        with open(path, "rb") as f:
            obj = strict_json_loads(f.read(), source=path)
        if isinstance(obj, list):
            yield from ((f"{path}:{i}", row) for i, row in enumerate(obj, start=1))
            return
        if isinstance(obj, dict):
            for key in ("data", "train", "examples", "rows"):
                if isinstance(obj.get(key), list):
                    yield from ((f"{path}:{i}", row) for i, row in enumerate(obj[key], start=1))
                    return
            if has_any_key(obj, MESSAGE_LIST_KEYS) or has_any_key(obj, OUTPUT_KEYS):
                yield f"{path}:1", obj
                return
        raise ValueError(
            f"JSON file must contain an SFT record, list, or data/train/examples/rows: {path}"
        )
    raise ValueError(
        f"Unsupported local SFT file type: {path}. Expected .json, .jsonl, .parquet, or a directory"
    )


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
    if truncation not in {"truncate", "error"}:
        raise ValueError(f"{source}: sft_options.truncation must be 'truncate' or 'error'")
    normalized = {"truncation": truncation}
    allow_undeclared_tools = options.get("allow_undeclared_tools", False)
    if not isinstance(allow_undeclared_tools, bool):
        raise ValueError(f"{source}: sft_options.allow_undeclared_tools must be a boolean")
    if allow_undeclared_tools:
        normalized["allow_undeclared_tools"] = True
    if "source" in options:
        if not isinstance(options["source"], str) or not options["source"].strip():
            raise ValueError(f"{source}: sft_options.source must be non-empty text")
        normalized["source"] = options["source"].strip()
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
    validate_text_characters(text.removeprefix("\ufeff").replace("\r", "\n"), source=source)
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
        normalized_message = {
            "role": role,
            "content": _normalize_sft_text(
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
    prompt = first_present(record, PROMPT_KEYS)
    instruction = first_present(record, INSTRUCTION_KEYS)
    optional_input = first_present(record, INPUT_KEYS)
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
        prompt = first_present(record, INPUT_KEYS)
    completion = first_present(record, OUTPUT_KEYS)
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
