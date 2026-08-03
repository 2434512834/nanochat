"""
Local JSON/JSONL supervised fine-tuning datasets.

This adapter keeps nanochat's internal SFT contract simple: every row becomes
{"messages": [{"role": "user", "content": ...}, {"role": "assistant", ...}]}.
It accepts common local JSON formats such as messages, ShareGPT exports,
prompt/completion rows, and common Chinese field/role names.
"""

import os

from nanochat.fingerprints import strict_json_loads
from nanochat.text import (
    TEXT_PROFILE_PROSE as TEXT_PROFILE_PROSE,
)
from nanochat.text import (
    normalize_text_content as normalize_text_content,
)
from nanochat.text import (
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
INPUT_KEYS = ("input", "输入", "上下文", "context")
INSTRUCTION_KEYS = ("instruction", "指令", "任务")
PROMPT_KEYS = ("prompt", "question", "query", "问题", "提问", "问")
OUTPUT_KEYS = ("completion", "response", "output", "answer", "答案", "回答", "回复", "输出")


class LocalSFT(Task):
    def __init__(
        self, path, fmt="auto", start=0, stop=None, step=1, text_profile=TEXT_PROFILE_PROSE
    ):
        super().__init__(start=start, stop=stop, step=step)
        self.path = path
        self.fmt = fmt
        self.text_profile = validate_text_profile(text_profile)
        self.rows = [
            normalize_record(
                row,
                fmt=fmt,
                source=f"{path}:{i + 1}",
                text_profile=self.text_profile,
            )
            for i, row in enumerate(load_records(path))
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
    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if os.path.isdir(path):
        records = []
        for name in sorted(os.listdir(path)):
            if name.endswith((".json", ".jsonl")):
                records.extend(load_records(os.path.join(path, name)))
        return records
    if path.endswith(".jsonl"):
        records = []
        with open(path, "rb") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if line:
                    records.append(strict_json_loads(line, source=f"{path}:{line_number}"))
        return records
    if path.endswith(".json"):
        with open(path, "rb") as f:
            obj = strict_json_loads(f.read(), source=path)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            for key in ("data", "train", "examples", "rows"):
                if isinstance(obj.get(key), list):
                    return obj[key]
        raise ValueError(
            f"JSON file must contain a list or a dict with data/train/examples/rows: {path}"
        )
    raise ValueError(
        f"Unsupported local SFT file type: {path}. Expected .json, .jsonl, or a directory"
    )


def normalize_record(record, fmt="auto", source="<record>", text_profile=TEXT_PROFILE_PROSE):
    if not isinstance(record, dict):
        raise ValueError(f"{source}: expected object, got {type(record).__name__}")
    text_profile = validate_text_profile(text_profile)

    if fmt == "auto":
        fmt = detect_format(record)

    if fmt in {"messages", "sharegpt"}:
        messages = normalize_messages(
            first_present(record, MESSAGE_LIST_KEYS),
            source=source,
            text_profile=text_profile,
        )
    elif fmt == "prompt_completion":
        messages = normalize_prompt_completion(record, source=source, text_profile=text_profile)
    else:
        raise ValueError(f"{source}: unknown local SFT format {fmt!r}")

    messages = drop_empty_messages(messages)
    validate_turns(messages, source=source)
    normalized: dict[str, object] = {"messages": messages}
    if "sft_options" in record:
        normalized["sft_options"] = normalize_sft_options(record["sft_options"], source=source)
    return normalized


def normalize_sft_options(options, source="<record>"):
    if not isinstance(options, dict):
        raise ValueError(f"{source}: sft_options must be an object")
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


def normalize_role(raw_role):
    if raw_role is None:
        return None
    return ROLE_ALIASES.get(str(raw_role).strip().lower())


def normalize_messages(raw_messages, source="<record>", text_profile=TEXT_PROFILE_PROSE):
    text_profile = validate_text_profile(text_profile)
    if not isinstance(raw_messages, list):
        raise ValueError(f"{source}: messages/conversations must be a list")
    messages = []
    for i, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            raise ValueError(f"{source}: message {i} must be an object")
        raw_role = first_present(message, ROLE_KEYS)
        raw_content = first_present(message, CONTENT_KEYS)
        role = normalize_role(raw_role)
        if role is None:
            raise ValueError(f"{source}: unknown role {raw_role!r} at message {i}")
        if raw_content is None:
            raise ValueError(f"{source}: missing content/value at message {i}")
        if not isinstance(raw_content, str):
            raise ValueError(f"{source}: message content must be a string at message {i}")
        normalized_message = {
            "role": role,
            "content": normalize_text_content(raw_content, profile=text_profile),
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
            normalized_message[REASONING_CONTENT_KEY] = normalize_text_content(
                raw_reasoning_content,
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


def normalize_prompt_completion(record, source="<record>", text_profile=TEXT_PROFILE_PROSE):
    text_profile = validate_text_profile(text_profile)
    prompt = first_present(record, PROMPT_KEYS)
    instruction = first_present(record, INSTRUCTION_KEYS)
    optional_input = first_present(record, INPUT_KEYS)
    if prompt is None and instruction is not None:
        if not isinstance(instruction, str):
            raise ValueError(f"{source}: Alpaca instruction must be a string")
        if optional_input is not None and not isinstance(optional_input, str):
            raise ValueError(f"{source}: Alpaca input must be a string when present")
        prompt = instruction
        if optional_input and optional_input.strip():
            prompt = instruction.rstrip() + "\n\n" + optional_input.lstrip()
    elif prompt is None:
        prompt = first_present(record, INPUT_KEYS)
    completion = first_present(record, OUTPUT_KEYS)
    if not isinstance(prompt, str):
        raise ValueError(f"{source}: prompt_completion record needs string prompt/question/input")
    if not isinstance(completion, str):
        raise ValueError(
            f"{source}: prompt_completion record needs string completion/response/output"
        )
    return [
        {"role": "user", "content": normalize_text_content(prompt, profile=text_profile)},
        {"role": "assistant", "content": normalize_text_content(completion, profile=text_profile)},
    ]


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
