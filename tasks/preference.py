"""
Local preference-pair datasets for DPO/RLHF-style training.

Each normalized row has this shape:
{"messages": [... user-ending prompt ...], "chosen": "...", "rejected": "..."}.
"""

import hashlib
import json

from nanochat.data_quality.text_cleaning import (
    TEXT_PROFILE_CODE_MATH,
    normalize_text_content,
    validate_text_characters,
)
from tasks.common import Task
from nanochat.post_training.sft_records import (
    CONTENT_KEYS,
    INPUT_KEYS,
    INSTRUCTION_KEYS,
    INSTRUCTION_ROLES,
    MESSAGE_LIST_KEYS,
    PROMPT_KEYS,
    drop_empty_messages,
    first_present,
    normalize_messages,
)
from data.sft.records import iter_records
from nanochat.data_loaders.disk_rows import DiskRows

CHOSEN_KEYS = ("chosen", "accepted", "preferred", "winner", "better", "正例", "优选", "更好回答")
REJECTED_KEYS = (
    "rejected",
    "discarded",
    "non_preferred",
    "loser",
    "worse",
    "负例",
    "拒绝",
    "较差回答",
)


def preference_prompt_fingerprint(row):
    """Fingerprint one normalized prompt without including either response."""
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        raise ValueError("preference row must contain normalized prompt messages")
    payload = json.dumps(
        row["messages"],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def require_disjoint_preference_prompts(train_rows, val_rows, *, subject):
    """Reject prompt leakage even when chosen/rejected responses differ."""
    train_prompts = {preference_prompt_fingerprint(row) for row in train_rows}
    val_prompts = {preference_prompt_fingerprint(row) for row in val_rows}
    overlap = train_prompts.intersection(val_prompts)
    if overlap:
        raise ValueError(
            f"{subject} train/validation prompt leakage detected: "
            f"{len(overlap)} normalized prompts occur in both splits"
        )


def preference_reversal_stats(rows):
    directions = set()
    for row in rows:
        directions.add((
            preference_prompt_fingerprint(row),
            hashlib.sha256(row["chosen"].encode("utf-8")).digest(),
            hashlib.sha256(row["rejected"].encode("utf-8")).digest(),
        ))
    reversed_directions = sum(
        (prompt, rejected, chosen) in directions for prompt, chosen, rejected in directions
    )
    return {
        "unique_pairs": len(directions),
        "reversed_pairs": reversed_directions // 2,
    }


class LocalPreferenceDataset(Task):
    def __init__(self, path, fmt="auto", start=0, stop=None, step=1):
        super().__init__(start=start, stop=stop, step=step)
        self.path = path
        self.fmt = fmt
        rows = (
            normalize_preference_record(row, fmt=fmt, source=f"{path}:{i + 1}")
            for i, (_, row) in enumerate(iter_records(path))
        )
        self.rows = DiskRows(row for row in rows if row is not None).freeze()
        if not self.rows:
            self.rows.close()
            raise ValueError(f"No valid preference pairs found in {path}")

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        return self.rows[index]


def normalize_preference_record(record, fmt="auto", source="<record>"):
    if not isinstance(record, dict):
        raise ValueError(f"{source}: expected object, got {type(record).__name__}")
    message_branches = extract_message_branches(record, source=source)
    if message_branches is None:
        chosen = extract_candidate(record, CHOSEN_KEYS, source=source)
        rejected = extract_candidate(record, REJECTED_KEYS, source=source)
        branch_prompt = None
    else:
        branch_prompt, chosen, rejected = message_branches
    if chosen == rejected:
        raise ValueError(f"{source}: chosen and rejected responses must differ")

    if fmt == "auto" and branch_prompt is not None:
        fmt = "messages"
    elif fmt == "auto":
        fmt = detect_preference_format(record)

    if fmt == "messages":
        raw_messages = first_present(record, MESSAGE_LIST_KEYS)
        messages = (
            branch_prompt
            if raw_messages is None
            else drop_assistant_suffix(
                drop_empty_messages(
                    normalize_messages(
                        raw_messages,
                        source=source,
                        text_profile=TEXT_PROFILE_CODE_MATH,
                    )
                )
            )
        )
        if branch_prompt is not None and messages != branch_prompt:
            raise ValueError(
                f"{source}: chosen/rejected message branches do not share the declared prompt"
            )
    elif fmt in {"prompt", "prompt_completion"}:
        messages = normalize_prompt(record, source=source)
    else:
        raise ValueError(f"{source}: unknown preference format {fmt!r}")

    validate_prompt_messages(messages, source=source)
    return {"messages": messages, "chosen": chosen, "rejected": rejected}


def extract_message_branches(record, source="<record>"):
    chosen_raw = first_present(record, CHOSEN_KEYS)
    rejected_raw = first_present(record, REJECTED_KEYS)
    if not (
        isinstance(chosen_raw, list)
        and isinstance(rejected_raw, list)
        and chosen_raw
        and rejected_raw
        and all(isinstance(item, dict) for item in chosen_raw + rejected_raw)
    ):
        return None
    chosen_messages = normalize_messages(
        chosen_raw,
        source=f"{source}.chosen",
        text_profile=TEXT_PROFILE_CODE_MATH,
    )
    rejected_messages = normalize_messages(
        rejected_raw,
        source=f"{source}.rejected",
        text_profile=TEXT_PROFILE_CODE_MATH,
    )
    if chosen_messages[-1]["role"] != "assistant" or rejected_messages[-1]["role"] != "assistant":
        raise ValueError(f"{source}: preference message branches must end with assistant")
    chosen_prefix = chosen_messages[:-1]
    rejected_prefix = rejected_messages[:-1]
    if chosen_prefix != rejected_prefix:
        raise ValueError(f"{source}: chosen/rejected message branches must share one prompt prefix")
    chosen_text = chosen_messages[-1]["content"]
    rejected_text = rejected_messages[-1]["content"]
    if not chosen_text.strip() or not rejected_text.strip():
        raise ValueError(f"{source}: chosen/rejected assistant responses must be non-empty")
    return (
        drop_empty_messages(chosen_prefix),
        chosen_text,
        rejected_text,
    )


def detect_preference_format(record):
    if first_present(record, MESSAGE_LIST_KEYS) is not None:
        return "messages"
    if (
        first_present(record, PROMPT_KEYS) is not None
        or first_present(record, INPUT_KEYS) is not None
        or first_present(record, INSTRUCTION_KEYS) is not None
    ):
        return "prompt"
    raise ValueError(f"Could not auto-detect preference record format. Keys: {sorted(record)}")


def normalize_preference_text(text, *, source):
    validate_text_characters(text, source=source, allow_initial_bom=True)
    return normalize_text_content(text, profile=TEXT_PROFILE_CODE_MATH)


def extract_candidate(record, keys, source="<record>"):
    value = first_present(record, keys)
    joined = "/".join(keys)
    if value is None:
        raise ValueError(f"{source}: missing candidate field {joined!r}")
    if isinstance(value, str):
        text = normalize_preference_text(value, source=f"{source}: {keys[0]}")
    elif isinstance(value, dict):
        text = extract_candidate_from_message(value, source=source)
    elif isinstance(value, list):
        if len(value) == 1 and isinstance(value[0], dict):
            text = extract_candidate_from_message(value[0], source=source)
        else:
            parts = []
            for item in value:
                if isinstance(item, str):
                    validate_text_characters(item, source=source, allow_initial_bom=True)
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(extract_candidate_from_message(item, source=source))
                else:
                    raise ValueError(f"{source}: candidate list items must be strings or messages")
            text = normalize_text_content("\n".join(parts), profile=TEXT_PROFILE_CODE_MATH)
    else:
        raise ValueError(
            f"{source}: candidate field {joined!r} must be a string, message, or message list"
        )
    if not text.strip():
        raise ValueError(f"{source}: candidate field {joined!r} is empty")
    return text


def extract_candidate_from_message(message, source="<record>"):
    content = first_present(message, CONTENT_KEYS)
    if not isinstance(content, str):
        raise ValueError(f"{source}: candidate message must contain string content/value/text")
    if "reasoning_content" in message:
        reasoning = message["reasoning_content"]
        if not isinstance(reasoning, str):
            raise ValueError(f"{source}: reasoning_content must be a string")
        validate_text_characters(reasoning, source=source, allow_initial_bom=True)
    return normalize_preference_text(content, source=source)


def normalize_prompt(record, source="<record>"):
    prompt = first_present(record, PROMPT_KEYS)
    instruction = first_present(record, INSTRUCTION_KEYS)
    optional_input = first_present(record, INPUT_KEYS)
    if prompt is None and instruction is not None:
        if not isinstance(instruction, str):
            raise ValueError(f"{source}: preference instruction must be a string")
        if optional_input is not None and not isinstance(optional_input, str):
            raise ValueError(f"{source}: preference input must be a string when present")
        validate_text_characters(instruction, source=source, allow_initial_bom=True)
        if optional_input is not None:
            validate_text_characters(optional_input, source=source, allow_initial_bom=True)
        prompt = instruction
        if optional_input and optional_input.strip():
            prompt = instruction.rstrip() + "\n\n" + optional_input.lstrip()
    elif prompt is None:
        prompt = first_present(record, INPUT_KEYS)
    if not isinstance(prompt, str):
        raise ValueError(f"{source}: prompt preference record needs string prompt/question/input")
    return [
        {"role": "user", "content": normalize_preference_text(prompt, source=source)}
    ]


def drop_assistant_suffix(messages):
    while messages and messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    return messages


def validate_prompt_messages(messages, source="<record>"):
    if not messages:
        raise ValueError(f"{source}: preference prompt must contain messages")
    first_turn_index = 0
    while (
        first_turn_index < len(messages) and messages[first_turn_index]["role"] in INSTRUCTION_ROLES
    ):
        first_turn_index += 1
    turn_messages = messages[first_turn_index:]
    if not turn_messages:
        raise ValueError(f"{source}: preference prompt must contain a user message")
    if turn_messages[-1]["role"] != "user":
        raise ValueError(f"{source}: preference prompt must end with a user message")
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
