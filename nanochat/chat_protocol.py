"""Versioned training and inference rules for nanochat conversations."""

import hashlib
import json

from nanochat.reasoning.protocol import (
    HEADINGS, MODE_INSTRUCTIONS, REGION_IDS, REGION_NAMES, REGION_SCHEMA_VERSION,
    normalize_part_text, structured_answer_mode,
)

CHAT_PROTOCOL_VERSION = 3
_V2_SHA256 = "1fdcb4e6173ef820c8f8dc7cab488d6cba5d46a154fabb983e8945049064d7f3"
CHAT_ADMISSION_VERSION = 2
_DESCRIPTOR = {
    "version": CHAT_PROTOCOL_VERSION,
    "roles": ["system", "user", "assistant"],
    "system": "Each leading system message uses doubled user_start and doubled user_end, unsupervised",
    "markers": ["bos", "user_start", "user_end", "assistant_start", "assistant_end",
                "python_start", "python_end", "output_start", "output_end"],
    "text": "Encode ordinary text per existing part boundary without normalization",
    "reasoning_text": "Encode each heading plus newline and each trimmed body separately, encode inter-section newline separately",
    "reasoning_headings": HEADINGS,
    "reasoning_mode_instructions": MODE_INSTRUCTIONS,
    "region_names": REGION_NAMES,
    "region_schema_version": REGION_SCHEMA_VERSION,
    "supervise": ["assistant_text", "python_expression_and_markers", "assistant_end"],
    "ignore": ["bos", "user_turn", "assistant_start", "python_output_and_markers"],
    "sft_truncation": "Latest supervised assistant_end at or before the limit, or no example",
    "completion": "Remove the final assistant message; retain complete history; append assistant_start; reject excess",
    "next_turn": "Append the new turn to original token history without retokenizing it",
}
_PROTOCOL_SHA256 = hashlib.sha256(json.dumps(
    _DESCRIPTOR, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
).encode("utf-8")).hexdigest()
_MESSAGE_FIELDS = frozenset(("role", "content", "metadata"))
_PART_FIELDS = frozenset(("type", "text", "metadata"))
_PART_TYPES = frozenset(("text", "python", "python_output", *HEADINGS))
UNSUPPORTED_CONVERSATION_FIELDS = ("reasoning_content", "reasoning", "thinking", "tool_calls",
                                   "tool_call_id", "tools", "function_call", "tool_results")
UNSUPPORTED_CHAT_ROLES = frozenset(("tool", "developer", "function"))


def chat_protocol_record(version=CHAT_PROTOCOL_VERSION):
    if type(version) is not int or version not in (2, CHAT_PROTOCOL_VERSION):
        raise ValueError("Unsupported chat protocol version")
    if version == 2:
        return {"version": 2, "protocol_sha256": _V2_SHA256}
    return {"version": CHAT_PROTOCOL_VERSION, "protocol_sha256": _PROTOCOL_SHA256}


def chat_resume_binding(tokenizer_sha256, *, version=CHAT_PROTOCOL_VERSION):
    return {"protocol": chat_protocol_record(version), "admission_version": CHAT_ADMISSION_VERSION,
            "tokenizer_sha256": tokenizer_sha256}


def checkpoint_chat_protocol(metadata):
    """Return the verified recorded protocol, or None for a historical checkpoint."""
    present = "chat_protocol" in metadata
    record = metadata.get("chat_protocol")
    if present and (not isinstance(record, dict) or type(record.get("version")) is not int
                    or record["version"] not in (2, CHAT_PROTOCOL_VERSION)
                    or record != chat_protocol_record(record["version"])):
        raise ValueError("Checkpoint chat protocol does not match the active chat protocol")
    for name in ("sft_resume", "rl_resume"):
        state = metadata.get(name)
        if not isinstance(state, dict):
            if present and name in metadata:
                raise ValueError(f"Checkpoint {name} has a malformed chat training state")
            continue
        has_binding = "chat_binding" in state
        if present != has_binding:
            raise ValueError(f"Checkpoint {name} has an incomplete chat protocol binding")
        if has_binding:
            tokenizer = metadata.get("tokenizer")
            if not isinstance(tokenizer, dict) or not isinstance(tokenizer.get("sha256"), str):
                raise ValueError(f"Checkpoint {name} has no bound tokenizer for its chat protocol")
            verify_training_chat_binding(state.get("chat_binding"), tokenizer["sha256"], version=record["version"])
    return record if present else None


def verify_training_chat_binding(binding, tokenizer_sha256, *, version=CHAT_PROTOCOL_VERSION):
    nested = binding.get("protocol") if isinstance(binding, dict) else None
    if (not isinstance(nested, dict) or type(nested.get("version")) is not int
            or type(binding.get("admission_version")) is not int
            or binding != chat_resume_binding(tokenizer_sha256, version=version)):
        raise ValueError("Checkpoint chat encoder, message admission policy or tokenizer differs from this run")


def require_training_chat_binding(metadata, resume_key, tokenizer_sha256):
    if checkpoint_chat_protocol(metadata) is None:
        raise ValueError("Checkpoint has no historical chat protocol binding for exact resume. "
                         "Resume with the original training code and environment.")
    state = metadata.get(resume_key)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint is missing {resume_key} chat training state")
    verify_training_chat_binding(state.get("chat_binding"), tokenizer_sha256)


class UnsupportedChatFieldError(ValueError):
    """A field with no v1 encoding; dropping it would change the example."""

    reason_code = "unsupported_chat_field"

    def __init__(self, field, *, message_index=None, part_index=None):
        self.field = field
        self.message_index = message_index
        self.part_index = part_index
        location = "conversation" if message_index is None else f"messages[{message_index}]"
        if part_index is not None:
            location += f".content[{part_index}]"
        super().__init__(f"{self.reason_code} at {location}.{field}")


def _conversation_messages(conversation):
    messages = conversation.get("messages") if isinstance(conversation, dict) else None
    if not isinstance(messages, list) or not messages or any(not isinstance(message, dict) for message in messages):
        raise ValueError("Conversation must contain a nonempty list of messages")
    for field in UNSUPPORTED_CONVERSATION_FIELDS:
        if field in conversation:
            raise UnsupportedChatFieldError(field)
    return messages


def _validate_message_fields(message, message_index):
    for field in message:
        if field not in _MESSAGE_FIELDS:
            raise UnsupportedChatFieldError(field, message_index=message_index)
    role = message.get("role")
    if isinstance(role, str) and role in UNSUPPORTED_CHAT_ROLES:
        raise UnsupportedChatFieldError(f"role={role!r}", message_index=message_index)
    content = message.get("content")
    if isinstance(content, list):
        for part_index, part in enumerate(content):
            if not isinstance(part, dict):
                continue  # The renderer reports malformed content.
            for field in part:
                if field not in _PART_FIELDS:
                    raise UnsupportedChatFieldError(field, message_index=message_index, part_index=part_index)
            kind = part.get("type")
            if not isinstance(kind, str) or kind not in _PART_TYPES:
                raise UnsupportedChatFieldError(f"type={kind!r}", message_index=message_index, part_index=part_index)


def validate_chat_fields(conversation):
    messages = _conversation_messages(conversation)
    for index, message in enumerate(messages):
        _validate_message_fields(message, index)
    return messages


def render_conversation(tokenizer, conversation, max_tokens=None, *, allow_empty_assistant=False):
    """
    Tokenize a single Chat conversation (which we call a "doc" or "document" here).
    Returns:
    - ids: list[int] is a list of token ids of this rendered conversation
    - mask: list[int] of same length, mask = 1 for tokens that the Assistant is expected to train on.
    An explicit max_tokens retains a raw prefix. Use render_complete_assistant_prefix for SFT.
    """
    ids, mask, _ = render_supervised_conversation(
        tokenizer, conversation, max_tokens, allow_empty_assistant=allow_empty_assistant,
    )
    return ids, mask


def render_supervised_conversation(tokenizer, conversation, max_tokens=None, *, allow_empty_assistant=False):
    """Render canonical token IDs, binary supervision mask and aligned region IDs."""
    ids, mask, regions = [], [], []

    def add_tokens(token_ids, region="ignore"):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        region_id = REGION_IDS[region]
        ids.extend(token_ids)
        mask.extend([int(region_id != REGION_IDS["ignore"])] * len(token_ids))
        regions.extend([region_id] * len(token_ids))

    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 0):
        raise ValueError("max_tokens must be a nonnegative integer or None")
    messages = validate_chat_fields(conversation)
    system_parts = []
    first_user = 0
    while first_user < len(messages) and messages[first_user].get("role") == "system":
        text = messages[first_user].get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("System messages must contain nonempty text")
        system_parts.append(text)
        first_user += 1
    if first_user == len(messages):
        raise ValueError("System messages must be followed by a user message")
    messages = messages[first_user:]

    # fetch all the special tokens we need
    bos = tokenizer.get_bos_token_id()
    user_start, user_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|user_end|>")
    assistant_start, assistant_end = tokenizer.encode_special("<|assistant_start|>"), tokenizer.encode_special("<|assistant_end|>")
    python_start, python_end = tokenizer.encode_special("<|python_start|>"), tokenizer.encode_special("<|python_end|>")
    output_start, output_end = tokenizer.encode_special("<|output_start|>"), tokenizer.encode_special("<|output_end|>")

    # now we can tokenize the conversation
    add_tokens(bos)
    version = getattr(tokenizer, "chat_protocol_version", CHAT_PROTOCOL_VERSION)
    if version not in (2, CHAT_PROTOCOL_VERSION):
        raise ValueError("Unsupported chat protocol version")
    if version == CHAT_PROTOCOL_VERSION:
        # Ordinary BPE text cannot emit control IDs, even for literal marker strings.
        for text in system_parts:
            add_tokens([user_start, user_start])
            add_tokens(tokenizer.encode(text))
            add_tokens([user_end, user_end])
    for i, message in enumerate(messages):

        # some sanity checking here around assumptions, to prevent footguns
        must_be_from = "user" if i % 2 == 0 else "assistant"
        if message.get("role") != must_be_from:
            raise ValueError(f"Message {i} must be from {must_be_from}, got {message.get('role')!r}")

        # content can be either a simple string or a list of parts (e.g. containing tool calls)
        content = message.get("content")

        if message["role"] == "user":
            if not isinstance(content, str) or not content.strip():
                raise ValueError("User messages must contain nonempty text")
            if version == 2 and i == 0 and system_parts:
                content = "\n\n".join([*system_parts, content])
            value_ids = tokenizer.encode(content)
            add_tokens(user_start)
            add_tokens(value_ids)
            add_tokens(user_end)
        elif message["role"] == "assistant":
            add_tokens(assistant_start)
            if isinstance(content, str):
                # simple string => simply add the tokens
                if not content.strip() and not allow_empty_assistant:
                    raise ValueError("Assistant messages must contain nonempty text or a tool call")
                value_ids = tokenizer.encode(content)
                add_tokens(value_ids, "general")
            elif isinstance(content, list):
                if any(not isinstance(part, dict) or not isinstance(part.get("text"), str) for part in content):
                    raise ValueError("Assistant parts must contain a type and string text")
                metadata = message.get("metadata")
                mode = metadata.get("answer_mode") if isinstance(metadata, dict) else None
                mode = structured_answer_mode([part["type"] for part in content], mode)
                previous_part = None
                has_assistant_content = False
                started_sections = False
                for part in content:
                    kind, text = part["type"], part["text"]
                    if kind == "python_output" and previous_part != "python":
                        raise ValueError("A tool result must immediately follow its tool call")
                    if kind == "python" and not text.strip():
                        raise ValueError("A tool call must contain a nonempty expression")
                    if kind == "text":
                        add_tokens(tokenizer.encode(text), "general")
                    elif kind == "python":
                        add_tokens(python_start, "tool_call")
                        add_tokens(tokenizer.encode(text), "tool_call")
                        add_tokens(python_end, "tool_call")
                    elif kind == "python_output":
                        add_tokens(output_start)
                        add_tokens(tokenizer.encode(text))
                        add_tokens(output_end)
                    elif kind in HEADINGS:
                        body = normalize_part_text(text)
                        if mode == "steps":
                            if started_sections:
                                add_tokens(tokenizer.encode("\n"), "format")
                            add_tokens(tokenizer.encode(HEADINGS[kind] + "\n"), "format")
                            started_sections = True
                        add_tokens(tokenizer.encode(body), "answer" if kind == "final" else kind)
                    has_assistant_content |= (kind != "python_output" and bool(text.strip()))
                    previous_part = kind
                if not has_assistant_content:
                    raise ValueError("Assistant messages must contain nonempty text or a tool call")
            else:
                raise ValueError(f"Unknown content type: {type(content)}")
            add_tokens(assistant_end, "end")

    # truncate to max_tokens tokens MAX (helps prevent OOMs)
    return ids[:max_tokens], mask[:max_tokens], regions[:max_tokens]

def render_for_completion(tokenizer, conversation, *, max_tokens=None):
    """
    Used during Reinforcement Learning. In that setting, we want to
    render the conversation priming the Assistant for a completion.
    Unlike the Chat SFT case, we don't need to return the mask.
    """
    messages = _conversation_messages(conversation)
    if len(messages) < 2 or messages[-1].get("role") != "assistant" or messages[-2].get("role") != "user":
        raise ValueError("Completion requires a user turn followed by the assistant answer or placeholder")
    _validate_message_fields(messages[-1], len(messages) - 1)
    # A generated response can be empty. Its history still has an assistant
    # turn boundary, but it is not a valid supervised training response.
    ids, _ = tokenizer.render_conversation({"messages": messages[:-1]}, allow_empty_assistant=True)
    ids.append(tokenizer.encode_special("<|assistant_start|>"))
    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Completion max_tokens must be a positive integer")
        if len(ids) > max_tokens:
            raise ValueError(f"Completion prompt needs {len(ids)} tokens including the assistant marker; limit is {max_tokens}")
    return ids

def request_budget(max_new_tokens, *, multi_turn):
    """Reserve space for a synthetic assistant end after a length stop."""
    return max_new_tokens + int(multi_turn)


def append_assistant_turn(tokenizer, prompt, history_token_ids):
    """Append original nonterminal model and tool tokens, then one turn boundary."""
    return [*prompt, *history_token_ids, tokenizer.encode_special("<|assistant_end|>")]


def render_next_turn(tokenizer, user_text, *, history_tokens=None, system_text=None):
    """Prime a CLI turn with the same renderer used by training/evaluation.

    Earlier generated tokens stay byte-for-byte in history, including tool
    output and non-text special tokens that cannot be round-tripped through
    plain text decoding.
    """
    if not isinstance(user_text, str) or not user_text:
        raise ValueError("user text must be nonempty")
    messages = [{"role": "user", "content": user_text},
                {"role": "assistant", "content": ""}]
    if history_tokens is None:
        if system_text:
            messages.insert(0, {"role": "system", "content": system_text})
        return tokenizer.render_for_completion({"messages": messages}, max_tokens=None)
    if not history_tokens or history_tokens[0] != tokenizer.get_bos_token_id():
        raise ValueError("chat history must begin with BOS")
    if history_tokens[-1] != tokenizer.encode_special("<|assistant_end|>"):
        raise ValueError("chat history must end with a complete assistant turn")
    next_turn = tokenizer.render_for_completion({"messages": messages}, max_tokens=None)
    return [*history_tokens, *next_turn[1:]]

def render_complete_assistant_prefix(tokenizer, conversation, max_tokens, assistant_end):
    """Return a complete SFT prefix and its dropped token count, if a reply fits."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("SFT max_tokens must be a positive integer")
    ids, mask = tokenizer.render_conversation(conversation, max_tokens=None)
    for end in range(min(len(ids), max_tokens), 0, -1):
        if ids[end - 1] == assistant_end and mask[end - 1]:
            return ids[:end], mask[:end], len(ids) - end
    return None


def render_complete_supervised_prefix(tokenizer, conversation, max_tokens, assistant_end):
    """Keep aligned data up to the last fully supervised assistant boundary."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("SFT max_tokens must be a positive integer")
    ids, mask, regions = render_supervised_conversation(tokenizer, conversation)
    for end in range(min(len(ids), max_tokens), 0, -1):
        if ids[end - 1] == assistant_end and regions[end - 1] == REGION_IDS["end"]:
            return ids[:end], mask[:end], regions[:end], len(ids) - end
    return None
