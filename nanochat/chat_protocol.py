"""Versioned training and inference rules for nanochat conversations."""

import hashlib
import json
from collections import Counter

from data.text_signals import has_visible_text
from nanochat.reasoning.protocol import (
    CHAT_REGION_NAMES, HEADINGS, MODE_INSTRUCTIONS, REGION_IDS, REGION_SCHEMA_VERSION,
    normalize_part_text, structured_answer_mode,
)

CHAT_PROTOCOL_VERSION = 4
SFT_RESUME_VERSION = 3
RL_RESUME_VERSION = 3
CHAT_ADMISSION_VERSION = 3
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
    "region_names": CHAT_REGION_NAMES,
    "region_schema_version": REGION_SCHEMA_VERSION,
    "supervise": ["assistant_text", "python_expression_and_markers", "assistant_end"],
    "ignore": ["bos", "user_turn", "assistant_start", "python_output_and_markers"],
    "extended_chat": {
        # Historical descriptor entry retained for the checkpoint protocol fingerprint.
        "registry_versions": [5, 6, 7, 8],
        "system": "Dedicated start and end markers, all ignored",
        "tool_call": "Agent action envelope JSON as ordinary text between supervised call markers",
        "tool_result": "One result immediately after each call, text and markers ignored",
        "thinking": "Explicit assistant part with text and markers in the reasoning region",
    },
    "sft_truncation": "Latest supervised assistant_end at or before the limit, or no example",
    "completion": "Remove the final assistant message; retain complete history; append assistant_start; reject excess",
    "next_turn": "Append the new turn to original token history without retokenizing it",
}
_PROTOCOL_SHA256 = hashlib.sha256(json.dumps(
    _DESCRIPTOR, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
).encode("utf-8")).hexdigest()
_MESSAGE_FIELDS = frozenset(("role", "content", "metadata"))
_PART_FIELDS = frozenset(("type", "text", "metadata"))
_EXTENDED_PARTS = frozenset(("tool_call", "tool_result", "thinking"))
_PART_TYPES = frozenset(("text", "python", "python_output", *HEADINGS)) | _EXTENDED_PARTS
UNSUPPORTED_CONVERSATION_FIELDS = ("reasoning_content", "reasoning", "thinking", "tool_calls",
                                   "tool_call_id", "tools", "function_call", "tool_results")
UNSUPPORTED_CHAT_ROLES = frozenset(("tool", "developer", "function"))


def chat_protocol_record():
    return {"version": CHAT_PROTOCOL_VERSION, "protocol_sha256": _PROTOCOL_SHA256}


def chat_resume_binding(tokenizer_sha256):
    return {"protocol": chat_protocol_record(), "admission_version": CHAT_ADMISSION_VERSION,
            "tokenizer_sha256": tokenizer_sha256}


def checkpoint_chat_protocol(metadata):
    """Return the verified protocol when the checkpoint contains chat data."""
    present = "chat_protocol" in metadata
    record = metadata.get("chat_protocol")
    if present and (not isinstance(record, dict) or type(record.get("version")) is not int
                    or record != chat_protocol_record()):
        raise ValueError("Checkpoint chat protocol does not match the active chat protocol")
    for name in ("sft_resume", "rl_resume"):
        state = metadata.get(name)
        if not isinstance(state, dict):
            if name in metadata:
                raise ValueError(f"Checkpoint {name} has a malformed chat training state")
            continue
        if not present or "chat_binding" not in state:
            raise ValueError(f"Checkpoint {name} has an incomplete chat protocol binding")
        tokenizer = metadata.get("tokenizer")
        if not isinstance(tokenizer, dict) or not isinstance(tokenizer.get("sha256"), str):
            raise ValueError(f"Checkpoint {name} has no bound tokenizer for its chat protocol")
        verify_training_chat_binding(state["chat_binding"], tokenizer["sha256"])
    return record


def verify_training_chat_binding(binding, tokenizer_sha256):
    nested = binding.get("protocol") if isinstance(binding, dict) else None
    expected = chat_resume_binding(tokenizer_sha256)
    if (not isinstance(nested, dict) or type(nested.get("version")) is not int
            or type(binding.get("admission_version")) is not int
            or binding != expected):
        raise ValueError("Checkpoint chat encoder, message admission policy or tokenizer differs from this run")


def require_training_chat_binding(metadata, resume_key, tokenizer_sha256):
    if checkpoint_chat_protocol(metadata) is None:
        raise ValueError("Checkpoint has no chat protocol binding for exact resume.")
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


def _parse_tool_call(text):
    from nanochat.agent.protocol import TOOL_ACTION_FORMAT, action_payload, parse_json

    action = action_payload(parse_json(text), TOOL_ACTION_FORMAT)
    tool = action.get("tool")
    if not isinstance(tool, str) or not has_visible_text(tool):
        raise ValueError("A tool call requires an action.tool name")
    return action


def supports_extended_chat(tokenizer):
    from nanochat.tokenizer import CHAT_TOKENS

    get_special_tokens = getattr(tokenizer, "get_special_tokens", None)
    return get_special_tokens is not None and set(CHAT_TOKENS).issubset(get_special_tokens())


def read_tool_call(tokenizer, tokens):
    """Read the trailing call from a paused assistant turn."""
    if not supports_extended_chat(tokenizer):
        raise ValueError("Tool calls require an extended chat tokenizer")
    start = tokenizer.encode_special("<|tool_call_start|>")
    end = tokenizer.encode_special("<|tool_call_end|>")
    if not tokens or tokens[-1] != end or start not in tokens:
        raise ValueError("Tool continuation requires a complete tool call")
    start_index = len(tokens) - 1 - tokens[::-1].index(start)
    payload = tokens[start_index + 1:-1]
    special_ids = {tokenizer.encode_special(marker) for marker in tokenizer.get_special_tokens()}
    if any(token in special_ids for token in payload):
        raise ValueError("Tool calls cannot contain nested control tokens")
    text = b"".join(tokenizer.decode_single_token_bytes(token) for token in payload).decode("utf-8")
    return _parse_tool_call(text)


def append_tool_result(tokenizer, tokens, result):
    """Continue a paused assistant turn using its exact sampled token IDs."""
    read_tool_call(tokenizer, tokens)
    if not isinstance(result, str):
        raise ValueError("Tool results must be strings")
    return [
        *tokens, tokenizer.encode_special("<|tool_result_start|>"),
        *tokenizer.encode(result), tokenizer.encode_special("<|tool_result_end|>"),
    ]


def validate_chat_structure(conversation, *, allow_empty_assistant=False):
    """Validate the renderer's admission contract without a tokenizer."""
    messages = validate_chat_fields(conversation)
    first_user = 0
    while first_user < len(messages) and messages[first_user].get("role") == "system":
        text = messages[first_user].get("content")
        if not isinstance(text, str) or not has_visible_text(text):
            raise ValueError("System messages must contain nonempty text")
        first_user += 1
    if first_user == len(messages):
        raise ValueError("System messages must be followed by a user message")
    modes = {}
    for i, message in enumerate(messages[first_user:]):
        role = "assistant" if i % 2 else "user"
        if message.get("role") != role:
            raise ValueError(f"Message {i} must be from {role}, got {message.get('role')!r}")
        content = message.get("content")
        if role == "user":
            if not isinstance(content, str) or not has_visible_text(content):
                raise ValueError("User messages must contain nonempty text")
            continue
        if isinstance(content, str):
            literal_output = conversation.get("instruction_phase") == "execute" and bool(content)
            visible = literal_output or has_visible_text(content) or allow_empty_assistant
        elif isinstance(content, list):
            if any(not isinstance(part, dict) or not isinstance(part.get("text"), str) for part in content):
                raise ValueError("Assistant parts must contain a type and string text")
            metadata = message.get("metadata")
            mode = metadata.get("answer_mode") if isinstance(metadata, dict) else None
            modes[i] = structured_answer_mode([part["type"] for part in content], mode)
            previous, visible = None, False
            for part in content:
                kind, text = part["type"], part["text"]
                if kind == "python_output" and previous != "python":
                    raise ValueError("A tool result must immediately follow its tool call")
                if kind == "python" and not has_visible_text(text):
                    raise ValueError("A tool call must contain a nonempty expression")
                if kind == "tool_result" and previous != "tool_call":
                    raise ValueError("A tool result must immediately follow its tool call")
                if previous == "tool_call" and kind != "tool_result":
                    raise ValueError("A tool call must be followed by its result")
                if kind == "tool_call":
                    _parse_tool_call(text)
                if kind == "thinking" and not has_visible_text(text):
                    raise ValueError("A thinking part must contain nonempty text")
                if kind in HEADINGS:
                    if not has_visible_text(text):
                        raise ValueError("A structured assistant section cannot be empty")
                    normalize_part_text(text)
                visible |= kind not in ("python_output", "tool_result", "thinking") and has_visible_text(text)
                previous = kind
            if previous == "tool_call":
                raise ValueError("A tool call must be followed by its result")
        else:
            raise ValueError(f"Unknown content type: {type(content)}")
        if not visible:
            raise ValueError("Assistant messages must contain nonempty text or a tool call")
    return messages, first_user, modes


def tool_json_regions(tokenizer, text, token_ids):
    """Assign each whole-JSON BPE token to one region by maximal byte overlap."""
    from nanochat.agent.protocol import TOOL_ACTION_FORMAT, action_payload, parse_json, serialize

    parsed = parse_json(text)
    action_payload(parsed, TOOL_ACTION_FORMAT)
    if serialize(parsed) != text:
        raise ValueError("Tool supervision requires canonical JSON")

    labels = bytearray()

    def assign(fragment, region="format"):
        labels.extend([REGION_IDS[region]] * len(fragment.encode("utf-8")))

    def walk(value, path=()):
        if isinstance(value, dict):
            assign("{")
            for index, (key, child) in enumerate(value.items()):
                assign(("," if index else "") + serialize(key) + ":")
                walk(child, (*path, key))
            assign("}")
        elif isinstance(value, list):
            assign("[")
            for index, child in enumerate(value):
                if index:
                    assign(",")
                walk(child, (*path, index))
            assign("]")
        else:
            if len(path) == 1:
                region = path[0] if path[0] in ("reasoning", "preamble") else "format"
            elif len(path) == 2 or len(path) == 4 and path[1] == "calls" and isinstance(path[2], int):
                region = {"tool": "tool_call", "answer": "answer"}.get(path[-1], "tool_argument")
            else:
                region = "answer" if path[:2] == ("action", "answer") else "tool_argument"
            encoded = serialize(value)
            if isinstance(value, str):
                assign('"')
                assign(encoded[1:-1], region)
                assign('"')
            else:
                assign(encoded, region)

    walk(parsed)
    raw = text.encode("utf-8")
    offset, regions = 0, []
    for token in token_ids:
        piece = tokenizer.decode_single_token_bytes(token)
        end = offset + len(piece)
        if not piece or raw[offset:end] != piece or end > len(labels):
            raise ValueError("Tool JSON token bytes do not match serialization")
        overlap = Counter(labels[offset:end])
        # On a tie prefer the region encountered first in the token's byte span.
        regions.append(max(overlap, key=overlap.__getitem__))
        offset = end
    if offset != len(labels) or offset != len(raw):
        raise ValueError("Tool JSON token regions do not cover the complete reply")
    return regions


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
    messages, first_user, modes = validate_chat_structure(
        conversation, allow_empty_assistant=allow_empty_assistant,
    )

    # fetch all the special tokens we need
    bos = tokenizer.get_bos_token_id()
    user_start, user_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|user_end|>")
    assistant_start, assistant_end = tokenizer.encode_special("<|assistant_start|>"), tokenizer.encode_special("<|assistant_end|>")
    python_start, python_end = tokenizer.encode_special("<|python_start|>"), tokenizer.encode_special("<|python_end|>")
    output_start, output_end = tokenizer.encode_special("<|output_start|>"), tokenizer.encode_special("<|output_end|>")

    # now we can tokenize the conversation
    add_tokens(bos)
    if "instruction_phase" in conversation:
        from nanochat.reasoning.instruction_normalization import phase_id
        if first_user or len(messages) > 2 or any(not isinstance(m["content"], str) for m in messages):
            raise ValueError("Instruction phases require one plain user/assistant pair")
        add_tokens(phase_id(tokenizer, conversation["instruction_phase"]))
    version = getattr(tokenizer, "chat_protocol_version", CHAT_PROTOCOL_VERSION)
    if version != CHAT_PROTOCOL_VERSION:
        raise ValueError("Unsupported chat protocol version")
    # Ordinary BPE text cannot emit control IDs, even for literal marker strings.
    extended_chat = supports_extended_chat(tokenizer)
    system_start = tokenizer.encode_special("<|system_start|>") if extended_chat else [user_start, user_start]
    system_end = tokenizer.encode_special("<|system_end|>") if extended_chat else [user_end, user_end]
    for message in messages[:first_user]:
        add_tokens(system_start)
        add_tokens(tokenizer.encode(message["content"]))
        add_tokens(system_end)
    for i, message in enumerate(messages[first_user:]):
        # content can be either a simple string or a list of parts (e.g. containing tool calls)
        content = message.get("content")

        if message["role"] == "user":
            value_ids = tokenizer.encode(content)
            add_tokens(user_start)
            add_tokens(value_ids)
            add_tokens(user_end)
        elif message["role"] == "assistant":
            add_tokens(assistant_start)
            if isinstance(content, str):
                # simple string => simply add the tokens
                value_ids = tokenizer.encode(content)
                tool_format = _tool_format(message)
                if tool_format is None:
                    add_tokens(value_ids, "general")
                else:
                    from nanochat.agent.protocol import TOOL_ACTION_FORMAT
                    if tool_format != TOOL_ACTION_FORMAT:
                        raise ValueError("Unsupported tool supervision action format")
                    token_regions = tool_json_regions(tokenizer, content, value_ids)
                    ids.extend(value_ids)
                    mask.extend([1] * len(value_ids))
                    regions.extend(token_regions)
            elif isinstance(content, list):
                mode = modes[i]
                started_sections = False
                for part in content:
                    kind, text = part["type"], part["text"]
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
                    elif kind in _EXTENDED_PARTS:
                        if not extended_chat:
                            raise ValueError(f"{kind} requires an extended chat tokenizer")
                        region = {"thinking": "reasoning", "tool_result": "ignore", "tool_call": "tool_call"}[kind]
                        add_tokens(tokenizer.encode_special(f"<|{kind}_start|>"), region)
                        add_tokens(tokenizer.encode(text), region)
                        add_tokens(tokenizer.encode_special(f"<|{kind}_end|>"), region)
                    elif kind in HEADINGS:
                        body = normalize_part_text(text)
                        if mode == "steps":
                            if started_sections:
                                add_tokens(tokenizer.encode("\n"), "format")
                            add_tokens(tokenizer.encode(HEADINGS[kind] + "\n"), "format")
                            started_sections = True
                        add_tokens(tokenizer.encode(body), "answer" if kind == "final" else kind)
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
    prefix = {"messages": messages[:-1]}
    if "instruction_phase" in conversation:
        prefix["instruction_phase"] = conversation["instruction_phase"]
    ids, _ = tokenizer.render_conversation(prefix, allow_empty_assistant=True)
    ids.append(tokenizer.encode_special("<|assistant_start|>"))
    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Completion max_tokens must be a positive integer")
        if len(ids) > max_tokens:
            raise ValueError(f"Completion prompt needs {len(ids)} tokens including the assistant marker; limit is {max_tokens}")
    return ids

def request_budget(max_new_tokens, *, multi_turn=True):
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
    if len(ids) > max_tokens and _requires_complete_tool_episode(conversation):
        return None
    for end in range(min(len(ids), max_tokens), 0, -1):
        if ids[end - 1] == assistant_end and mask[end - 1]:
            return ids[:end], mask[:end], len(ids) - end
    return None


def render_complete_supervised_prefix(tokenizer, conversation, max_tokens, assistant_end):
    """Keep aligned data up to the last fully supervised assistant boundary."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("SFT max_tokens must be a positive integer")
    ids, mask, regions = render_supervised_conversation(tokenizer, conversation)
    if len(ids) > max_tokens and _requires_complete_tool_episode(conversation):
        return None
    for end in range(min(len(ids), max_tokens), 0, -1):
        if ids[end - 1] == assistant_end and regions[end - 1] == REGION_IDS["end"]:
            return ids[:end], mask[:end], regions[:end], len(ids) - end
    return None


def _requires_complete_tool_episode(conversation):
    return any(_tool_format(message) is not None for message in conversation["messages"])


def _tool_format(message):
    metadata = message.get("metadata")
    return metadata.get("tool_action_format") if isinstance(metadata, dict) else None
