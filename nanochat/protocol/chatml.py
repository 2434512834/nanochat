"""Minimal text-only ChatML rendering for tokenizer runtimes."""

import copy
from collections.abc import Callable, Collection
from typing import cast

from nanochat.protocol.tool_calls import CALL_PREFIX, parse_tool_call, parse_tool_result

ALLOWED_ROLES = frozenset({"system", "user", "assistant", "tool"})
_ASSISTANT_PREFILL_MODES = frozenset({"direct", "thinking", "bare"})
DIRECT_ASSISTANT_PREFILL_CONTRACT = "chatml.direct.empty_thinking_two_segments.v1"
CHAT_SUPERVISED_REGIONS = frozenset({
    "assistant_header", "reasoning_wrapper", "reasoning", "answer", "assistant_tool_call",
    "assistant_ending",
})
CHAT_TARGET_REGIONS = CHAT_SUPERVISED_REGIONS | {"system", "user", "tool", "separator", "prefill"}


def _chat_payload(conversation):
    """Project a task record onto the text-only tokenizer interface.

    Evaluation records can carry answer keys, verifier specifications, and
    subject labels. Never serialize these fields into the prompt or mutate the
    original record; the evaluator needs them after generation.
    """
    if not isinstance(conversation, dict):
        raise ValueError(f"Conversation must be a dict, got {type(conversation).__name__}")
    return {key: conversation[key] for key in ("messages", "sft_options") if key in conversation}


class ChatProtocolMixin:
    """Stateless ChatML protocol behavior for plain text chat."""

    def _normalize_chat_message(self, message, message_index):
        if not isinstance(message, dict):
            raise ValueError(
                f"Message {message_index} must be a dict, got {type(message).__name__}"
            )
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            raise ValueError(
                f"Message {message_index} has unsupported role {role!r}; "
                "expected system, user, assistant, or tool"
            )
        unsupported = sorted(set(message) - {"role", "content", "reasoning_content"})
        if unsupported:
            raise ValueError(
                f"Message {message_index} contains unsupported field(s): "
                + ", ".join(unsupported)
            )
        content = message.get("content", "")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            raise ValueError(f"Message {message_index} content must be a string or None")
        reasoning_content = message.get("reasoning_content")
        if reasoning_content is not None and not isinstance(reasoning_content, str):
            raise ValueError(f"Message {message_index} reasoning_content must be a string or None")
        if role != "assistant" and reasoning_content is not None:
            raise ValueError(
                f"Message {message_index} role {role!r} cannot contain reasoning_content"
            )
        normalized = {"role": role, "content": content}
        if reasoning_content is not None:
            normalized["reasoning_content"] = reasoning_content
        return normalized

    @staticmethod
    def _validate_chat_message_sequence(messages):
        previous_role = None
        pending_call = None
        call_ids = set()
        for index, message in enumerate(messages):
            role = message["role"]
            if pending_call is not None and role != "tool":
                raise ValueError(f"Message {index} must supply the pending tool result")
            if role == "system":
                if index != 0:
                    raise ValueError("system message is only allowed at index 0")
            elif role == "user":
                if previous_role not in {None, "system", "assistant"}:
                    raise ValueError(f"Message {index} user cannot follow role {previous_role!r}")
            elif role == "assistant":
                if previous_role not in {"user", "tool"}:
                    raise ValueError(
                        f"Message {index} assistant cannot follow role {previous_role!r}"
                    )
                call = parse_tool_call(message["content"])
                if call is not None:
                    pending_call = call["id"]
                    if pending_call in call_ids:
                        raise ValueError(f"Message {index} repeats a tool call ID")
                    call_ids.add(pending_call)
            elif role == "tool":
                if pending_call is None or parse_tool_result(message["content"])["id"] != pending_call:
                    raise ValueError(f"Message {index} has no matching tool call")
                pending_call = None
            previous_role = role
        if not any(message["role"] == "user" for message in messages):
            raise ValueError("Conversation must contain at least one user message")

    def _render_chat_segments(
        self,
        conversation,
        *,
        add_generation_prompt=False,
        assistant_prefill_mode="direct",
    ):
        if (
            not isinstance(assistant_prefill_mode, str)
            or assistant_prefill_mode not in _ASSISTANT_PREFILL_MODES
        ):
            raise ValueError("assistant_prefill_mode must be one of: bare, direct, thinking")
        if not isinstance(conversation, dict):
            raise ValueError(f"Conversation must be a dict, got {type(conversation).__name__}")
        unsupported = sorted(set(conversation) - {"messages", "sft_options"})
        if unsupported:
            raise ValueError("Conversation contains unsupported field(s): " + ", ".join(unsupported))
        messages = conversation.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Conversation must contain a non-empty 'messages' list")
        messages = [
            self._normalize_chat_message(message, index) for index, message in enumerate(messages)
        ]
        self._validate_chat_message_sequence(messages)

        segments = []

        def add(kind, text, region):
            if text:
                segments.append((kind, text, region))

        def add_control(token, region):
            atomic_added_tokens = cast(Collection[str], self._atomic_added_tokens)
            if token not in atomic_added_tokens:
                raise RuntimeError(f"Chat template attempted unknown control token {token!r}")
            add("control", token, region)

        def add_thinking_wrapper(reasoning, wrapper_region):
            # Preserve the training-time BPE segment boundaries even for an
            # empty trace; encoding two newlines as one call can merge them.
            add_control("<think>", wrapper_region)
            add("ordinary", "\n", wrapper_region)
            add("payload", reasoning.strip("\n"), "reasoning")
            add("ordinary", "\n", wrapper_region)
            add_control("</think>", wrapper_region)
            add("ordinary", "\n\n", wrapper_region)

        for message in messages:
            role = message["role"]
            header_region = "assistant_header" if role == "assistant" else role
            add_control("<|im_start|>", header_region)
            add("ordinary", f"{role}\n", header_region)
            if role == "assistant":
                content = message["content"]
                region = "assistant_tool_call" if content.startswith(CALL_PREFIX) else "answer"
                reasoning_content = message.get("reasoning_content")
                if reasoning_content is None:
                    reasoning_content = ""
                    if content.startswith("<think>") and content.count("</think>") == 1:
                        before, content = content.split("</think>", 1)
                        reasoning_content = before[len("<think>") :].strip("\n")
                        content = content.lstrip("\n")
                add_thinking_wrapper(reasoning_content, "reasoning_wrapper")
                add("payload", content.lstrip("\n"), region)
                add_control("<|im_end|>", "assistant_ending")
            else:
                add("payload", message["content"], role)
                add_control("<|im_end|>", role)
            add("ordinary", "\n", "separator")

        if add_generation_prompt:
            add_control("<|im_start|>", "prefill")
            add("ordinary", "assistant\n", "prefill")
            if assistant_prefill_mode == "direct":
                add_thinking_wrapper("", "prefill")
            elif assistant_prefill_mode == "thinking":
                add_control("<think>", "prefill")
                add("ordinary", "\n", "prefill")
        return segments

    def _encode_chat_segments(self, segments, *, include_regions=False):
        ids, mask = [], []
        regions = [] if include_regions else None
        encode_special = cast(Callable[[str], int], self.encode_special)
        encode_non_control_text = cast(Callable[[str], list[int]], self._encode_non_control_text)
        for kind, text, region in segments:
            if kind == "control":
                token_ids = [encode_special(text)]
            elif kind in {"ordinary", "payload"}:
                token_ids = encode_non_control_text(text)
            else:
                raise RuntimeError(f"Unknown chat segment kind: {kind!r}")
            ids.extend(token_ids)
            mask.extend([int(region in CHAT_SUPERVISED_REGIONS)] * len(token_ids))
            if regions is not None:
                regions.extend([region] * len(token_ids))
        return (ids, mask, regions) if include_regions else (ids, mask)

    def render_chat(
        self,
        messages,
        *,
        add_generation_prompt=False,
        tokenize=True,
    ):
        """Render project ChatML from plain text messages."""
        segments = self._render_chat_segments(
            {"messages": messages},
            add_generation_prompt=add_generation_prompt,
        )
        if not tokenize:
            return "".join(text for _kind, text, _region in segments)
        return self._encode_chat_segments(segments)[0]

    def render_conversation(self, conversation, max_tokens: int | None = 2048, *, include_regions=False):
        """Render SFT token IDs and mask, optionally with a region for each token."""
        conversation = _chat_payload(conversation)
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer or None")
        sft_options = conversation.get("sft_options", {})
        if not isinstance(sft_options, dict):
            raise ValueError("Conversation 'sft_options' field must be a dict when present")
        truncation_policy = sft_options.get("truncation", "truncate")
        if truncation_policy not in {"truncate", "error"}:
            raise ValueError("sft_options.truncation must be 'truncate' or 'error'")
        segments = self._render_chat_segments(conversation)
        encoded = self._encode_chat_segments(segments, include_regions=include_regions)
        if max_tokens is not None and len(encoded[0]) > max_tokens:
            if truncation_policy == "error":
                source = sft_options.get("source", "conversation")
                raise ValueError(
                    f"{source}: rendered conversation has {len(encoded[0])} tokens, exceeding "
                    f"max_tokens={max_tokens}; shorten/split the trace or raise --max-seq-len"
                )
            raw_messages = conversation.get("messages")
            if not isinstance(raw_messages, list) or not raw_messages:
                raise ValueError("Conversation must contain a non-empty 'messages' list")
            user_indices = [
                index
                for index, message in enumerate(raw_messages)
                if isinstance(message, dict) and message.get("role") == "user"
            ]
            system_message = (
                raw_messages[0]
                if raw_messages
                and isinstance(raw_messages[0], dict)
                and raw_messages[0].get("role") == "system"
                else None
            )
            seen_candidates = set()
            for preserve_system in (True, False):
                for start in user_indices:
                    candidate_messages = list(raw_messages[start:])
                    if preserve_system and system_message is not None and start > 0:
                        candidate_messages.insert(0, system_message)
                    signature = tuple(id(message) for message in candidate_messages)
                    if signature in seen_candidates:
                        continue
                    seen_candidates.add(signature)
                    candidate = copy.deepcopy(conversation)
                    candidate["messages"] = candidate_messages
                    candidate_segments = self._render_chat_segments(candidate)
                    candidate_encoded = self._encode_chat_segments(
                        candidate_segments, include_regions=include_regions,
                    )
                    if len(candidate_encoded[0]) <= max_tokens:
                        return candidate_encoded
            source = sft_options.get("source", "conversation")
            raise ValueError(
                f"{source}: no complete ChatML turn fits max_tokens={max_tokens}; "
                "shorten/split the final turn or raise --max-seq-len"
            )
        return encoded

    def visualize_tokenization(self, ids, mask, with_token_id=False):
        """Visualize the tokenization of render_conversation."""
        red = "\033[91m"
        green = "\033[92m"
        reset = "\033[0m"
        gray = "\033[90m"
        tokens = []
        decode = cast(Callable[[list[int]], str], self.decode)
        for token_id, mask_val in zip(ids, mask, strict=False):
            token_str = decode([token_id])
            color = green if mask_val == 1 else red
            tokens.append(f"{color}{token_str}{reset}")
            if with_token_id:
                tokens.append(f"{gray}({token_id}){reset}")
        return "|".join(tokens)

    def render_for_completion(self, conversation, *, assistant_prefill_mode="direct"):
        """Render a completion prompt with an explicit assistant prefill mode."""
        conversation = copy.deepcopy(_chat_payload(conversation))
        if (
            not isinstance(conversation, dict)
            or "messages" not in conversation
            or not isinstance(conversation["messages"], list)
        ):
            raise ValueError("Conversation must contain a 'messages' list")
        messages = conversation["messages"]
        if not messages:
            raise ValueError("Conversation must contain at least one message")

        if not isinstance(messages[-1], dict):
            raise ValueError("Last message must be a dict")
        if messages[-1].get("role") == "assistant":
            messages.pop()
        elif messages[-1].get("role") not in {"user", "tool"}:
            raise ValueError("Completion messages must end with user, tool, or assistant ground truth")
        if (
            not messages
            or not isinstance(messages[-1], dict)
            or messages[-1].get("role") not in {"user", "tool"}
        ):
            raise ValueError("Completion prompt must end with a retained user or tool message")
        segments = self._render_chat_segments(
            conversation,
            add_generation_prompt=True,
            assistant_prefill_mode=assistant_prefill_mode,
        )
        return self._encode_chat_segments(segments)[0]
