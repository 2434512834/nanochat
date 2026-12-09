"""
Small reusable chat helpers shared by CLI and deployment entrypoints.

The Engine works on token ids only. This module owns the chat token protocol:
user/assistant markers, conversation state, and text assembly.
"""

import codecs
from dataclasses import dataclass

from chat.self_consistency import (
    DEFAULT_MIN_AGREEMENT,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    SelfConsistencyResult,
    aggregate_self_consistency,
    validate_self_consistency,
)

DEFAULT_SUMMARY_COMPRESSION_TOKENS = 200
SUMMARY_COMPRESSION_MARGIN_TOKENS = 256
SUMMARY_SYSTEM_PROMPT = (
    "Summarize the earlier conversation for continuing the chat. Preserve concrete "
    "facts, names, numbers, decisions, unresolved tasks, constraints, and user "
    "preferences. Keep it concise, do not invent details, and omit greetings."
)
SUMMARY_MESSAGE_PREFIX = "Earlier conversation summary:\n"


@dataclass
class ChatResponse:
    text: str
    token_ids: list[int]
    prompt_tokens: int = 0
    truncated_tokens: int = 0
    compressed_tokens: int = 0
    summary_tokens: int = 0
    reasoning: dict | None = None
    self_consistency: SelfConsistencyResult | None = None
    completion_tokens: int | None = None


@dataclass
class PromptFit:
    tokens: list[int]
    original_tokens: int
    truncated_tokens: int
    compressed_tokens: int = 0
    summary_tokens: int = 0
    messages: list[dict] | None = None


class _StreamingTokenDecoder:
    """Decode token bytes without emitting replacement text mid-codepoint."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token):
        try:
            token_bytes = self.tokenizer.decode_single_token_bytes(token)
        except (LookupError, ValueError):
            # Structural special tokens are not part of tiktoken's byte ranks.
            # They form a text boundary, so finish any pending ordinary bytes
            # before decoding the special token through the public API.
            prefix = self.finish()
            self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            return prefix + self.tokenizer.decode([token])
        if not isinstance(token_bytes, bytes):
            raise TypeError("decode_single_token_bytes() must return bytes")
        return self._decoder.decode(token_bytes, final=False)

    def finish(self):
        return self._decoder.decode(b"", final=True)


class ChatSession:
    def __init__(self, engine, tokenizer):
        self.engine = engine
        self.tokenizer = tokenizer
        self.assistant_end = tokenizer.get_eos_token_id()
        self.terminal_tokens = set(tokenizer.get_stop_token_ids())
        self.last_prompt_tokens = 0
        self.last_truncated_tokens = 0
        self.last_compressed_tokens = 0
        self.last_summary_tokens = 0
        self.clear()

    def clear(self):
        self.conversation_tokens = []
        self.conversation_messages = []
        self.last_prompt_tokens = 0
        self.last_truncated_tokens = 0
        self.last_compressed_tokens = 0
        self.last_summary_tokens = 0

    def _resolved_stop_tokens(self, stop_token_ids):
        terminal_tokens = set(self.terminal_tokens)
        if stop_token_ids is None:
            return terminal_tokens
        if isinstance(stop_token_ids, bool):
            raise TypeError("stop_token_ids must be an integer, a sequence of integers, or None")
        if isinstance(stop_token_ids, int):
            stop_ids = (int(stop_token_ids),)
        elif isinstance(stop_token_ids, (list, tuple, set, frozenset)):
            stop_ids = stop_token_ids
        else:
            raise TypeError("stop_token_ids must be an integer, a sequence of integers, or None")

        vocab_size = getattr(self.tokenizer, "get_vocab_size", None)
        vocab_size = vocab_size() if callable(vocab_size) else None
        for token_id in stop_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("every stop token id must be an integer")
            if token_id < 0 or (isinstance(vocab_size, int) and token_id >= vocab_size):
                raise ValueError("stop token id is outside vocabulary")
            terminal_tokens.add(token_id)
        return terminal_tokens

    def compact_history(self, *, max_messages=64, max_chars=100_000):
        """Bound persistent Python history while removing only complete old turns."""
        if isinstance(max_messages, bool) or not isinstance(max_messages, int) or max_messages < 2:
            raise ValueError("max_messages must be an integer >= 2")
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 256:
            raise ValueError("max_chars must be an integer >= 256")
        messages = [dict(message) for message in self.conversation_messages]
        prefix = []
        while messages and messages[0].get("role") == "system":
            prefix.append(messages.pop(0))

        def size(rows):
            return sum(len(str(row.get("content", ""))) for row in rows)

        def over_limit():
            rows = prefix + messages
            return len(rows) > max_messages or size(rows) > max_chars

        while over_limit():
            if len(messages) <= 2:
                break
            # Stateful chat history is user/assistant pairs. Removing both
            # keeps the next render on a complete protocol boundary.
            del messages[:2]
        if over_limit():
            # The newest complete turn alone exceeds the configured persistent
            # history budget. Drop it as a unit instead of silently violating
            # the limit or retaining a truncated ChatML turn. The response has
            # already been returned to the caller; only future session context
            # is compacted here.
            messages.clear()
        if over_limit():
            raise ValueError("system message exceeds the configured session history limits")
        self.conversation_messages = prefix + messages
        self.conversation_tokens = []

    def get_model_context_tokens(self):
        model = getattr(self.engine, "model", None)
        config = getattr(model, "config", None)
        value = getattr(config, "sequence_len", None)
        return int(value) if isinstance(value, int) and value > 0 else None

    def fit_prompt_tokens(self, tokens, max_context_tokens=None, max_new_tokens=0):
        tokens = list(tokens)
        if not tokens:
            raise ValueError("prompt tokens must be non-empty")
        model_context_tokens = self.get_model_context_tokens()
        if max_context_tokens is None or max_context_tokens <= 0:
            max_context_tokens = model_context_tokens
        elif model_context_tokens is not None and int(max_context_tokens) > model_context_tokens:
            raise ValueError(
                f"max_context_tokens={int(max_context_tokens)} exceeds model context "
                f"{model_context_tokens}; call model.set_context_length() explicitly before generation"
            )
        if max_context_tokens is None:
            return PromptFit(tokens=tokens, original_tokens=len(tokens), truncated_tokens=0)
        if max_new_tokens is None:
            max_new_tokens = 0
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        # The final sampled token is returned from logits and is not inserted
        # into the KV cache. Match Engine.generate's context contract:
        # prompt_tokens + max_new_tokens - 1 <= context_tokens.
        reserve = max(int(max_new_tokens) - 1, 0)
        prompt_budget = int(max_context_tokens) - reserve
        if prompt_budget < 2:
            raise ValueError(
                "max_context_tokens must leave room for the chat prefix and generated tokens"
            )
        if len(tokens) <= prompt_budget:
            return PromptFit(tokens=tokens, original_tokens=len(tokens), truncated_tokens=0)

        fitted = tokens[-prompt_budget:]
        return PromptFit(
            tokens=fitted,
            original_tokens=len(tokens),
            truncated_tokens=len(tokens) - len(fitted),
        )

    def _encode_summary_text(self, text):
        encode = getattr(self.tokenizer, "encode_ordinary", None)
        if not callable(encode):
            encode = getattr(self.tokenizer, "encode", None)
        if not callable(encode):
            raise TypeError("summary compression requires tokenizer.encode()")
        return list(encode(text))

    def _decode_summary_tokens(self, token_ids):
        decode = getattr(self.tokenizer, "decode", None)
        if not callable(decode):
            raise TypeError("summary compression requires tokenizer.decode()")
        return decode(list(token_ids))

    @staticmethod
    def _message_text(message):
        content = message.get("content", "")
        return content if isinstance(content, str) else str(content)

    def _messages_to_transcript(self, messages):
        rows = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role", "unknown")
            rows.append(f"{role}:\n{self._message_text(message)}")
        return "\n\n".join(rows).strip()

    def _summary_request_messages(self, previous_summary, transcript_chunk, max_summary_tokens):
        sections = [
            f"Write one updated summary in at most {max_summary_tokens} tokens.",
        ]
        if previous_summary:
            sections.append("Existing summary:\n" + previous_summary.strip())
        sections.append("New transcript chunk:\n" + transcript_chunk.strip())
        return [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(sections)},
        ]

    def _generate_summary_chunk(
        self,
        previous_summary,
        transcript_chunk,
        *,
        max_summary_tokens,
        max_context_tokens,
    ):
        prompt_tokens = self.render_messages_for_completion(
            self._summary_request_messages(
                previous_summary,
                transcript_chunk,
                max_summary_tokens,
            )
        )
        prompt_fit = self.fit_prompt_tokens(
            prompt_tokens,
            max_context_tokens=max_context_tokens,
            max_new_tokens=max_summary_tokens,
        )
        rows, _masks = self.engine.generate_batch(
            prompt_fit.tokens,
            num_samples=1,
            max_tokens=max_summary_tokens,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            stop_token_ids=self.terminal_tokens,
        )
        generated = list(rows[0][len(prompt_fit.tokens) :])
        return self._decode_summary_tokens(generated).strip()

    def _summarize_messages(self, messages, *, max_summary_tokens, max_context_tokens):
        if max_summary_tokens <= 0 or not messages:
            return ""
        transcript = self._messages_to_transcript(messages)
        if not transcript:
            return ""
        transcript_tokens = self._encode_summary_text(transcript)
        if not transcript_tokens:
            return ""
        if max_context_tokens is None or max_context_tokens <= 0:
            max_context_tokens = self.get_model_context_tokens()
        if max_context_tokens is None:
            max_context_tokens = max_summary_tokens + SUMMARY_COMPRESSION_MARGIN_TOKENS + 512
        chunk_budget = int(max_context_tokens) - int(max_summary_tokens)
        chunk_budget -= SUMMARY_COMPRESSION_MARGIN_TOKENS
        chunk_budget = max(chunk_budget, 64)
        summary = ""
        for start in range(0, len(transcript_tokens), chunk_budget):
            chunk = self._decode_summary_tokens(transcript_tokens[start : start + chunk_budget])
            summary = self._generate_summary_chunk(
                summary,
                chunk,
                max_summary_tokens=max_summary_tokens,
                max_context_tokens=max_context_tokens,
            )
            if not summary:
                break
        return summary

    def _summary_message(self, summary):
        return {
            "role": "system",
            "content": SUMMARY_MESSAGE_PREFIX + summary.strip(),
        }

    @staticmethod
    def _is_summary_message(message):
        return (
            isinstance(message, dict)
            and message.get("role") == "system"
            and isinstance(message.get("content"), str)
            and message["content"].startswith(SUMMARY_MESSAGE_PREFIX)
        )

    def _prompt_fit_for_messages(
        self,
        messages,
        *,
        original_tokens,
        assistant_prefill_mode,
        summary_tokens,
    ):
        tokens = self.render_messages_for_completion(
            messages,
            assistant_prefill_mode=assistant_prefill_mode,
        )
        removed = max(original_tokens - len(tokens), 0)
        return PromptFit(
            tokens=tokens,
            original_tokens=original_tokens,
            truncated_tokens=removed,
            compressed_tokens=removed,
            summary_tokens=summary_tokens,
            messages=[dict(message) for message in messages],
        )

    def _compress_messages_for_completion(
        self,
        messages,
        *,
        original_tokens,
        prompt_budget,
        max_context_tokens,
        max_summary_tokens,
        assistant_prefill_mode,
    ):
        if max_summary_tokens <= 0:
            return None
        prefix = []
        body_start = 0
        while (
            body_start < len(messages)
            and isinstance(messages[body_start], dict)
            and messages[body_start].get("role") == "system"
            and not self._is_summary_message(messages[body_start])
        ):
            prefix.append(messages[body_start])
            body_start += 1
        user_indices = [
            index
            for index, message in enumerate(messages)
            if isinstance(message, dict) and message.get("role") == "user"
        ]
        if not user_indices:
            return None
        recent_start = user_indices[-1]
        old_messages = list(messages[body_start:recent_start])
        if not old_messages:
            return None

        summary = self._summarize_messages(
            old_messages,
            max_summary_tokens=max_summary_tokens,
            max_context_tokens=max_context_tokens,
        )
        if not summary:
            return None
        summary_token_ids = self._encode_summary_text(summary)

        def build_fit(summary_text):
            compressed_messages = [
                *prefix,
                self._summary_message(summary_text),
                *messages[recent_start:],
            ]
            return self._prompt_fit_for_messages(
                compressed_messages,
                original_tokens=original_tokens,
                assistant_prefill_mode=assistant_prefill_mode,
                summary_tokens=len(self._encode_summary_text(summary_text)),
            )

        fit = build_fit(summary)
        if len(fit.tokens) <= prompt_budget:
            return fit

        low, high = 0, len(summary_token_ids)
        best_fit = None
        while low <= high:
            middle = (low + high) // 2
            cropped_summary = self._decode_summary_tokens(summary_token_ids[:middle])
            candidate = build_fit(cropped_summary)
            if len(candidate.tokens) <= prompt_budget:
                best_fit = candidate
                low = middle + 1
            else:
                high = middle - 1
        return best_fit

    def render_messages_for_completion(
        self,
        messages,
        *,
        assistant_prefill_mode="direct",
    ):
        if (
            not isinstance(assistant_prefill_mode, str)
            or assistant_prefill_mode not in ("direct", "thinking", "bare")
        ):
            raise ValueError(
                "assistant_prefill_mode must be one of: bare, direct, thinking"
            )
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        if not isinstance(messages[-1], dict) or messages[-1].get("role") not in {"user", "tool"}:
            raise ValueError("messages must end with user or tool")
        completion_conversation = {
            "messages": list(messages) + [{"role": "assistant", "content": ""}],
        }
        return self.tokenizer.render_for_completion(
            completion_conversation,
            assistant_prefill_mode=assistant_prefill_mode,
        )

    def render_messages_for_completion_with_budget(
        self,
        messages,
        max_context_tokens=None,
        max_new_tokens=0,
        assistant_prefill_mode="direct",
        summary_compression_tokens=DEFAULT_SUMMARY_COMPRESSION_TOKENS,
    ):
        if (
            isinstance(summary_compression_tokens, bool)
            or not isinstance(summary_compression_tokens, int)
            or summary_compression_tokens < 0
        ):
            raise ValueError("summary_compression_tokens must be a non-negative integer")
        tokens = self.render_messages_for_completion(
            messages,
            assistant_prefill_mode=assistant_prefill_mode,
        )
        raw_fit = self.fit_prompt_tokens(
            tokens,
            max_context_tokens=max_context_tokens,
            max_new_tokens=max_new_tokens,
        )
        if raw_fit.truncated_tokens == 0:
            return raw_fit

        prompt_budget = len(tokens) - raw_fit.truncated_tokens
        original_tokens = len(tokens)
        compressed_fit = self._compress_messages_for_completion(
            messages,
            original_tokens=original_tokens,
            prompt_budget=prompt_budget,
            max_context_tokens=max_context_tokens,
            max_summary_tokens=summary_compression_tokens,
            assistant_prefill_mode=assistant_prefill_mode,
        )
        if compressed_fit is not None:
            return compressed_fit

        system_message = (
            messages[0]
            if isinstance(messages[0], dict) and messages[0].get("role") == "system"
            else None
        )
        user_indices = [
            index
            for index, message in enumerate(messages)
            if isinstance(message, dict) and message.get("role") == "user"
        ]

        # Keep the largest recent suffix that begins at a complete user turn.
        # Re-render every candidate so the prompt always remains valid ChatML.
        for start in user_indices:
            candidate_messages = list(messages[start:])
            if system_message is not None and start > 0:
                candidate_messages.insert(0, system_message)
            try:
                candidate_tokens = self.render_messages_for_completion(
                    candidate_messages,
                    assistant_prefill_mode=assistant_prefill_mode,
                )
            except ValueError:
                continue
            if len(candidate_tokens) <= prompt_budget:
                return PromptFit(
                    tokens=candidate_tokens,
                    original_tokens=original_tokens,
                    truncated_tokens=original_tokens - len(candidate_tokens),
                )

        # If even the final user turn is too large, retain the system message
        # and a suffix of the user's content, then render the protocol again.
        final_message = messages[-1]
        if not isinstance(final_message, dict) or final_message.get("role") != "user":
            raise ValueError(
                "no complete ChatML turn fits the context; shorten the final user message "
                "or raise max_context_tokens"
            )
        content = final_message.get("content", "")
        if not isinstance(content, str):
            raise ValueError("final user content must be text for context truncation")
        prefix = [] if system_message is None else [system_message]
        marker = "[earlier user content truncated]\n"

        def render_cropped(keep_chars):
            tail = content[-keep_chars:] if keep_chars else ""
            cropped_content = (marker + tail) if keep_chars < len(content) else tail
            cropped_message = dict(final_message)
            cropped_message["content"] = cropped_content
            cropped_messages = [*prefix, cropped_message]
            return self.render_messages_for_completion(
                cropped_messages,
                assistant_prefill_mode=assistant_prefill_mode,
            )

        empty_tokens = render_cropped(0)
        if len(empty_tokens) > prompt_budget:
            raise ValueError(
                "system prompt and final-user truncation marker exceed the available context budget"
            )
        low, high = 0, len(content)
        best_tokens = empty_tokens
        while low <= high:
            middle = (low + high) // 2
            candidate_tokens = render_cropped(middle)
            if len(candidate_tokens) <= prompt_budget:
                best_tokens = candidate_tokens
                low = middle + 1
            else:
                high = middle - 1
        return PromptFit(
            tokens=best_tokens,
            original_tokens=original_tokens,
            truncated_tokens=original_tokens - len(best_tokens),
        )

    def stream_reply(
        self,
        prompt,
        max_tokens=256,
        temperature=0.6,
        top_k=50,
        top_p=1.0,
        logits_softcap=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=42,
        max_context_tokens=None,
        summary_compression_tokens=DEFAULT_SUMMARY_COMPRESSION_TOKENS,
        stop_token_ids=None,
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        rollback_tokens = list(self.conversation_tokens)
        rollback_messages = [dict(message) for message in self.conversation_messages]
        rollback_last_prompt_tokens = self.last_prompt_tokens
        rollback_last_truncated_tokens = self.last_truncated_tokens
        rollback_last_compressed_tokens = self.last_compressed_tokens
        rollback_last_summary_tokens = self.last_summary_tokens

        try:
            self.conversation_messages.append({"role": "user", "content": prompt})
            prompt_fit = self.render_messages_for_completion_with_budget(
                self.conversation_messages,
                max_context_tokens=max_context_tokens,
                max_new_tokens=max_tokens,
                summary_compression_tokens=summary_compression_tokens,
            )
            self.conversation_tokens = prompt_fit.tokens
            self.last_prompt_tokens = len(prompt_fit.tokens)
            self.last_truncated_tokens = prompt_fit.truncated_tokens
            self.last_compressed_tokens = prompt_fit.compressed_tokens
            self.last_summary_tokens = prompt_fit.summary_tokens
            if prompt_fit.messages is not None:
                self.conversation_messages = [dict(message) for message in prompt_fit.messages]

            response_tokens = []
            response_text = []
            stream_decoder = _StreamingTokenDecoder(self.tokenizer)
            generate_kwargs = {
                "num_samples": 1,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "logits_softcap": logits_softcap,
                "repetition_penalty": repetition_penalty,
                "presence_penalty": presence_penalty,
                "frequency_penalty": frequency_penalty,
                "seed": seed,
                "stop_token_ids": stop_token_ids,
            }
            stop_tokens = self._resolved_stop_tokens(stop_token_ids)
            for token_column, _token_masks in self.engine.generate(
                self.conversation_tokens, **generate_kwargs
            ):
                raw_token = token_column[0]
                is_terminal = raw_token in stop_tokens
                # Normalize either supported stop id to the ChatML turn terminator.
                token = self.assistant_end if is_terminal else raw_token
                response_tokens.append(token)
                token_text = stream_decoder.finish() if is_terminal else stream_decoder.push(token)
                response_text.append(token_text)
                yield token, token_text
                if is_terminal:
                    break

            if not response_tokens or response_tokens[-1] != self.assistant_end:
                response_tokens.append(self.assistant_end)
                token_text = stream_decoder.finish()
                response_text.append(token_text)
                yield self.assistant_end, token_text
            self.conversation_tokens.extend(response_tokens)
            self.conversation_messages.append(
                {"role": "assistant", "content": "".join(response_text)}
            )
        except BaseException:
            self.conversation_tokens = rollback_tokens
            self.conversation_messages = rollback_messages
            self.last_prompt_tokens = rollback_last_prompt_tokens
            self.last_truncated_tokens = rollback_last_truncated_tokens
            self.last_compressed_tokens = rollback_last_compressed_tokens
            self.last_summary_tokens = rollback_last_summary_tokens
            raise

    def generate_reply(
        self,
        prompt,
        max_tokens=256,
        temperature=0.6,
        top_k=50,
        top_p=1.0,
        logits_softcap=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=42,
        max_context_tokens=None,
        summary_compression_tokens=DEFAULT_SUMMARY_COMPRESSION_TOKENS,
        stop_token_ids=None,
    ):
        response_tokens = []
        response_text = []
        for token, token_text in self.stream_reply(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            logits_softcap=logits_softcap,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            max_context_tokens=max_context_tokens,
            summary_compression_tokens=summary_compression_tokens,
            stop_token_ids=stop_token_ids,
        ):
            response_tokens.append(token)
            response_text.append(token_text)

        return ChatResponse(
            text="".join(response_text),
            token_ids=response_tokens,
            prompt_tokens=self.last_prompt_tokens,
            truncated_tokens=self.last_truncated_tokens,
            compressed_tokens=self.last_compressed_tokens,
            summary_tokens=self.last_summary_tokens,
        )

    def stream_messages(
        self,
        messages,
        max_tokens=256,
        temperature=0.6,
        top_k=50,
        top_p=1.0,
        logits_softcap=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=42,
        max_context_tokens=None,
        prompt_fit=None,
        summary_compression_tokens=DEFAULT_SUMMARY_COMPRESSION_TOKENS,
        stop_token_ids=None,
    ):
        if prompt_fit is None:
            prompt_fit = self.render_messages_for_completion_with_budget(
                messages,
                max_context_tokens=max_context_tokens,
                max_new_tokens=max_tokens,
                summary_compression_tokens=summary_compression_tokens,
            )
        prompt_tokens = prompt_fit.tokens
        self.last_prompt_tokens = len(prompt_tokens)
        self.last_truncated_tokens = prompt_fit.truncated_tokens
        self.last_compressed_tokens = prompt_fit.compressed_tokens
        self.last_summary_tokens = prompt_fit.summary_tokens
        response_tokens = []
        stream_decoder = _StreamingTokenDecoder(self.tokenizer)
        generate_kwargs = {
            "num_samples": 1,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "logits_softcap": logits_softcap,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "seed": seed,
            "stop_token_ids": stop_token_ids,
        }
        stop_tokens = self._resolved_stop_tokens(stop_token_ids)
        generation = self.engine.generate(prompt_tokens, **generate_kwargs)
        try:
            for token_column, _token_masks in generation:
                raw_token = token_column[0]
                is_terminal = raw_token in stop_tokens
                token = self.assistant_end if is_terminal else raw_token
                response_tokens.append(token)
                token_text = stream_decoder.finish() if is_terminal else stream_decoder.push(token)
                yield token, token_text
                if is_terminal:
                    break
        finally:
            close_generation = getattr(generation, "close", None)
            if callable(close_generation):
                close_generation()

        if not response_tokens or response_tokens[-1] != self.assistant_end:
            yield self.assistant_end, stream_decoder.finish()

    def generate_messages_reply(
        self,
        messages,
        max_tokens=256,
        temperature=0.6,
        top_k=50,
        top_p=1.0,
        logits_softcap=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=42,
        max_context_tokens=None,
        prompt_fit=None,
        summary_compression_tokens=DEFAULT_SUMMARY_COMPRESSION_TOKENS,
        stop_token_ids=None,
    ):
        response_tokens = []
        response_text = []
        for token, token_text in self.stream_messages(
            messages,
            prompt_fit=prompt_fit,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            logits_softcap=logits_softcap,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            max_context_tokens=max_context_tokens,
            summary_compression_tokens=summary_compression_tokens,
            stop_token_ids=stop_token_ids,
        ):
            response_tokens.append(token)
            response_text.append(token_text)

        return ChatResponse(
            text="".join(response_text),
            token_ids=response_tokens,
            prompt_tokens=self.last_prompt_tokens,
            truncated_tokens=self.last_truncated_tokens,
            compressed_tokens=self.last_compressed_tokens,
            summary_tokens=self.last_summary_tokens,
        )

    def generate_messages_replies(
        self,
        messages,
        *,
        num_samples=1,
        max_tokens=256,
        temperature=0.6,
        top_k=50,
        top_p=1.0,
        logits_softcap=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=42,
        max_context_tokens=None,
        prompt_fit=None,
        summary_compression_tokens=DEFAULT_SUMMARY_COMPRESSION_TOKENS,
        stop_token_ids=None,
    ):
        """Return independent non-streaming replies without mutating session history."""
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if prompt_fit is None:
            prompt_fit = self.render_messages_for_completion_with_budget(
                messages,
                max_context_tokens=max_context_tokens,
                max_new_tokens=max_tokens,
                summary_compression_tokens=summary_compression_tokens,
            )
        prompt_tokens = prompt_fit.tokens
        self.last_prompt_tokens = len(prompt_tokens)
        self.last_truncated_tokens = prompt_fit.truncated_tokens
        self.last_compressed_tokens = prompt_fit.compressed_tokens
        self.last_summary_tokens = prompt_fit.summary_tokens
        rows, _masks = self.engine.generate_batch(
            prompt_tokens,
            num_samples=num_samples,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            logits_softcap=logits_softcap,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            stop_token_ids=stop_token_ids,
        )
        responses = []
        for row in rows:
            generated = list(row[len(prompt_tokens) :])
            responses.append(
                ChatResponse(
                    text=self.tokenizer.decode(generated),
                    token_ids=generated + [self.assistant_end],
                    prompt_tokens=self.last_prompt_tokens,
                    truncated_tokens=self.last_truncated_tokens,
                    compressed_tokens=self.last_compressed_tokens,
                    summary_tokens=self.last_summary_tokens,
                )
            )
        return responses

    def generate_messages_self_consistent_reply(
        self,
        messages,
        *,
        num_samples=DEFAULT_SAMPLES,
        min_agreement=DEFAULT_MIN_AGREEMENT,
        max_tokens=256,
        temperature=DEFAULT_TEMPERATURE,
        top_k=50,
        seed=DEFAULT_SEED,
        max_context_tokens=None,
        prompt_fit=None,
        summary_compression_tokens=DEFAULT_SUMMARY_COMPRESSION_TOKENS,
        stop_token_ids=None,
        **sampling,
    ):
        """Vote over one batch using a message list without committing a turn."""
        from torch import OutOfMemoryError

        validate_self_consistency(num_samples, min_agreement, temperature)
        stop_tokens = self._resolved_stop_tokens(stop_token_ids)
        if prompt_fit is None:
            prompt_fit = self.render_messages_for_completion_with_budget(
                messages,
                max_context_tokens=max_context_tokens,
                max_new_tokens=max_tokens,
                summary_compression_tokens=summary_compression_tokens,
            )
        prompt_length = len(prompt_fit.tokens)
        try:
            rows, _masks = self.engine.generate_batch(
                list(prompt_fit.tokens),
                num_samples=num_samples,
                include_terminal_tokens=True,
                stop_token_ids=stop_token_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                seed=seed,
                **sampling,
            )
        except OutOfMemoryError as exc:
            raise OutOfMemoryError(
                f"Self-Consistency ran out of memory generating {num_samples} samples. "
                "Reduce the requested sample count, context or completion length."
            ) from exc
        if len(rows) != num_samples:
            raise RuntimeError(f"Self-Consistency requested {num_samples} samples, engine returned {len(rows)}")

        generated = [row[prompt_length:] for row in rows]
        completions = [
            self.tokenizer.decode(tokens[:-1]) if tokens and tokens[-1] in stop_tokens else None
            for tokens in generated
        ]
        vote = aggregate_self_consistency(completions, min_agreement=min_agreement)
        index = vote.selected_index
        return ChatResponse(
            text=completions[index] if index is not None else "",
            token_ids=[*generated[index][:-1], self.assistant_end] if index is not None else [],
            prompt_tokens=prompt_length,
            truncated_tokens=prompt_fit.truncated_tokens,
            compressed_tokens=prompt_fit.compressed_tokens,
            summary_tokens=prompt_fit.summary_tokens,
            self_consistency=vote,
            completion_tokens=sum(map(len, generated)),
        )

    def generate_self_consistent_reply(
        self,
        prompt,
        *,
        num_samples=DEFAULT_SAMPLES,
        min_agreement=DEFAULT_MIN_AGREEMENT,
        temperature=DEFAULT_TEMPERATURE,
        max_tokens=256,
        max_context_tokens=None,
        summary_compression_tokens=DEFAULT_SUMMARY_COMPRESSION_TOKENS,
        **generation,
    ):
        """Generate and commit only the selected turn once the batch succeeds."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        validate_self_consistency(num_samples, min_agreement, temperature)
        messages = [*self.conversation_messages, {"role": "user", "content": prompt}]
        prompt_fit = self.render_messages_for_completion_with_budget(
            messages,
            max_context_tokens=max_context_tokens,
            max_new_tokens=max_tokens,
            summary_compression_tokens=summary_compression_tokens,
        )
        response = self.generate_messages_self_consistent_reply(
            messages,
            prompt_fit=prompt_fit,
            num_samples=num_samples,
            min_agreement=min_agreement,
            temperature=temperature,
            max_tokens=max_tokens,
            **generation,
        )
        if response.self_consistency.selected_index is not None:
            self.conversation_tokens = prompt_fit.tokens + response.token_ids
            self.conversation_messages = [
                *(prompt_fit.messages if prompt_fit.messages is not None else messages),
                {"role": "assistant", "content": response.text},
            ]
            self.last_prompt_tokens = response.prompt_tokens
            self.last_truncated_tokens = response.truncated_tokens
            self.last_compressed_tokens = response.compressed_tokens
            self.last_summary_tokens = response.summary_tokens
        return response


def load_chat_session(source="sft", model_tag=None, step=None, device_type=""):
    from chat.engine import Engine
    from nanochat.common import autodetect_device_type, compute_init
    from nanochat.runtime.checkpoint_manager import load_model

    device_type = autodetect_device_type() if device_type == "" else device_type
    _ddp, _ddp_rank, _ddp_local_rank, _ddp_world_size, device = compute_init(device_type)
    model, tokenizer, meta = load_model(
        source,
        device,
        phase="eval",
        model_tag=model_tag,
        step=step,
        optimize_for_inference=True,
    )
    return ChatSession(Engine(model, tokenizer), tokenizer), meta
