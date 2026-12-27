"""Checkpoint context limits shared by inference and evaluation entry points.

The training length is a conservative fallback, not evidence of long-context
quality. A longer default limit requires both an explicit runtime limit and a
validated length in checkpoint metadata. Candidate lengths are opt-in for
validation jobs and are checked against the loaded model before use.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from nanochat.attention.config import LOCAL


def _positive_length(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class ContextPolicy:
    train_context_len: int
    validated_context_len: int | None
    runtime_max_len: int
    validation_mode: bool = False
    validation_record: Mapping[str, Any] | None = None
    checkpoint_id: str | None = None

    def __post_init__(self) -> None:
        _positive_length(self.train_context_len, "train_context_len")
        _positive_length(self.runtime_max_len, "runtime_max_len")
        if self.validated_context_len is not None:
            _positive_length(self.validated_context_len, "validated_context_len")
        if not self.validation_mode:
            safe_limit = self.validated_context_len or self.train_context_len
            if self.runtime_max_len > safe_limit:
                raise ValueError("runtime_max_len exceeds the conservative or validated context limit")
            if self.runtime_max_len > self.train_context_len and self.validation_record is None:
                raise ValueError("Longer default context requires a bound validation_record")
            if (self.runtime_max_len > self.train_context_len
                    and (not isinstance(self.checkpoint_id, str) or not self.checkpoint_id)):
                raise ValueError("Longer default context requires a checkpoint_id")

    def check_sequence_len(self, length: int, *, model: Any = None, purpose: str = "scoring",
                           physical_length: int | None = None) -> None:
        """Check the product limit and the positions the model must process.

        Scoring processes every token, so its physical length defaults to the
        requested length. Generation may emit its final token without feeding
        it back into the model; its physical length is supplied separately.
        """
        _positive_length(length, f"{purpose} sequence length")
        if physical_length is None:
            physical_length = length
        else:
            _positive_length(physical_length, f"{purpose} processed length")
            if physical_length > length:
                raise ValueError("processed length cannot exceed requested sequence length")
        if length > self.runtime_max_len:
            raise ValueError(
                f"{purpose} requires {length} tokens, above context limit {self.runtime_max_len} "
                f"(train={self.train_context_len}, validated={self.validated_context_len})"
            )
        if length > self.train_context_len and not self.validation_mode:
            self._check_validation_record(model)
        if model is None:
            return
        for buffer_name in ("cos", "sin"):
            buffer = getattr(model, buffer_name, None)
            if buffer is not None:
                capacity = getattr(model, "rotary_capacity", buffer.size(1))
                if physical_length > capacity:
                    raise ValueError(f"{purpose} requires {physical_length} processed tokens, above {buffer_name} capacity {capacity}")
        windows = getattr(model, "window_sizes", None)
        variant = getattr(getattr(model, "config", None), "attention_variant", None)
        if windows and variant not in LOCAL:
            # The final L layer is the full-context anchor of this architecture.
            final_left = windows[-1][0]
            # A left window of N permits N earlier keys plus the current one.
            if final_left >= 0 and physical_length > final_left + 1:
                raise ValueError(
                    f"{purpose} requires {physical_length} processed tokens, above final full-attention window of {final_left + 1} positions"
                )
        kv_max = getattr(model, "kv_cache_max_len", None)
        if kv_max is not None and physical_length > kv_max:
            raise ValueError(f"{purpose} requires {physical_length} processed tokens, above KV cache capacity {kv_max}")
        if self.validation_mode and length > self.train_context_len:
            if getattr(model, "attention_backend", None) is None:
                raise ValueError("Long-context validation requires a configured attention backend")
            if not windows:
                raise ValueError("Long-context validation requires explicit attention window sizes")
            if getattr(model, "cos", None) is None or getattr(model, "sin", None) is None:
                raise ValueError("Long-context validation requires known RoPE capacity")

    def _check_validation_record(self, model: Any) -> None:
        if getattr(model, "qsa_execution_overridden", False):
            raise ValueError("Long-context evidence does not cover the QSA execution override")
        record = self.validation_record
        if record is None or model is None:
            raise ValueError("Longer default context requires a loaded model and validation record")
        protocol = record.get("protocol_version")
        if not isinstance(protocol, str) or not protocol:
            raise ValueError("Long-context validation record requires a protocol_version")
        if record.get("validated_context_len") != self.validated_context_len:
            raise ValueError("Long-context validation record has a different validated length")
        if record.get("checkpoint_id") != self.checkpoint_id:
            raise ValueError("Long-context validation record does not match checkpoint_id")
        windows = getattr(model, "window_sizes", None)
        recorded_windows = record.get("window_sizes")
        if not windows or recorded_windows != [list(window) for window in windows]:
            raise ValueError("Long-context validation record does not match attention windows")
        rope_capacity = record.get("rope_capacity")
        cos = getattr(model, "cos", None)
        sin = getattr(model, "sin", None)
        if (isinstance(rope_capacity, bool) or not isinstance(rope_capacity, int)
                or cos is None or sin is None or cos.size(1) != sin.size(1)
                or getattr(model, "rotary_capacity", cos.size(1)) != rope_capacity):
            raise ValueError("Long-context validation record does not match RoPE capacity")
        if record.get("attention_backend") != getattr(model, "attention_backend", None):
            raise ValueError("Long-context validation record does not match attention backend")

    def check_request(self, prompt_len: int, max_tokens: int, *, model: Any = None) -> None:
        _positive_length(prompt_len, "prompt length")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
            raise ValueError("max_tokens must be a non-negative integer")
        # The product policy counts every emitted token, including a terminal
        # or forced token. The last emitted token is not fed back into the model.
        # A zero-token request still validates its prompt but runs no forward.
        self.check_sequence_len(
            prompt_len + max_tokens, model=model, purpose="generation",
            physical_length=prompt_len + max(max_tokens - 1, 0),
        )


def render_completion_prompt(tokenizer, conversation, context_policy, *,
                             model, max_new_tokens, label):
    """Render the full prompt and reserve the actual generation window."""
    try:
        prompt = tokenizer.render_for_completion(conversation, max_tokens=None)
        context_policy.check_request(len(prompt), max_new_tokens, model=model)
    except ValueError as error:
        raise ValueError(f"{label}: {error}") from error
    return prompt


def resolve_context_policy(
    config: Any,
    metadata: Mapping[str, Any] | None = None,
    *,
    validation_mode: bool = False,
    candidate_max_len: int | None = None,
) -> ContextPolicy:
    """Resolve checkpoint policy; missing validation never raises the default cap.

    ``metadata`` can be the full checkpoint metadata or its ``context_policy``
    mapping. Training entry points should use their own training sequence checks.
    """
    config_len = _positive_length(config.sequence_len, "config.sequence_len")
    if metadata is None:
        data: Mapping[str, Any] = {}
        checkpoint_id = None
    elif not isinstance(metadata, Mapping):
        raise ValueError("context policy metadata must be a mapping")
    else:
        data = metadata.get("context_policy", metadata)
        checkpoint_id = metadata.get("checkpoint_id")
        if not isinstance(data, Mapping):
            raise ValueError("context_policy must be a mapping")
    train_len = _positive_length(data.get("train_context_len", config_len), "train_context_len")
    if train_len != config_len:
        raise ValueError("train_context_len must equal config.sequence_len")
    validated_len = data.get("validated_context_len")
    if validated_len is not None:
        validated_len = _positive_length(validated_len, "validated_context_len")
    record = data.get("validation_record")
    if record is not None and not isinstance(record, Mapping):
        raise ValueError("validation_record must be a mapping")
    if validation_mode:
        if candidate_max_len is None:
            raise ValueError("validation_mode requires candidate_max_len")
        runtime_len = _positive_length(candidate_max_len, "candidate_max_len")
    else:
        # Absence of a record is common for a newly trained checkpoint too.
        safe_limit = validated_len or train_len
        runtime_len = _positive_length(data.get("runtime_max_len", min(train_len, safe_limit)), "runtime_max_len")
        if runtime_len > safe_limit:
            raise ValueError("runtime_max_len requires a matching validated_context_len")
    return ContextPolicy(train_len, validated_len, runtime_len, validation_mode, record, checkpoint_id)
