"""Content identities for supervised conversation targets."""

import hashlib

from nanochat.data_quality.text_cleaning import semantic_text_key
from nanochat.fingerprints import canonical_json_bytes


def supervised_contexts(messages, *, text_key=semantic_text_key):
    """Yield each assistant target with the identity of its preceding history."""
    prefix = hashlib.sha256()
    for message in messages:
        normalized = {"role": message["role"], "content": text_key(message["content"])}
        if "reasoning_content" in message:
            normalized["reasoning_content"] = text_key(message["reasoning_content"])
        payload = canonical_json_bytes(normalized, ensure_ascii=False)
        if message["role"] == "assistant":
            yield prefix.hexdigest(), hashlib.sha256(payload).hexdigest()
        prefix.update(payload + b"\n")
