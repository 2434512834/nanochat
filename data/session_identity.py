"""Content identities for isolation only. Never use these strings as training text."""

import hashlib
import json
import unicodedata


SESSION_VERSION = "nfkc-casefold-no-whitespace-turns-v1"
SESSION_FIELDS = ("session_id", "conversation_id", "episode_id", "message_tree_id")


def compact_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Expected session text")
    value = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    if not value:
        raise ValueError("Empty session text")
    return value


def compact_hash(text: str) -> str:
    return hashlib.sha256(compact_text(text).encode("utf-8")).hexdigest()


def session_hash(turns: list[str]) -> str:
    """Preserve turn order and boundaries even when a turn itself contains newlines."""
    if not isinstance(turns, list) or not turns:
        raise ValueError("Expected a nonempty list of turns")
    payload = json.dumps([compact_text(t) for t in turns], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def session_keys(text: str, pairs):
    """Compare rendered documents, individual questions and entire conversations.

    Share one namespace for a flat document and a structured QA transcript.
    Keep boundary-aware keys separate for within-split deduplication.
    """
    document = compact_hash(text)
    keys = {("compact", document)}
    if pairs:
        turns = [value for pair in pairs for value in pair]
        keys.add(("session", session_hash(turns)))
        keys.add(("compact", compact_hash("\n".join(turns))))
        for question, answer in pairs:
            keys.add(("compact_prompt", compact_hash(question)))
            keys.add(("compact", compact_hash(question + "\n" + answer)))
    else:
        keys.add(("compact_prompt", document))
    return keys
