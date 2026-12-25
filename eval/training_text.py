"""Shared training-side text scope for exact and lexical contamination checks."""

from nanochat.training_routes.admission import required_text


def training_texts(row):
    """Keep inventory order, including documents and each individual user turn."""
    texts = []
    for field in ("messages", "prompt", "text"):
        value = row.get(field)
        if value is None:
            continue
        if isinstance(value, str):
            texts.append(required_text(value, field))
            continue
        if not isinstance(value, list):
            raise ValueError(f"Invalid {field}")
        for message in value:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str):
                raise ValueError(f"Invalid message in {field}")
            if message["role"] != "user":
                continue
            content = message.get("content")
            if isinstance(content, list):
                if not all(isinstance(part, dict) for part in content):
                    raise ValueError("Invalid prompt part")
                content = "".join(required_text(part.get("text"), "prompt part") for part in content)
            texts.append(required_text(content, "user prompt"))
    turns = row.get("turns")
    if turns is not None:
        if not isinstance(turns, list):
            raise ValueError("Expected a list of turns")
        texts.extend(required_text(turn, "user turn") for turn in turns[::2])
    if not texts:
        raise ValueError("No auditable training text")
    return texts
