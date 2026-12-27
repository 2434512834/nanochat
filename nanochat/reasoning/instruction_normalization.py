"""ISN supervision and single-turn request framing."""

from nanochat.tokenizer import ISN_TOKENS


def phase_id(tokenizer, phase):
    if phase not in ("understand", "execute"):
        raise ValueError("Expected understand or execute instruction_phase")
    if not set(ISN_TOKENS) <= tokenizer.get_special_tokens():
        raise ValueError("ISN needs a checkpoint migrated to tokenizer registry v2")
    return tokenizer.encode_special(f"<|{phase}|>")


def frame(tokenizer, phase):
    special = tokenizer.encode_special
    return ([tokenizer.get_bos_token_id(), phase_id(tokenizer, phase), special("<|user_start|>")],
            [special("<|user_end|>"), special("<|assistant_start|>")])


def supervision_rows(annotation):
    """Expand an already split, human-labelled triple into isolated examples."""
    if not isinstance(annotation, dict) or set(annotation) != {"input", "understanding", "answer"}:
        raise ValueError("Expected input, understanding and answer fields")
    question, meaning, answer = (annotation[k] for k in ("input", "understanding", "answer"))
    if any(not isinstance(text, str) or not text for text in (question, meaning, answer)):
        raise ValueError("Instruction annotations require three nonempty strings")
    for phase, source, target in (("understand", question, meaning), ("execute", meaning, answer)):
        yield {"instruction_phase": phase, "task": phase, "messages": [
            {"role": "user", "content": source}, {"role": "assistant", "content": target},
        ]}
