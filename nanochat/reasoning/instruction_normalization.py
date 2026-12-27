"""ISN supervision and single-turn request framing."""

from data.text_signals import has_visible_text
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


def validate_annotation(annotation):
    if not isinstance(annotation, dict) or set(annotation) != {"input", "understanding", "answer"}:
        raise ValueError("Expected input, understanding and answer fields")
    question, meaning, answer = (annotation[k] for k in ("input", "understanding", "answer"))
    if any(not isinstance(text, str) or not text for text in (question, meaning, answer)):
        raise ValueError("Instruction annotations require three nonempty strings")
    if not has_visible_text(question) or not has_visible_text(meaning):
        raise ValueError("The question and understanding must contain visible text")
    return question, meaning, answer


TASKS = ("direct", "understand", "execute")
ARM_WEIGHTS = {"A": (1., 0., 0.), "B": (0., .5, .5), "C": (.5, .25, .25)}


def supervision_rows(annotation, tasks=("understand", "execute")):
    """Expand an already split, human-labelled triple into isolated examples."""
    question, meaning, answer = validate_annotation(annotation)
    pairs = {"direct": (question, answer), "understand": (question, meaning), "execute": (meaning, answer)}
    for task in tasks:
        source, target = pairs[task]
        row = {"task": task, "messages": [{"role": "user", "content": source},
                                         {"role": "assistant", "content": target}]}
        if task != "direct":
            row["instruction_phase"] = task
        yield row


def validate_partitions(train, dev):
    """Disallow contradictory labels and source/meaning reuse across train and dev."""
    sources = []
    for rows in (train, dev):
        labels = {}
        for row in rows:
            if "instruction_phase" not in row:
                continue
            question, target = (m["content"] for m in row["messages"])
            key = (row["instruction_phase"], question)
            if labels.setdefault(key, target) != target:
                raise ValueError("Conflicting ISN labels for one phase and input")
        sources.append({question for _, question in labels})
    if sources[0] & sources[1]:
        raise ValueError("ISN train/dev input or understanding overlap")
