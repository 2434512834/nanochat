"""Inspect one local record without rewriting its training content."""

import ast
import math
import re
import unicodedata
from collections import Counter
from decimal import Decimal

from data.parquet.quality import evaluate_quality, validate_quality_rules
from data.session_identity import SESSION_FIELDS
from data.text_signals import has_visible_text
from nanochat.chat_protocol import validate_chat_fields, validate_chat_structure
from nanochat.training_routes.admission import required_text


ORIGINS = {"REAL", "SYNTHETIC", "TEMPLATE", "DISTILLED", "HUMAN_REVIEWED", "MIXED", "UNKNOWN"}
LONG_TYPES = {"native_document", "continuous_dialogue", "related_documents",
              "constructed_dependency", "concatenated", "unknown"}
GROUPS = {
    "id": "sample_id", "sample_id": "sample_id", "parent_id": "sample_id",
    "group_id": "group", "counterfactual_group": "group", "counterfactual_group_id": "group",
    **dict.fromkeys(SESSION_FIELDS, "conversation"),
    "document_id": "document", "source_document": "document",
    "source_document_id": "document", "code_source": "code_source", "problem_id": "problem_id",
    "semantic_cluster": "semantic_cluster", "template": "template", "template_id": "template",
    "template_family": "template", "operations": "operations", "task_combination": "operations",
    "entities": "entities", "entity_combination": "entities", "graph_signature": "logic",
    "seed": "seed", "generation_seed": "seed", "operands": "operands", "source_string": "copy",
}
STRICT = {"sample_id", "document", "raw", "normalized", "sample", "dialogue", "prompt",
          "normalized_prompt", "qa", "group", "conversation", "task_group",
          "semantic_cluster", "file", "problem_id", "code_source", "copy"}
SESSION_KEYS = {"compact", "session", "compact_prompt"}
STRUCTURAL = {"invalid_format", "invalid_encoding", "invalid_unicode", "invalid_number",
              "invalid_messages", "invalid_role", "invalid_order", "empty_text", "empty_answer",
              "invalid_metadata", "invalid_split", "missing_group", "invalid_counts", "zero_supervision"}
SIGNALS = {
    "html": r"(?i)<(?:script|iframe|html|style|body|div|br|a)\b[^>]*>",
    "mojibake": r"锟斤拷|烫烫烫|Ã.|Â |â€",
    "advertising": r"(?i)加微信|点击领取|扫码领|限时优惠|buy now|free shipping",
    "possible_sensitive": r"(?i)\b[\w.+-]+@[\w.-]+\.\w+\b|(?<!\d)1[3-9]\d{9}(?!\d)|"
                          r"(?i:password|api[_-]?key|密码)\s*[:=]\s*\S+",
}


def configuration(options):
    defaults = {
        "policy": "report_only", "reject": [], "block_cross": [], "task_groups": {},
        "session_isolation": False,
        "rules": {"min_chars": 2, "max_chars": 100_000, "max_control_ratio": 0,
                  "max_replacement_ratio": 0},
        "max_digit_ratio": .8, "max_punctuation_ratio": .6, "min_han_ratio": 0.,
        "repeat_chars": 12, "fragment_chars": 96, "answer_min_chars": 12,
        "examples": 20, "near_method": "prefix", "near_threshold": .85,
        "semantic_model": None, "semantic_threshold": .95, "max_candidates": 10_000_000,
    }
    if options is None:
        options = {}
    if not isinstance(options, dict) or set(options) - defaults.keys():
        raise ValueError(f"Unknown quality options, allowed names are {sorted(defaults)}")
    c = defaults | options
    if type(c["session_isolation"]) is not bool:
        raise ValueError("session_isolation must be a boolean")
    c["rules"] = validate_quality_rules(c["rules"])
    for key in ("repeat_chars", "fragment_chars", "answer_min_chars", "examples", "max_candidates"):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f"Expected positive integer {key}")
    for key in ("max_digit_ratio", "max_punctuation_ratio", "min_han_ratio",
                "near_threshold", "semantic_threshold"):
        if type(c[key]) not in (int, float) or not 0 <= c[key] <= 1:
            raise ValueError(f"Expected a ratio in [0, 1] for {key}")
    if not c["near_threshold"] or c["near_method"] not in ("prefix", "lsh", "off"):
        raise ValueError("Expected near_threshold > 0 and near_method prefix, lsh or off")
    if c["semantic_model"] is not None:
        required_text(c["semantic_model"], "semantic_model")
    if c["policy"] not in ("report_only", "quarantine", "filter"):
        raise ValueError("Unknown output policy")
    names = set(GROUPS.values()) | STRICT | {"paragraph", "fragment", "near", "semantic",
                                            "gold_in_prompt", "reward_prompt"}
    if c["session_isolation"]:
        names.update(SESSION_KEYS)
    flags = set(SIGNALS) | STRUCTURAL | {
        "empty_answer", "repeated_chars", "repeated_paragraph", "identical_qa", "digit_ratio",
        "punctuation_ratio", "language_ratio", "python_syntax", "max_chars", "min_chars",
        "max_control_ratio", "max_replacement_ratio", "gold_in_prompt",
        "unknown_long_type", "concatenated", "required_text_columns",
    } | {"duplicate_" + name for name in names - {"gold_in_prompt"}}
    for key, choices in (("reject", flags), ("block_cross", names)):
        if (not isinstance(c[key], list) or not all(isinstance(v, str) for v in c[key])
                or set(c[key]) - choices):
            raise ValueError(f"Invalid {key}, choose from {sorted(choices)}")
    if not isinstance(c["task_groups"], dict):
        raise ValueError("task_groups must map tasks to required fields")
    for task, fields in c["task_groups"].items():
        required_text(task, "task")
        if (not isinstance(fields, list) or not fields
                or not all(isinstance(k, str) and k.strip() for k in fields)):
            raise ValueError("Expected a nonempty list of task grouping fields")
    return c


def split_name(value):
    split = required_text(value, "split").lower()
    split = {"val": "validation", "valid": "validation", "sealed": "sealed_test"}.get(split, split)
    if split not in ("train", "dev", "validation", "test", "ood", "sealed_test"):
        raise ValueError(f"Unknown split {value}")
    return split


def invalid_value(value):
    """Reject malformed metadata too, e.g. escaped surrogates in unused JSON fields."""
    if isinstance(value, dict):
        for key, v in value.items():
            if issue := invalid_value(key) or invalid_value(v):
                return issue
    elif isinstance(value, (list, tuple)):
        for v in value:
            if issue := invalid_value(v):
                return issue
    elif isinstance(value, str) and re.search(r"[\ud800-\udfff]", value):
        return "invalid_unicode"
    elif isinstance(value, Decimal) and not value.is_finite():
        return "invalid_number"
    elif isinstance(value, float) and not math.isfinite(value):
        return "invalid_number"
    return None


def _message_text(value):
    if isinstance(value, list) and all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in value):
        return "".join(p["text"] for p in value)
    return value if isinstance(value, str) else ""


def content(row, text, issues):
    """Return the training text and user/assistant pairs, retaining every turn."""
    if "messages" in row:
        try:
            messages = validate_chat_fields(row)
        except ValueError:
            issues.add("invalid_messages")
            return "", []
        turns = [(m.get("role"), _message_text(m.get("content"))) for m in messages]
    elif "turns" in row:
        if not isinstance(row["turns"], list):
            issues.add("invalid_messages")
            return "", []
        turns = [("assistant" if i % 2 else "user", _message_text(t)) for i, t in enumerate(row["turns"])]
    elif "prompt" in row or "question" in row:
        prompt = row.get("prompt", row.get("question"))
        if isinstance(prompt, list):
            turns = [(t.get("role"), _message_text(t.get("content"))) for t in prompt if isinstance(t, dict)]
            if len(turns) != len(prompt):
                issues.add("invalid_messages")
        else:
            turns = [("user", _message_text(prompt))]
        answer = row.get("response", row.get("answer", row.get("chosen", row.get("gold"))))
        turns.append(("assistant", _message_text(answer)))
    else:
        value = text if text is not None else row.get("text")
        return (value if isinstance(value, str) else ""), []
    pairs, parts = [], []
    expected = "user"
    for role, value in turns:
        if role not in ("user", "assistant", "system"):
            issues.add("invalid_role")
        if not has_visible_text(value):
            issues.add("empty_answer" if role == "assistant" else "empty_text")
        if role == "system" and not pairs and expected == "user":
            parts.append(value)
            continue
        if role != expected:
            issues.add("invalid_order")
        if role == "assistant" and parts:
            pairs.append((parts[-1], value))
            if parts[-1] == value:
                issues.add("identical_qa")
        parts.append(value)
        expected = "assistant" if role == "user" else "user"
    if not pairs:
        issues.add("empty_answer")
    if "messages" in row and not issues & STRUCTURAL:
        try:
            validate_chat_structure(row)
        except ValueError:
            issues.add("invalid_messages")
    return "\n".join(parts), pairs


def signals(text, c, issues, *, row=None):
    issues.update(item["rule_id"] for item in evaluate_quality(text, c["rules"], raw=row))
    for name, pattern in SIGNALS.items():
        if re.search(pattern, text):
            issues.add(name)
    if c["repeat_chars"] <= len(text) and re.search(r"(.)\1{" + str(c["repeat_chars"] - 1) + ",}", text):
        issues.add("repeated_chars")
    histogram = Counter(text)
    length = len(text)
    digits = sum(n for ch, n in histogram.items() if ch.isdigit())
    punctuation = sum(n for ch, n in histogram.items() if unicodedata.category(ch).startswith("P"))
    han = sum(n for ch, n in histogram.items() if "\u3400" <= ch <= "\u9fff")
    if digits / length > c["max_digit_ratio"]:
        issues.add("digit_ratio")
    if punctuation / length > c["max_punctuation_ratio"]:
        issues.add("punctuation_ratio")
    if han / length < c["min_han_ratio"]:
        issues.add("language_ratio")
    paragraphs = [p for p in text.splitlines() if p.strip()]
    if len(set(paragraphs)) != len(paragraphs):
        issues.add("repeated_paragraph")
    entropy = -math.fsum((n / length) * math.log2(n / length) for n in histogram.values())
    return paragraphs, dict(characters=length, han=han, digits=digits, punctuation=punctuation,
                            char_entropy_sum=entropy, distinct_char_ratio_sum=len(histogram) / length)


def python_stats(text, row, issues, add_unique):
    """Parse Python only. Never import, compile or execute corpus tests."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        issues.add("python_syntax")
        return dict(programs=1, invalid_programs=1, characters=len(text))
    nodes = list(ast.walk(tree))
    functions = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for fn in functions:
        add_unique("functions", ast.dump(fn))
    add_unique("structures", [type(n).__name__ for n in nodes])
    tests = any(isinstance(n, ast.Assert) for n in nodes) or any(f.name.startswith("test_") for f in functions)
    return dict(programs=1, valid_programs=1, characters=len(text), functions=len(functions),
                with_tests=int(bool(row.get("tests")) or tests))
