"""Syntax checks for explicitly selected, complete Python samples."""

import ast
from pathlib import Path

from data.text_signals import has_visible_text

from . import Rule, finding


def _python_syntax(sample):
    messages = sample.messages
    suffix = Path(sample.source_file).suffix.lower()
    # JSON/CSV/Parquet sources can explicitly map a full Python file to text.
    # Physical code formats are never inferred to be Python from their contents.
    if (suffix not in {".py", ".pyi", ".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".parquet", ".txt"}
            or len(messages) != 1 or messages[0].text is None):
        return finding(sample, "python_syntax", "not_applicable")
    text = messages[0].text.removeprefix("\ufeff")
    if len(text) > 256_000 or not has_visible_text(text) or "\0" in text or any("\ud800" <= char <= "\udfff" for char in text):
        return finding(sample, "python_syntax", "not_applicable")
    try:
        ast.parse(text)
    except SyntaxError as error:
        return finding(sample, "python_syntax", "hit", metrics={"code_line": error.lineno})
    except RecursionError:
        return finding(sample, "python_syntax", "not_applicable")
    return finding(sample, "python_syntax", "pass")


PYTHON_SYNTAX = Rule("python_syntax", "Python AST 语法", "common", "2", _python_syntax)
