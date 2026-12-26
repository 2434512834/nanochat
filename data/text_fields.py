"""Column selection shared by corpus structure inspection and training conversion."""

from collections.abc import Mapping

from data.text_signals import has_visible_text

_REQUIRED = object()


def valid_names(names):
    return (
        isinstance(names, (list, tuple)) and bool(names)
        and all(isinstance(name, str) and name.strip() for name in names)
        and len(set(names)) == len(names)
    )


def text_fields(options):
    if "text_columns" not in options:
        field = options.get("text_field", "text")
        if not isinstance(field, str) or not field.strip():
            raise ValueError("text_field must be a non-empty string")
        return (field,)
    if "text_field" in options:
        raise ValueError("Choose one of text_field and text_columns")
    fields = options["text_columns"]
    if not valid_names(fields):
        raise ValueError("text_columns must contain distinct, non-empty field names")
    if options.get("record_type") == "dialogue_turns" and len(fields) != 1:
        raise ValueError("dialogue_turns requires a single text_field when the turns are inside an object")
    return fields


def lookup_field(raw, name, missing=_REQUIRED):
    """A literal column named 'doc.body' takes priority over a nested field."""
    if name in raw:
        return raw[name]
    for part in name.split("."):
        if not isinstance(raw, Mapping) or part not in raw:
            if missing is _REQUIRED:
                raise ValueError(f"Missing text field: {name}")
            return missing
        raw = raw[part]
    return raw


def join_text_fields(raw, fields):
    parts = [lookup_field(raw, field) for field in fields]
    if any(part is not None and not isinstance(part, str) for part in parts):
        raise ValueError("Text fields must contain strings")
    return "\n".join(part for part in parts if part is not None and has_visible_text(part))
