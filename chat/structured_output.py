"""Bounded schema validation for buffered JSON completions."""

import json
import re

from nanochat.fingerprints import strict_json_loads


class InvalidStructuredCompletion(ValueError):
    """The model generated a completion that cannot be returned as JSON."""


_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}


def _matches_type(value, kind):
    value_type = type(value)
    if kind == "integer":
        return value_type is int or (value_type is float and value.is_integer())
    if kind == "number":
        return value_type in (int, float)
    return value_type is {
        "object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
    }[kind]


def _compile(schema, depth=0):
    if depth > 8 or not isinstance(schema, dict):
        raise ValueError("response_format schema must use objects nested at most 8 levels")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in _TYPES:
        raise ValueError("response_format schema requires a supported scalar type name")
    allowed = {"type", "enum"}
    if kind == "object":
        allowed.update(("properties", "required", "additionalProperties"))
    if kind == "array":
        allowed.add("items")
    if schema.keys() - allowed:
        raise ValueError("response_format schema contains unsupported keywords")
    variants = schema.get("enum")
    if "enum" in schema and (
        kind in {"array", "object"} or not isinstance(variants, list) or not variants
        or not all(_matches_type(value, kind) for value in variants)
    ):
        raise ValueError("response_format enum requires non-empty scalar values of the declared type")
    fields, required, extra, item = {}, (), True, None
    if kind == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        extra = schema.get("additionalProperties", True)
        if (not isinstance(properties, dict) or not isinstance(required, list)
                or not all(isinstance(name, str) and name in properties for name in required)
                or len(set(required)) != len(required) or type(extra) is not bool):
            raise ValueError("invalid response_format object schema")
        fields = {key: _compile(child, depth + 1) for key, child in properties.items()}
    elif kind == "array" and "items" in schema:
        item = _compile(schema["items"], depth + 1)

    def accepts(value):
        if not _matches_type(value, kind):
            return False
        if variants is not None and value not in variants:
            return False
        if kind == "object":
            return (all(key in value for key in required)
                    and (extra or value.keys() <= fields.keys())
                    and all(fields[key](value[key]) for key in value.keys() & fields.keys()))
        if item is not None:
            return all(item(element) for element in value)
        return True

    return accepts


def prepare_response_format(spec):
    if isinstance(spec, dict) and spec in ({"type": "text"}, {"type": "json_object"}):
        if spec["type"] == "text":
            return None
        return "\n\nOutput one JSON object only.", _compile({"type": "object"})
    elif isinstance(spec, dict) and spec.keys() == {"type", "json_schema"} and spec["type"] == "json_schema":
        config = spec["json_schema"]
        if (not isinstance(config, dict) or not {"name", "schema"} <= config.keys()
                or config.keys() - {"name", "schema", "strict"}
                or not isinstance(config["name"], str)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", config["name"])
                or config.get("strict", True) is not True):
            raise ValueError("invalid response_format.json_schema envelope")
        schema = config["schema"]
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError("response_format schema root must declare type object")
    else:
        raise ValueError("unsupported response_format")
    accepts = _compile(schema)
    instruction = "\n\nReturn only JSON matching this schema: "
    return instruction + json.dumps(schema, ensure_ascii=False, separators=(",", ":")), accepts


def validate_structured_completion(text, accepts):
    try:
        value = strict_json_loads(text, source="structured completion")
        if accepts(value):
            return
    except (ValueError, RecursionError):
        pass
    raise InvalidStructuredCompletion("model output failed structured response validation")
