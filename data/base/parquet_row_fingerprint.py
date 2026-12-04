"""Deterministic fingerprints for rows containing Arrow logical scalar types."""

from datetime import date, datetime, time, timedelta
from decimal import Decimal
import hashlib

from nanochat.fingerprints import canonical_json_bytes, canonical_json_sha256


def typed_value(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return ["float", value.hex()]
    if isinstance(value, bytes):
        return ["bytes", value.hex()]
    if isinstance(value, (datetime, date, time)):
        return [type(value).__name__, value.isoformat()]
    if isinstance(value, timedelta):
        return ["timedelta", value.days, value.seconds, value.microseconds]
    if isinstance(value, Decimal):
        return ["decimal", str(value)]
    if isinstance(value, dict):
        return ["struct", [[key, typed_value(item)] for key, item in sorted(value.items())]]
    if isinstance(value, (list, tuple)):
        return ["list" if isinstance(value, list) else "tuple", [typed_value(item) for item in value]]
    raise TypeError(f"unsupported Parquet scalar type: {type(value).__name__}")


def parquet_row_fingerprint(row):
    try:
        return canonical_json_sha256(row)
    except (TypeError, ValueError):
        payload = canonical_json_bytes(typed_value(row))
        return "sha256:" + hashlib.sha256(b"nanochat:arrow-row:v1\0" + payload).hexdigest()
