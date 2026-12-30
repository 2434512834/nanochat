"""Stable source-document identities shared by conversion and training."""

import json
import re

from data.session_identity import SESSION_FIELDS


DOCUMENT_FIELDS = ("document_id", "source_document_id", "source_document")
SCOPE_FIELDS = ("source_namespace", "dataset_id", "source_id")
DOCUMENT_COLUMNS = (*DOCUMENT_FIELDS, *SCOPE_FIELDS, "agent_metadata")
CORE_LINEAGE = {"group_id": "group", "parent_id": "sample", "sample_id": "sample",
                "semantic_cluster": "semantic_cluster"}
SESSION_LINEAGE = {**dict.fromkeys(SESSION_FIELDS, "conversation"), "family_id": "group",
                   "counterfactual_group": "group", "counterfactual_group_id": "group",
                   "problem_id": "problem_id"}
LINEAGE_COLUMNS = (*DOCUMENT_COLUMNS, *CORE_LINEAGE, *SESSION_LINEAGE)
IDENTITY_VERSION = "source-scoped-lineage-v1"


def canonical_document_id(value, field):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError(f"Invalid {field}")
    return str(value).strip()


def identity_value(row, field, value, *, parent=None):
    value = canonical_document_id(value, field)
    if re.fullmatch(r"[0-9a-f]{64}", value):
        return value  # An existing digest already has a global identity.
    for record in (row, parent):
        if record is None:
            continue
        for key in SCOPE_FIELDS:
            if record.get(key) is not None:
                namespace = canonical_document_id(record[key], key)
                return "local:" + json.dumps([namespace, value], ensure_ascii=False, separators=(",", ":"))
    return value  # Historical rows without a namespace retain their global aliases.


def document_ids(row):
    """Yield all declared source identities, including derived Agent sources."""
    for record in (row, row.get("agent_metadata")):
        if record is None:
            continue
        if not isinstance(record, dict):
            raise ValueError("Invalid agent_metadata")
        for field in DOCUMENT_FIELDS:
            value = record.get(field)
            if value is None:
                continue
            values = value if field == "source_document" and isinstance(value, list) else (value,)
            for item in values:
                yield identity_value(record, field, item, parent=row)


def lineage_keys(row, *, extended=True):
    keys = {("document", value) for value in document_ids(row)}
    fields = CORE_LINEAGE | SESSION_LINEAGE if extended else CORE_LINEAGE
    for field, kind in fields.items():
        if row.get(field) is not None:
            keys.add((kind, identity_value(row, field, row[field])))
    return keys
