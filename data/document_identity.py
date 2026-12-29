"""Stable source-document identities shared by conversion and training."""

DOCUMENT_FIELDS = ("document_id", "source_document_id", "source_document")
DOCUMENT_COLUMNS = (*DOCUMENT_FIELDS, "agent_metadata")


def canonical_document_id(value, field):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError(f"Invalid {field}")
    return str(value).strip()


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
                yield canonical_document_id(item, field)
