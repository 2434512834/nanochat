"""Native Chinese documents and optional token windows. Never render chat prompts."""

import re

from data.parquet.quality import raw_hash
from nanochat.training_routes.admission import required_text


DOMAINS = {
    "encyclopedia", "knowledge", "popular_science", "expository", "news", "technical",
    "textbook", "qa", "story", "daily_life", "math", "code_explanation", "factual",
    "bilingual", "long_document",
}


def document(source, record, fields=None):
    """Map source fields without modifying body bytes after text decoding."""
    fields = fields or {}
    if set(fields) - {"document_id", "title", "body", "paragraphs", "metadata"}:
        raise ValueError("Unsupported document fields")
    row = record.raw if isinstance(record.raw, dict) else {"text": record.raw}
    if record.error and record.error != "Missing text field: text":
        raise ValueError(f"{source['path']}:{record.position}: {record.error}")
    title = row.get(fields.get("title", "title"), "")
    if not isinstance(title, str):
        raise ValueError("Expected a string title")
    body = row.get(fields["body"]) if "body" in fields else row.get("body", record.text)
    parts = row.get(fields.get("paragraphs", "paragraphs"))
    if parts is not None:
        if not isinstance(parts, list) or not parts or not all(isinstance(p, str) for p in parts):
            raise ValueError("Expected paragraph strings")
        if body is None:
            body = "\n\n".join(parts)
        else:
            offset = 0
            for part in parts:
                start = body.find(part, offset)
                if start < 0:
                    raise ValueError("Paragraph not in supplied body or out of order")
                offset = start + len(part)
    required_text(body, "document body")
    if parts is None:
        parts = [p for p in re.split(r"(?:\r\n|\r|\n)+", body) if p.strip()]
    identity = row.get(fields.get("document_id", "document_id"), row.get("sample_id"))
    if identity is None:
        identity = raw_hash([source["sha256"], record.position])
    if type(identity) not in (str, int) or not str(identity).strip():
        raise ValueError("Expected document identity")
    metadata = row.get(fields.get("metadata", "metadata"), {})
    if not isinstance(metadata, dict):
        raise ValueError("Expected document metadata")
    return dict(
        document_id=str(identity), title=title, body=body, paragraphs=parts,
        source=source["dataset_id"], source_file=source["path"], source_sha256=source["sha256"],
        source_position=record.position, split=source["split"], domain=source["domain"],
        language=source["language"], quality=source["quality_level"], license=source["license"],
        metadata=metadata, text=(title + "\n\n" if title.strip() else "") + body,
    )


def token_windows(doc, tokenizer, *, window_tokens, overlap_tokens=0, eos="document"):
    """Overlap is read-only context. The last delimiter belongs to the original document."""
    if (type(window_tokens) is not int or type(overlap_tokens) is not int
            or not 0 <= overlap_tokens < window_tokens or window_tokens < 2):
        raise ValueError("Expected a window >= 2 tokens and 0 <= overlap < window")
    if eos == "document":
        # Existing tokenizer uses the same document delimiter as historical endoftext.
        eos = tokenizer.get_bos_token_id()
    elif eos is not None and eos not in tokenizer.get_special_tokens():
        raise ValueError("EOS must be a registered token, 'document', or null")
    ids = tokenizer.encode(doc["text"], append=eos)
    if not ids:
        raise ValueError("Empty tokenized document")
    start = covered = 0
    while covered < len(ids):
        end = min(start + window_tokens, len(ids))
        yield dict(document_id=doc["document_id"], source=doc["source"], split=doc["split"],
                   token_start=start, token_end=end, tokens=ids[start:end],
                   context_tokens=covered - start, document_start=start == 0, document_end=end == len(ids),
                   eos_appended=end == len(ids) and eos is not None)
        covered, start = end, end - overlap_tokens
