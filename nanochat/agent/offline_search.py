"""Block retrieval for offline Chinese lessons. Trust dates come from the caller."""

from dataclasses import dataclass
from datetime import date
import re
import unicodedata

from advanced_llm import web


def _day(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("Expected YYYY-MM-DD")
    return value


@dataclass(frozen=True)
class Passage:
    ref: str
    text: str
    since: str
    until: str
    official: bool

    def __post_init__(self):
        if (not isinstance(self.ref, str) or not re.fullmatch(r"[A-Za-z][\w-]{0,47}\.[1-9]\d{0,5}", self.ref, re.ASCII)
                or not isinstance(self.text, str) or not self.text.strip()
                or type(self.official) is not bool or _day(self.since) > _day(self.until)):
            raise ValueError("Invalid evidence block or validity window")
        self.text.encode("utf-8")

    def status(self, as_of):
        _day(as_of)
        if not self.official:
            return "未经核实"
        if as_of < self.since:
            return "未生效"
        return "过期" if as_of > self.until else "有效"


def snapshot_passages(collection, policy):
    """Project only allowlisted sources from advanced_llm.web.collect.

    policy maps source IDs to (first valid day, last valid day, official).
    A local page cannot assign itself authority or extend its validity period.
    """
    if not policy:
        raise ValueError("An explicit source policy is required")
    result = []
    for sid, (since, until, official) in policy.items():
        source = collection["sources"][sid]
        if source["duplicate_of"] is not None:
            raise ValueError("A snapshot mirror is not independent evidence")
        doc = collection["documents"][source["document_id"]]
        if web.fingerprint(doc) != source["document_id"]:
            raise ValueError("Changed offline snapshot")
        for i in range(1, len(doc["blocks"]) + 1):
            span = web.locate(collection, f"{sid}.{i}")
            result.append(Passage(span["ref"], span["text"], since, until, official))
    return result


def _normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _terms(query):
    if not isinstance(query, str) or len(query) > 256 or not 1 <= len(query.split()) <= 16:
        raise ValueError("Expected 1..16 keywords in at most 256 characters")
    return set(_normalize(query).split())


def _unique(passages):
    items = list(passages)
    if len({p.ref for p in items}) != len(items):
        raise ValueError("Ambiguous passage references")
    return items


def retrieve(passages, query, *, k=10):
    """Prefer whole keywords and retain partial Chinese bigram matches for reranking."""
    if type(k) is not int or not 1 <= k <= 64:
        raise ValueError("Expected 1..64 hits")
    terms = _terms(query)
    grams = {term[i:i+2] for term in terms for i in range(len(term) - 1)}
    hits = []
    for item in _unique(passages):
        text = _normalize(item.text)
        full = sum(term in text for term in terms)
        partial = sum(gram in text for gram in grams)
        if full or partial:
            hits.append((-full, -partial, item.ref, item))
    return [item for *_, item in sorted(hits)[:k]]


def rerank(passages, query, as_of):
    """Keep complete matches, then order by reliability, recency and block ID."""
    terms = _terms(query)
    _day(as_of)
    precedence = ("有效", "过期", "未生效", "未经核实")

    def key(item):
        return (precedence.index(item.status(as_of)), -date.fromisoformat(item.since).toordinal(), item.ref)

    matches = (p for p in _unique(passages) if all(term in _normalize(p.text) for term in terms))
    return sorted(matches, key=key)
