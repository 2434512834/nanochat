"""Read pinned local snapshots. URLs are identifiers only, never network requests."""
import argparse
from dataclasses import dataclass, field
from hashlib import sha256
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin, urlsplit


MAX_BYTES = 2 << 20
VOID = set("area base br col embed hr img input link meta param source track wbr".split())
SKIP = set("script style noscript template svg iframe object nav footer aside form button canvas".split())
BLOCK = set("article main body div section blockquote ol ul p li dl dt dd header figure".split())
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(value):
    return sha256(canonical(value).encode()).hexdigest()


def strict_json(text):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return obj
    value = json.loads(text, object_pairs_hook=unique)
    canonical(value).encode()  # reject nonfinite numbers and unpaired surrogates
    return value


def read_local(path, limit=MAX_BYTES):
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"Size limit exceeded: {path}")
    return raw


def publish(path, payload):
    """No overwrite and no partial result under the final name."""
    path = Path(path)
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def http_url(value):
    if (not isinstance(value, str) or len(value) > 4096
            or any(c.isspace() or ord(c) < 32 or c == "\\" for c in value)):
        raise ValueError("Invalid source URL")
    parsed = urlsplit(value)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None
            or parsed.port == 0):
        raise ValueError("Only HTTP(S) source identities without credentials are supported")
    return value


@dataclass
class Node:
    tag: str
    attrs: dict = field(default_factory=dict)
    children: list = field(default_factory=list)


class Tree(HTMLParser):
    def __init__(self):
        super().__init__()
        self.root = Node("root")
        self.stack = [self.root]
        self.count = 0

    def handle_starttag(self, tag, attrs):
        self.count += 1
        if len(self.stack) > 96 or self.count > 50000:
            raise ValueError("HTML structure exceeds budget")
        if tag in {"p", "li", "tr", "th", "td"} and self.stack[-1].tag == tag:
            self.stack.pop()
        node = Node(tag, {k: v or "" for k, v in attrs})
        self.stack[-1].children.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        for pos in range(len(self.stack) - 1, 0, -1):
            if self.stack[pos].tag == tag:
                del self.stack[pos:]
                break

    def handle_data(self, text):
        self.stack[-1].children.append(text)


def visible(node):
    attrs = node.attrs
    return (node.tag not in SKIP and "hidden" not in attrs and attrs.get("aria-hidden", "").lower() != "true"
            and not re.search(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", attrs.get("style", ""), re.I))


def nodes(node):
    yield node
    for item in node.children:
        if isinstance(item, Node) and visible(item):
            yield from nodes(item)


def chars(node):
    if node.tag == "br":
        return "\n"
    return "".join(x if isinstance(x, str) else chars(x) if visible(x) else "" for x in node.children)


def normal(text):
    return " ".join(text.split())


def extract(text, url, *, plain=False):
    """Offsets are Unicode code point indices in the returned cleaned text, end exclusive."""
    http_url(url)
    tree = Tree()
    if plain:
        lines = []
        for t in text.splitlines():
            if t.strip():
                lines.append(Node("p", children=[t]))
                if len(lines) > 10000:
                    raise ValueError("Too many text blocks")
        tree.root.children.append(Node("body", children=lines))
    else:
        tree.feed(text)
        tree.close()
    all_nodes = list(nodes(tree.root))
    meta = {a.get("property", a.get("name", "")).lower(): normal(a.get("content", ""))
            for a in (n.attrs for n in all_nodes if n.tag == "meta")}
    root = next((x for tag in ("main", "article", "body") for x in all_nodes if x.tag == tag), tree.root)
    body = list(nodes(root))
    title = next((normal(chars(x)) for tag in ("title", "h1") for x in all_nodes
                  if x.tag == tag and normal(chars(x))), "")
    author = meta.get("author") or next((normal(chars(x)) for x in body if x.attrs.get("rel") == "author"), None)
    date = meta.get("article:published_time") or meta.get("date") or next((
        x.attrs.get("datetime") or normal(chars(x)) for x in body if x.tag == "time"), None)
    links = []
    link_chars = 0
    for x in body:
        if x.tag == "a" and x.attrs.get("href"):
            try:
                link = http_url(urljoin(url, x.attrs["href"]))
            except ValueError:
                continue
            label = normal(chars(x))
            link_chars += len(link) + len(label)
            if link_chars > MAX_BYTES:
                raise ValueError("Extracted links exceed budget")
            links.append({"label": label, "url": link})
    blocks, buffer, headings = [], [], []
    explicit = root.tag in {"article", "main"}
    total_chars = 0

    def emit(kind, value, **extra):
        nonlocal total_chars
        if not value.strip():
            return
        total_chars += len(value) + sum(len(s) for _, s in headings)
        if total_chars > MAX_BYTES * 2 or len(blocks) >= 10000:
            raise ValueError("Extracted structure exceeds budget")
        start = blocks[-1]["end"] + 1 if blocks else 0
        blocks.append(dict(kind=kind, section=[s for _, s in headings], start=start,
                           end=start + len(value), text=value, **extra))

    def flush():
        emit("paragraph", normal("".join(buffer)))
        buffer.clear()

    def visit(item):
        if isinstance(item, str):
            buffer.append(item)
            return
        tag = item.tag
        if not visible(item) or tag in {"head", "title"}:
            return
        if tag == "br":
            buffer.append("\n")
            return
        if tag in BLOCK or tag in HEADINGS or tag in {"pre", "table", "img", "figcaption"}:
            flush()
        if tag in HEADINGS:
            level, value = int(tag[1]), normal(chars(item))
            if value:
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, value))
                emit("heading", value)
        elif tag == "pre":
            emit("code", chars(item))
        elif tag == "table":
            for row in nodes(item):
                if row.tag == "tr":
                    cells = [normal(chars(c)) for c in row.children
                             if isinstance(c, Node) and c.tag in {"td", "th"} and visible(c)]
                    if cells:
                        emit("table_row", " | ".join(cells), cells=cells)
                elif row.tag == "caption":
                    emit("table_caption", normal(chars(row)))
        elif tag == "img":
            emit("image_alt", normal(item.attrs.get("alt") or item.attrs.get("title", "")))
        elif tag == "figcaption":
            emit("caption", normal(chars(item)))
        else:
            for child in item.children:
                visit(child)
            if tag in BLOCK:
                flush()

    visit(root)
    flush()
    if not blocks:
        raise ValueError("Empty extracted document")
    cleaned = "\n".join(b["text"] for b in blocks)
    return dict(title=title or meta.get("og:title") or None, author=author, publication_date=date, links=links,
                extraction_confidence="explicit" if explicit or plain else "fallback"), dict(text=cleaned, blocks=blocks)


def collect(manifest, urls=None):
    """The caller chooses a trusted manifest. Page text can never nominate local files."""
    manifest = Path(manifest).resolve()
    base = manifest.parent
    rows = strict_json(read_local(manifest))["sources"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 128:
        raise ValueError("Expected 1..128 sources")
    wanted = set(urls) if urls is not None else None
    result = {"format": 1, "sources": {}, "documents": {}}
    seen_ids, seen_urls, first = set(), set(), {}
    size = 0
    for row in rows:
        sid, url = row["id"], http_url(row["url"])
        if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", sid)
                or sid in seen_ids or url in seen_urls):
            raise ValueError("Invalid or duplicate source ID/URL")
        seen_ids.add(sid)
        seen_urls.add(url)
        if wanted is not None and url not in wanted:
            continue
        path = Path(row["file"])
        resolved = (base / path).resolve()
        if path.is_absolute() or not resolved.is_relative_to(base) or resolved.suffix.lower() not in {
                ".txt", ".html", ".htm", ".md"}:
            raise ValueError("Expected an in-tree HTML or UTF-8 text snapshot")
        raw = read_local(resolved)
        size += len(raw)
        if size > 16 << 20:
            raise ValueError("Snapshot collection exceeds budget")
        digest = sha256(raw).hexdigest()
        if "sha256" in row and row["sha256"] != digest:
            raise ValueError(f"Snapshot changed: {sid}")
        metadata, doc = extract(raw.decode("utf-8-sig"), url, plain=resolved.suffix.lower() in {".txt", ".md"})
        uid = fingerprint(doc)
        result["sources"][sid] = dict(source_id=sid, url=url, document_id=uid, sha256=digest,
                                      duplicate_of=first.get(uid), **metadata)
        result["documents"].setdefault(uid, doc)
        first.setdefault(uid, sid)
    if not result["sources"] or (wanted is not None and wanted - seen_urls):
        raise ValueError("URL missing from offline manifest")
    return result


def locate(collection, ref, quote=None):
    sid, sep, number = ref.partition(".")
    if not sep or not re.fullmatch("[1-9][0-9]{0,5}", number) or sid not in collection["sources"]:
        raise ValueError("Invalid evidence reference")
    source = collection["sources"][sid]
    doc = collection["documents"][source["document_id"]]
    index = int(number) - 1
    if index >= len(doc["blocks"]):
        raise ValueError("Evidence block out of range")
    block = doc["blocks"][index]
    value = block["text"]
    if quote is not None:
        if not quote or value.find(quote) < 0 or value.find(quote) != value.rfind(quote):
            raise ValueError("Evidence quote absent or ambiguous in block")
        value = quote
    start = block["start"] + block["text"].index(value)
    end = start + len(value)
    if doc["text"][start:end] != value:
        raise ValueError("Stale evidence offsets")
    return dict(ref=ref, **{k: v for k, v in source.items() if k != "links"},
                section=block["section"], kind=block["kind"], start=start, end=end, text=value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--url", action="append", help="Exact offline URL identity, repeatable")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    publish(args.output, collect(args.manifest, args.url))


if __name__ == "__main__":
    main()
