"""Map prompt-relative Python character offsets through the actual chat tokenizer."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from .admission import parse_training_row, prompt_key, required_text
from .evidence import Link


@dataclass(frozen=True)
class Example:
    prefix: list[int]
    answer: list[int]
    links: tuple[Link, ...]
    group: str
    task: str


def encode(row, tokenizer, layers, limit):
    prompt = required_text(row.get("prompt"), "prompt")
    answer = required_text(row.get("answer"), "answer")
    group = required_text(row.get("group"), "group")
    task = required_text(row.get("task"), "task")
    if set(row) - {"group", "task", "prompt", "answer", "links"}:
        raise ValueError("Unexpected field in evidence example")
    prefix = tokenizer.render_next_turn(prompt)
    body = tokenizer.encode(prompt)
    start = prefix.index(tokenizer.encode_special("<|user_start|>")) + 1
    if prefix[start:start+len(body)] != body or start+len(body) != len(prefix)-2:
        raise ValueError("Cannot bind user message to chat prefix")
    reply = tokenizer.encode(answer) + [tokenizer.encode_special("<|assistant_end|>")]
    if len(prefix)+len(reply)-1 > limit:
        raise ValueError("Example exceeds context, truncation would invalidate spans")
    raw = bytearray()
    boundaries = [0]
    for token in body:
        raw.extend(tokenizer.decode_single_token_bytes(token))
        boundaries.append(len(raw))
    if raw != prompt.encode("utf8"):
        raise ValueError("Tokenizer changed the original text")
    offsets = [0]
    for char in prompt:
        offsets.append(offsets[-1]+len(char.encode("utf8")))
    links = []
    annotations = row.get("links", [])
    if not isinstance(annotations, list):
        raise ValueError("Expected a list of evidence links")
    for span in annotations:
        if not isinstance(span, dict) or set(span) != {"kind", "start", "end", "query"}:
            raise ValueError("Expected kind/start/end/query")
        a, b, q = span["start"], span["end"], span["query"]
        if (type(a) is not int or type(b) is not int or not 0 <= a < b <= len(prompt)
                or q is not None and (type(q) is not int or not b <= q < len(prompt))):
            raise ValueError("Evidence must be a past nonempty character span")
        if span["kind"] not in ("entity", "answer"):
            raise ValueError("Unknown evidence kind")
        # Cover whole overlapping BPE tokens, including split UTF-8 code points.
        lo = start + bisect_right(boundaries, offsets[a])-1
        hi = start + bisect_left(boundaries, offsets[b])
        query = len(prefix)-1 if q is None else start + bisect_left(boundaries, offsets[q+1])-1
        if hi > query:
            raise ValueError("Evidence and query share a BPE token")
        links.append(Link(0 if span["kind"] == "entity" else layers-1, 0, 0, query, lo, hi))
    if len({(e.layer, e.head, e.query) for e in links}) != len(links):
        raise ValueError("Ambiguous evidence query")
    return Example(prefix, reply, tuple(links), group, task)


def align_copy(example):
    """Bind next-token predictions to the corresponding source, never to a reply token."""
    aligned = []
    for link in example.links:
        if link.layer == 0:
            aligned.append(link)
            continue
        if (link.query != len(example.prefix)-1
                or example.prefix[link.start:link.end] != example.answer[:-1]):
            raise ValueError("Copy requires an exact token match for the entire answer at assistant start")
        for i, pos in enumerate(range(link.start, link.end)):
            aligned.append(replace(link, query=link.query+i, start=pos, end=pos+1))
    return replace(example, links=tuple(aligned))


def load_splits(directory, tokenizer, layers, limit, *, copy=False):
    from hashlib import sha256
    seen, splits, hashes = {}, {}, {}
    for name in ("train", "dev", "test"):
        data = (directory / (name + ".jsonl")).read_bytes()
        hashes[name] = sha256(data).hexdigest()
        samples = splits[name] = []
        for number, line in enumerate(data.decode("utf8").splitlines(), 1):
            try:
                row = parse_training_row(line)
                ex = encode(row, tokenizer, layers, limit)
                if copy and name == "train":
                    ex = align_copy(ex)
                for key in (("group", ex.group), ("prompt", prompt_key(row["prompt"])),
                            ("tokens", tuple(ex.prefix))):
                    if seen.setdefault(key, name) != name:
                        raise ValueError("Cross-split group or prompt")
                samples.append(ex)
            except ValueError as exc:
                raise ValueError(f"{name}:{number}: {exc}") from exc
        if not samples:
            raise ValueError(f"Empty {name} split")
    return splits, hashes


def selected_link(link, mode):
    return (mode == "links" or mode == "target" and link.layer > 0
            or mode == "entity" and link.layer == 0)


def batch(examples, device, mode):
    import torch
    if mode not in ("plain", "target", "entity", "links"):
        raise ValueError("Unknown evidence mode")
    length = max(len(x.prefix)+len(x.answer)-1 for x in examples)
    ids, labels, links = [], [], []
    for i, x in enumerate(examples):
        seq = x.prefix + x.answer[:-1]
        pad = length - len(seq)
        ids.append(seq + [0]*pad)
        labels.append([-1]*(len(x.prefix)-1) + x.answer + [-1]*pad)
        links.extend(replace(e, row=i) for e in x.links if selected_link(e, mode))
    return torch.tensor(ids, device=device), torch.tensor(labels, device=device), links
