"""Strict, content-bound input snapshots for local media experiments."""

import hashlib
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from nanochat.training_routes.admission import read_jsonl_snapshot, required_text


@dataclass(frozen=True)
class Modality:
    name: str
    encoder: type
    reader: Callable
    tasks: tuple[str, ...]


@dataclass(frozen=True)
class Sample:
    inputs: tuple[torch.Tensor, ...]
    label: str | None
    media: tuple[str, ...]

    def batch(self, device):
        return tuple(x.unsqueeze(0).to(device) for x in self.inputs)


class Record:
    def __init__(self, root, fields):
        self.root = root
        self.fields = fields
        self.digests = []

    def field(self, name):
        value = required_text(self.fields.pop(name, None), name)
        value.encode("utf-8")
        return value

    def optional(self, name, default):
        return self.fields.pop(name, default)

    def media(self, name):
        relative = Path(self.field(name))
        path = (self.root / relative).resolve(strict=True)
        if relative.is_absolute() or not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("Media must be a regular file inside the dataset directory")
        with path.open("rb") as stream:
            raw = stream.read(64 * 1024**2 + 1)
        if not raw or len(raw) > 64 * 1024**2:
            raise ValueError("Empty media or file larger than 64 MiB")
        self.digests.append(hashlib.sha256(raw).hexdigest())
        return io.BytesIO(raw)


def load_dataset(spec, data, config, *, supervised=True):
    """Pin small datasets in CPU memory so labels, bytes and tensors cannot drift across epochs."""
    path = Path(data).resolve(strict=True)
    raw = path.read_bytes()
    fingerprint = hashlib.sha256(raw)
    samples = []
    total = 0
    for line, fields in enumerate(read_jsonl_snapshot(raw, path), 1):
        record = Record(path.parent, fields)
        try:
            label = record.field("label") if supervised or "label" in fields else None
            inputs = spec.reader(record, **config)
            if fields:
                raise ValueError(f"Unexpected fields {sorted(fields)}")
            total += sum(t.numel() * t.element_size() for t in inputs)
            if total > 512 * 1024**2:
                raise ValueError("Decoded dataset exceeds the 512 MiB local training budget")
            if any(not x.numel() or not x.isfinite().all() for x in inputs):
                raise ValueError("Empty or nonfinite media features")
        except (ValueError, OSError) as exc:
            raise ValueError(f"{path}:{line} {exc}") from exc
        for digest in record.digests:
            fingerprint.update(bytes.fromhex(digest))
        samples.append(Sample(inputs, label, tuple(record.digests)))
    if not samples:
        raise ValueError("Empty manifest")
    return samples, fingerprint.hexdigest()
