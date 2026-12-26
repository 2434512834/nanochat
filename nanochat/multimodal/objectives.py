"""Single-example supervised heads over modality tokens."""

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F


def build_encoder(spec, config):
    if not isinstance(config, dict) or config.get("task") not in spec.tasks:
        raise ValueError(f"{spec.name} requires one of {spec.tasks}")
    try:
        return spec.encoder(**{k: v for k, v in config.items() if k != "task"})
    except TypeError as exc:
        raise ValueError(f"Unknown {spec.name} configuration field") from exc


def vocabulary(task, samples):
    if task in ("asr", "ocr"):
        return ["", *sorted({c for item in samples for c in item.label})]
    return sorted({item.label for item in samples})


class Recognizer(nn.Module):
    def __init__(self, encoder, task, labels):
        super().__init__()
        self.transcribe = task in ("asr", "ocr")
        self.encoder = encoder
        if (
            len(labels) < 2
            or len(labels) != len(set(labels))
            or (self.transcribe and (labels[0] != "" or any(len(c) != 1 for c in labels[1:])))
            or (not self.transcribe and not all(labels))
        ):
            raise ValueError("Expected at least two classes or a CTC alphabet with one blank")
        self.labels = labels
        self.ids = {label: i for i, label in enumerate(labels)}
        self.head = nn.Linear(encoder.width, len(labels))

    def forward(self, *inputs):
        tokens = self.encoder(*inputs)
        return self.head(tokens if self.transcribe else tokens.mean(1))

    def loss(self, logits, target):
        if not self.transcribe:
            return F.cross_entropy(logits, torch.tensor([self.ids[target]], device=logits.device))
        n = len(target)
        available = logits.size(1)
        if not n or n + sum(a == b for a, b in pairwise(target)) > available:
            raise ValueError("Too few time steps for this CTC transcription, including repeats")
        ids = torch.tensor([self.ids[c] for c in target], device=logits.device)
        return F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), ids, [available], [n])

    def decode(self, logits):
        if not logits.isfinite().all():
            raise ValueError("Nonfinite logits")
        prediction = logits[0].argmax(-1)
        if not self.transcribe:
            return self.labels[prediction.item()]
        return "".join(self.labels[i] for i in prediction.unique_consecutive().tolist() if i)


def edit_distance(a, b):
    """Unnormalized character substitutions, insertions and deletions."""
    row = list(range(len(b) + 1))
    for i, c in enumerate(a, 1):
        out = [i]
        for j, other in enumerate(b, 1):
            out.append(min(row[j] + 1, out[-1] + 1, row[j - 1] + (c != other)))
        row = out
    return row[-1]
