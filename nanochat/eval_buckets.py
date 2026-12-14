"""Per-document attribution for Base BPB evaluation.

The packing trace stores document positions in the unshifted ``T+1`` row.
Target ``y[:, j]`` is row position ``j+1``, so a document placed at ``start``
owns target indices ``[start-1, start+placed_tokens-1)`` after clipping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.distributed as dist


DEFAULT_LENGTH_EDGES_BYTES = (256, 1024, 4096, 16384)
NLL_REL_TOL = 1e-10
NLL_ABS_TOL = 1e-6


def validate_length_edges(edges) -> tuple[int, ...]:
    edges = tuple(edges)
    if (not edges or any(type(edge) is not int or edge <= 0 for edge in edges)
            or tuple(sorted(set(edges))) != edges):
        raise ValueError("length edges must be increasing positive byte counts")
    return edges


def length_bucket(byte_length: int, edges=DEFAULT_LENGTH_EDGES_BYTES) -> str:
    edges = validate_length_edges(edges)
    lower = 0
    for upper in edges:
        if byte_length < upper:
            return f"{lower}-{upper - 1}"
        lower = upper
    return f"{lower}+"


class _RawDocumentLookup:
    """Read frozen Parquet text and optional labels only in the grouped eval path."""

    def __init__(self, language_map=None):
        self.language_map = language_map or {}
        if (not isinstance(self.language_map, dict)
                or any(not isinstance(key, str) or not isinstance(value, str) or not value
                       for key, value in self.language_map.items())):
            raise ValueError("language map must be a mapping of source_id to language label")
        self._cached_key = None
        self._cached_rows = None

    def get(self, packed_ref: dict) -> tuple[int, str, str]:
        ref = packed_ref.get("ref")
        if (not isinstance(ref, (list, tuple)) or len(ref) != 4
                or type(ref[2]) is not int or type(ref[3]) is not int
                or ref[2] < 0 or ref[3] < 0):
            raise ValueError("packed document reference has no valid Parquet row position")
        file = Path(packed_ref["file"])
        key = str(file), ref[2]
        if key != self._cached_key:
            with pq.ParquetFile(file) as parquet_file:
                available = set(parquet_file.schema_arrow.names)
                if "text" not in available:
                    raise ValueError(f"Parquet source has no text column: {file}")
                columns = [name for name in ("text", "source_id", "domain", "language")
                           if name in available]
                rows = parquet_file.read_row_group(ref[2], columns=columns).to_pylist()
            self._cached_key, self._cached_rows = key, rows
        try:
            row = self._cached_rows[ref[3]]
        except IndexError as error:
            raise ValueError(f"Parquet row is missing for {ref!r} in {file}") from error
        text = row["text"]
        if not isinstance(text, str):
            raise ValueError(f"Parquet text must be a string for {ref!r} in {file}")
        source_id = row.get("source_id") or packed_ref.get("source_id")
        language = row.get("language") or self.language_map.get(source_id) or "unknown"
        domain = row.get("domain") or packed_ref.get("domain") or "unknown"
        if not isinstance(language, str) or not language:
            language = "unknown"
        if not isinstance(domain, str) or not domain:
            domain = "unknown"
        return len(text.encode("utf-8")), language, domain


def target_owners(packed_refs: list[dict], shape: tuple[int, int]) -> torch.Tensor:
    """Return one document index per shifted target position, or -1 for gaps."""
    batch_size, sequence_len = shape
    owners = torch.full(shape, -1, dtype=torch.int64)
    for index, item in enumerate(packed_refs):
        row = item.get("row")
        start = item.get("start")
        placed = item.get("placed_tokens")
        if (type(row) is not int or type(start) is not int or type(placed) is not int
                or not 0 <= row < batch_size or not 0 <= start <= sequence_len
                or not 1 <= placed <= sequence_len + 1 - start):
            raise ValueError(f"invalid packed document interval: {item!r}")
        lower = max(0, start - 1)
        upper = min(sequence_len, start + placed - 1)
        if (owners[row, lower:upper] >= 0).any():
            raise ValueError("packed document target intervals overlap")
        owners[row, lower:upper] = index
    return owners


@dataclass
class _Counter:
    nll_nats: float = 0.0
    scored_bytes: int = 0
    target_count: int = 0
    sample_count: int = 0
    observed_documents: int = 0
    packing_cropped_documents: int = 0
    documents_started: int = 0

    def add_document(self, nats: float, byte_count: int, target_count: int, cropped: bool, started: bool):
        self.nll_nats += nats
        self.scored_bytes += byte_count
        self.target_count += target_count
        self.sample_count += int(byte_count > 0)
        self.observed_documents += 1
        self.packing_cropped_documents += int(cropped)
        self.documents_started += int(started)

    def merge(self, other: "_Counter"):
        self.nll_nats += other.nll_nats
        self.scored_bytes += other.scored_bytes
        self.target_count += other.target_count
        self.sample_count += other.sample_count
        self.observed_documents += other.observed_documents
        self.packing_cropped_documents += other.packing_cropped_documents
        self.documents_started += other.documents_started

    def report(self) -> dict:
        return {
            "bpb": self.nll_nats / (math.log(2) * self.scored_bytes)
            if self.scored_bytes else None,
            "nll_nats": self.nll_nats,
            "scored_bytes": self.scored_bytes,
            "target_count": self.target_count,
            "sample_count": self.sample_count,
            "observed_documents": self.observed_documents,
            "documents_started": self.documents_started,
            "packing_cropped_documents": self.packing_cropped_documents,
            "packing_crop_ratio": self.packing_cropped_documents / self.observed_documents
            if self.observed_documents else None,
        }


def _merge_partials(partials: list[dict]) -> dict:
    merged = {"overall": _Counter(),
              "dimensions": {"length": {}, "language": {}, "domain": {}},
              "max_batches": 0,
              "direct_nll_nats": 0.0, "direct_scored_bytes": 0,
              "direct_target_count": 0}
    for partial in partials:
        merged["overall"].merge(partial["overall"])
        merged["max_batches"] = max(merged["max_batches"], partial["batches"])
        merged["direct_nll_nats"] += partial["direct_nll_nats"]
        merged["direct_scored_bytes"] += partial["direct_scored_bytes"]
        merged["direct_target_count"] += partial["direct_target_count"]
        for dimension, buckets in partial["dimensions"].items():
            for label, counter in buckets.items():
                merged["dimensions"][dimension].setdefault(label, _Counter()).merge(counter)
    overall = merged["overall"]
    for name in ("scored_bytes", "target_count"):
        if getattr(overall, name) != merged[f"direct_{name}"]:
            raise ValueError(f"Grouped BPB attribution lost score-bearing {name}")
    if not math.isclose(overall.nll_nats, merged["direct_nll_nats"],
                        rel_tol=NLL_REL_TOL, abs_tol=NLL_ABS_TOL):
        raise ValueError("Grouped BPB attribution lost score-bearing NLL")
    for dimension, buckets in merged["dimensions"].items():
        for name in ("scored_bytes", "target_count", "sample_count",
                     "observed_documents", "packing_cropped_documents", "documents_started"):
            if sum(getattr(bucket, name) for bucket in buckets.values()) != getattr(overall, name):
                raise ValueError(f"Grouped BPB {dimension} {name} does not match overall")
        if not math.isclose(sum(bucket.nll_nats for bucket in buckets.values()), overall.nll_nats,
                            rel_tol=NLL_REL_TOL, abs_tol=NLL_ABS_TOL):
            raise ValueError(f"Grouped BPB {dimension} NLL does not match overall")
    return merged


def _evaluate_grouped_local(model, batches, steps, token_bytes, *,
                            reset_document_positions, language_map, length_edges):
    """Run the local model/data path without distributed collectives."""
    raw_documents = _RawDocumentLookup(language_map)
    token_bytes_cpu = token_bytes.detach().to(device="cpu", dtype=torch.int64)
    local = {"overall": _Counter(),
             "dimensions": {"length": {}, "language": {}, "domain": {}},
             "batches": 0,
             "direct_nll_nats": 0.0, "direct_scored_bytes": 0,
             "direct_target_count": 0}
    batch_iter = iter(batches)
    for _ in range(steps):
        batch = next(batch_iter, None)
        if batch is None:
            break
        local["batches"] += 1
        if len(batch) == 3:
            x, y, state = batch
            document_ids = None
        elif len(batch) == 4:
            x, y, state, document_ids = batch
        else:
            raise ValueError("Grouped BPB requires stateful batches with packed_refs")
        if reset_document_positions and document_ids is None:
            raise ValueError("RoPE position reset requires document IDs")
        packed_refs = state.get("packed_refs")
        if not isinstance(packed_refs, list):
            raise ValueError("Grouped BPB requires track_packed_refs=True")
        owners = target_owners(packed_refs, tuple(y.shape))
        raw_infos = [raw_documents.get(packed_ref) for packed_ref in packed_refs]
        kwargs = {"loss_reduction": "none"}
        if document_ids is not None:
            kwargs["document_ids"] = document_ids
        if reset_document_positions:
            kwargs["reset_document_positions"] = True
        losses = model(x, y, **kwargs).reshape_as(y).detach().to("cpu", dtype=torch.float64)
        targets = y.detach().to("cpu", dtype=torch.int64)
        valid = targets >= 0
        safe_targets = torch.where(valid, targets, 0)
        byte_lengths = torch.where(valid, token_bytes_cpu[safe_targets], 0)
        scored = byte_lengths > 0
        if not torch.isfinite(losses[scored]).all():
            raise ValueError("Grouped BPB encountered nonfinite score-bearing NLL")
        if (owners[scored] < 0).any():
            raise ValueError("Grouped BPB found a score-bearing target without a source document")
        indices = owners[scored]
        nats = losses[scored]
        scored_bytes = byte_lengths[scored]
        local["direct_nll_nats"] += float(nats.sum(dtype=torch.float64).item())
        local["direct_scored_bytes"] += int(scored_bytes.sum().item())
        local["direct_target_count"] += int(indices.numel())
        document_nats = torch.zeros(len(packed_refs), dtype=torch.float64)
        document_bytes = torch.zeros(len(packed_refs), dtype=torch.int64)
        document_targets = torch.bincount(indices, minlength=len(packed_refs))
        document_nats.scatter_add_(0, indices, nats)
        document_bytes.scatter_add_(0, indices, scored_bytes)
        for index, packed_ref in enumerate(packed_refs):
            length_bytes, language, domain = raw_infos[index]
            labels = {"length": length_bucket(length_bytes, length_edges),
                      "language": language, "domain": domain}
            values = (float(document_nats[index].item()), int(document_bytes[index].item()),
                      int(document_targets[index].item()), bool(packed_ref.get("cropped_tokens", 0)),
                      packed_ref.get("document_offset", 1) == 1)
            local["overall"].add_document(*values)
            for dimension, label in labels.items():
                local["dimensions"][dimension].setdefault(label, _Counter()).add_document(*values)
    return local


@torch.no_grad()
def evaluate_grouped_bpb(model, batches, steps: int, token_bytes: torch.Tensor, *,
                         reset_document_positions=False, language_map=None,
                         length_edges=DEFAULT_LENGTH_EDGES_BYTES) -> dict:
    """Evaluate BPB by frozen original text length, language, and domain.

    Each rank runs its local loader/model path without per-batch collectives.
    A safe local failure is gathered once before bucket reduction, so a corrupt
    row or a failed CPU model call does not strand another rank in a collective.
    CUDA RuntimeError/OOM aborts the process; the launcher must stop its group.

    ``sample_count`` counts packed document exposures with score-bearing text.
    ``observed_documents`` also includes documents whose targets contribute zero
    bytes. The packing crop ratio excludes tokenizer or preprocessing rejection.
    """
    local = None
    local_exception = None
    try:
        if steps <= 0:
            raise ValueError("Grouped BPB requires at least one batch")
        length_edges = validate_length_edges(length_edges)
        local = _evaluate_grouped_local(
            model, batches, steps, token_bytes,
            reset_document_positions=reset_document_positions,
            language_map=language_map, length_edges=length_edges,
        )
    except Exception as error:
        # After an arbitrary CUDA runtime error, collective calls on this
        # process may be unsafe. Exit and let torchrun terminate its peers.
        if token_bytes.device.type == "cuda" and isinstance(error, RuntimeError):
            raise
        local_exception = error
    rank_error = (f"{type(local_exception).__name__}: {local_exception}"
                  if local_exception is not None else None)
    rank_errors = [rank_error]
    if dist.is_initialized() and dist.get_world_size() > 1:
        rank_errors = [None] * dist.get_world_size()
        dist.all_gather_object(rank_errors, rank_error)
    if any(rank_errors):
        raise ValueError(f"Grouped BPB local evaluation failed by rank: {rank_errors}") from local_exception
    partials = [local]
    if dist.is_initialized() and dist.get_world_size() > 1:
        partials = [None] * dist.get_world_size()
        dist.all_gather_object(partials, local)
    merged = _merge_partials(partials)
    if merged["overall"].scored_bytes <= 0:
        raise ValueError("Grouped BPB has zero valid target bytes across all ranks")
    ordered_length_labels = [length_bucket(lower, length_edges) for lower in (0, *length_edges)]
    for label in ordered_length_labels:
        merged["dimensions"]["length"].setdefault(label, _Counter())
    return {
        "protocol_version": 1,
        "length_unit": "original_utf8_bytes",
        "length_edges_bytes": list(length_edges),
        "sample_count_unit": "packed_document_exposures_with_scored_bytes",
        "truncation_scope": "packing_crop_only; documents over configured limits are rejected before packing",
        "max_batches": merged["max_batches"],
        "nll_tolerance": {"relative": NLL_REL_TOL, "absolute": NLL_ABS_TOL},
        "overall": merged["overall"].report(),
        "dimensions": {
            dimension: {
                label: buckets[label].report()
                for label in (ordered_length_labels if dimension == "length" else sorted(buckets))
                if label in buckets
            }
            for dimension, buckets in merged["dimensions"].items()
        },
    }
