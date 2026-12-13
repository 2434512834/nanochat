"""Synthetic diagnostics for conditional Base performance work (#5, #19, #30).

Run from WSL with ``.venv/bin/python -m scripts.optimization_hotspot_bench``.
This measures the current code paths; it is not a training throughput benchmark.
No result from this script alone justifies changing packing order or attention.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.flash_attention import _segmented_sdpa_attention


class _LengthTokenizer:
    """Deterministic synthetic documents; the text is only a length marker."""

    def get_bos_token_id(self):
        return 0

    def get_vocab_size(self):
        return 256

    def encode(self, texts, *, prepend, num_threads):
        return [[prepend] + [1 + int(text) % 254] * int(text) for text in texts]


def synthetic_lengths(count: int) -> list[int]:
    """Fixed, mixed-length workload with many repeated lengths for tie handling."""
    if count < 1:
        raise ValueError("count must be positive")
    return [2 + ((index * 37 + index // 11 * 13) % 95) for index in range(count)]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_loader(*, device: torch.device, batch_size: int, sequence_len: int,
                     buffer_size: int, measured_batches: int, lengths: list[int]) -> dict:
    """Run the actual Parquet -> tokenizer -> Best-Fit -> H2D generator."""
    with tempfile.TemporaryDirectory(prefix="nanochat-hotspot-") as directory:
        train = Path(directory) / "train"
        train.mkdir()
        pq.write_table(pa.table({"text": [str(length) for length in lengths]}),
                       train / "synthetic.parquet", row_group_size=128)
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            _LengthTokenizer(), batch_size, sequence_len, "train", device=device,
            data_dir=directory, tokenizer_batch_size=128, buffer_size=buffer_size,
            shuffle_seed=7, independent_documents=True, _track_state=False,
            profile_phases=True,
        )
        # Includes all one-time reads and allocation, never used for the mean.
        next(loader)
        elapsed = []
        phase_rows = []
        valid_targets = 0
        _sync(device)
        baseline_bytes = (torch.cuda.memory_allocated(device) if device.type == "cuda" else None)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(measured_batches):
            started = time.perf_counter()
            batch = next(loader)
            _sync(device)
            elapsed.append(time.perf_counter() - started)
            state = batch[2]
            phase_rows.append(state["profile_timing"])
            valid_targets += state["batch_metrics"]["supervised_tokens"]
        phase_means = {name: statistics.mean(row[name] for row in phase_rows)
                       for name in phase_rows[0]}
        loader_mean = statistics.mean(elapsed)
        return {
            "measured_batches": measured_batches,
            "batch_size": batch_size,
            "sequence_len": sequence_len,
            "buffer_size": buffer_size,
            "loader_wall_ms_mean": loader_mean * 1000,
            "loader_wall_ms_stdev": statistics.stdev(elapsed) * 1000 if len(elapsed) > 1 else 0.0,
            "valid_targets_per_second": valid_targets / sum(elapsed),
            "phase_ms_mean": {name: value * 1000 for name, value in phase_means.items()},
            "pack_fraction_of_loader_wall": phase_means["pack_s"] / loader_mean,
            "h2d_fraction_of_loader_wall": phase_means["h2d_s"] / loader_mean,
            "peak_allocated_delta_mib": (
                (torch.cuda.max_memory_allocated(device) - baseline_bytes) / 1024**2
                if device.type == "cuda" else None
            ),
            "peak_allocated_mib": (
                torch.cuda.max_memory_allocated(device) / 1024**2
                if device.type == "cuda" else None
            ),
            "peak_reserved_mib": (
                torch.cuda.max_memory_reserved(device) / 1024**2
                if device.type == "cuda" else None
            ),
        }


def benchmark_packing_operations(*, batch_size: int, sequence_len: int,
                                 buffer_size: int, measured_batches: int,
                                 lengths: list[int]) -> dict:
    """Mirror only the current candidate scan/pop/tensor-write loop, with timers.

    This intentionally excludes tokenizer, Parquet, target Mask and H2D. It is
    diagnostic, not a replacement loader whose outputs may enter training.
    """
    documents = [[1 + (index % 254)] * (length + 1)
                 for index, length in enumerate(lengths)]
    buffer = documents[:buffer_size].copy()
    next_document = buffer_size
    row = torch.empty((batch_size, sequence_len + 1), dtype=torch.long)
    scan_seconds = pop_seconds = tensor_write_seconds = 0.0
    choices = documents_packed = 0
    started_total = time.perf_counter()
    for _ in range(measured_batches):
        for row_idx in range(batch_size):
            position = 0
            while position < sequence_len + 1:
                while len(buffer) < buffer_size:
                    if next_document >= len(documents):
                        next_document = 0
                    buffer.append(documents[next_document])
                    next_document += 1
                remaining = sequence_len + 1 - position
                started = time.perf_counter()
                best_idx, best_len = -1, 0
                for index, document in enumerate(buffer):
                    length = len(document)
                    if length <= remaining and length > best_len:
                        best_idx, best_len = index, length
                if best_idx < 0:
                    best_idx = min(range(len(buffer)), key=lambda i: len(buffer[i]))
                scan_seconds += time.perf_counter() - started
                choices += 1
                started = time.perf_counter()
                document = buffer.pop(best_idx)
                pop_seconds += time.perf_counter() - started
                started = time.perf_counter()
                placed = min(len(document), remaining)
                row[row_idx, position:position + placed] = torch.tensor(
                    document[:placed], dtype=torch.long,
                )
                tensor_write_seconds += time.perf_counter() - started
                position += placed
                documents_packed += 1
    total = time.perf_counter() - started_total
    return {
        "measured_batches": measured_batches,
        "documents_packed": documents_packed,
        "candidate_choices": choices,
        "packing_loop_ms_per_batch": total * 1000 / measured_batches,
        "scan_ms_per_batch": scan_seconds * 1000 / measured_batches,
        "list_pop_ms_per_batch": pop_seconds * 1000 / measured_batches,
        "tensor_build_and_write_ms_per_batch": tensor_write_seconds * 1000 / measured_batches,
        "scan_fraction_of_packing_loop": scan_seconds / total,
        "tensor_fraction_of_packing_loop": tensor_write_seconds / total,
    }


def build_document_mask(document_ids: torch.Tensor, left: int) -> torch.Tensor:
    """The current segmented SDPA Mask formula, isolated for cost measurement."""
    batch_size, sequence_len = document_ids.shape
    positions = torch.arange(sequence_len, device=document_ids.device)
    query_positions, key_positions = positions[:, None], positions[None, :]
    visible = key_positions <= query_positions
    if left >= 0:
        visible = visible & (query_positions - key_positions <= left)
    boundaries = torch.cat((
        torch.zeros((batch_size, 1), dtype=torch.int32, device=document_ids.device),
        (document_ids[:, 1:] != document_ids[:, :-1]).to(torch.int32),
    ), dim=1)
    segments = torch.cumsum(boundaries, dim=1)
    return (visible.unsqueeze(0) &
            (segments[:, :, None] == segments[:, None, :])).unsqueeze(1)


def _time_torch(fn, *, device: torch.device, warmup: int, measured: int) -> dict:
    for _ in range(warmup):
        result = fn()
        del result
    _sync(device)
    baseline = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(measured):
        result = fn()
        del result
    _sync(device)
    elapsed = time.perf_counter() - started
    return {
        "ms_per_call": elapsed * 1000 / measured,
        "peak_allocated_delta_mib": (
            (torch.cuda.max_memory_allocated(device) - baseline) / 1024**2
            if device.type == "cuda" else None
        ),
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / 1024**2
            if device.type == "cuda" else None
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved(device) / 1024**2
            if device.type == "cuda" else None
        ),
    }


def benchmark_attention(*, device: torch.device, batch_size: int,
                        sequence_len: int, measured: int) -> dict:
    """Compare isolated dynamic Mask construction with actual SDPA fwd+bwd."""
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    heads, head_dim = 4, 64
    generator = torch.Generator(device=device).manual_seed(61)
    shape = (batch_size, sequence_len, heads, head_dim)
    q = torch.randn(shape, generator=generator, device=device, dtype=dtype,
                    requires_grad=True)
    k = torch.randn(shape, generator=generator, device=device, dtype=dtype,
                    requires_grad=True)
    v = torch.randn(shape, generator=generator, device=device, dtype=dtype,
                    requires_grad=True)
    document_ids = (torch.arange(sequence_len, device=device) // 37).to(torch.int32)
    document_ids = document_ids.unsqueeze(0).expand(batch_size, -1).contiguous()
    left = max(1, sequence_len // 4 - 1)
    mask_result = _time_torch(lambda: build_document_mask(document_ids, left),
                              device=device, warmup=3, measured=measured)

    def forward_backward():
        output = _segmented_sdpa_attention(q, k, v, document_ids, (left, 0))
        output.float().square().mean().backward()
        q.grad = k.grad = v.grad = None

    attention_result = _time_torch(forward_backward, device=device,
                                   warmup=3, measured=measured)
    return {
        "batch_size": batch_size, "sequence_len": sequence_len,
        "head_count": heads, "head_dim": head_dim, "dtype": str(dtype),
        "left_window": left, "mask_shape": [batch_size, 1, sequence_len, sequence_len],
        "mask_logical_mib": batch_size * sequence_len**2 / 1024**2,
        "mask_only": mask_result,
        "sdpa_forward_backward_including_mask": attention_result,
        "isolated_mask_time_over_full_call": (
            mask_result["ms_per_call"] / attention_result["ms_per_call"]
        ),
        "ratio_note": "isolated timings are diagnostic; their ratio is not an additive training-step share",
    }


def run_benchmarks(*, device: torch.device, measured_batches: int = 12,
                   measured_attention: int = 8, sequence_len: int = 256,
                   batch_size: int = 2, buffer_size: int = 256) -> dict:
    if min(measured_batches, measured_attention, sequence_len, batch_size, buffer_size) < 1:
        raise ValueError("all workload sizes must be positive")
    if sequence_len < 2:
        raise ValueError("sequence_len must be at least 2")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    torch.set_num_threads(1)
    lengths = synthetic_lengths(max(4096, buffer_size + batch_size * measured_batches * 32))
    loader = benchmark_loader(device=device, batch_size=batch_size,
                              sequence_len=sequence_len, buffer_size=buffer_size,
                              measured_batches=measured_batches, lengths=lengths)
    packing = benchmark_packing_operations(batch_size=batch_size,
                                           sequence_len=sequence_len,
                                           buffer_size=buffer_size,
                                           measured_batches=measured_batches,
                                           lengths=lengths)
    attention = benchmark_attention(device=device, batch_size=batch_size,
                                    sequence_len=sequence_len,
                                    measured=measured_attention)
    return {
        "workload": "synthetic; no real tokenizer, corpus, model, compile or full training",
        "device": str(device), "torch_version": torch.__version__,
        "cuda_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "loader": loader, "packing_operation_microbench": packing,
        "segmented_sdpa_microbench": attention,
        "decision": "insufficient_for_training_merge; compare real unprofiled end-to-end runs",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--attention-calls", type=int, default=8)
    parser.add_argument("--sequence-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--buffer-size", type=int, default=256)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = run_benchmarks(device=torch.device(args.device),
                            measured_batches=args.batches,
                            measured_attention=args.attention_calls,
                            sequence_len=args.sequence_len,
                            batch_size=args.batch_size,
                            buffer_size=args.buffer_size)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
