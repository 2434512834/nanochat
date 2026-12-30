"""Record audited BASE batches with the persistent token cache in separate processes."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import torch

from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.dataset_isolation import local_audit_snapshot
from nanochat.tokenizer import RustBPETokenizer


def tensor_digest(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode())
        digest.update(json.dumps(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("off", "miss", "hit", "resume"), required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--isolation-report", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--packing-policy", choices=("obfd", "fifo_bestfit"), default="obfd")
    parser.add_argument("--resume-state", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=4, help="Number of batches in each uninterrupted run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.batches < 4:
        parser.error("--batches must be at least 4")
    if args.mode == "miss" and any(args.cache_dir.glob("*.sqlite3")):
        parser.error("miss mode requires an empty cache directory")
    if args.mode in ("hit", "resume") and not any(args.cache_dir.glob("*.sqlite3")):
        parser.error("hit and resume modes require an existing cache")
    report = json.loads(args.isolation_report.read_text(encoding="utf-8"))
    if not report.get("passed") or not report.get("complete"):
        parser.error("A complete, passing split isolation report is required")
    snapshot = local_audit_snapshot(report, str(args.dataset_path))
    tokenizer = RustBPETokenizer.from_directory(args.tokenizer_dir)
    state = torch.load(args.resume_state, map_location="cpu", weights_only=True) if args.mode == "resume" else None
    started = perf_counter()
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 2, 128, split="train", device="cpu", data_dir=str(args.dataset_path),
        resume_state_dict=state, shuffle_seed=42, independent_documents=True,
        buffer_size=1000, reject_cross_split_duplicates=True, isolation_snapshot=snapshot,
        tokenized_cache_dir=None if args.mode == "off" else str(args.cache_dir),
        track_packed_refs=True, packing_policy=args.packing_policy,
    )
    rows = []
    try:
        for index in range(2 if args.mode == "resume" else args.batches):
            x, y, batch_state, document_ids = next(loader)
            algorithm = batch_state["config"]["packing_algorithm"]
            if args.packing_policy == "obfd" and (algorithm, batch_state["version"]) != ("obfd_window_v1", 3):
                raise ValueError("Cache acceptance did not exercise the OBFD v3 loader")
            rows.append({
                "batch": index, "sha256": tensor_digest(x, y, document_ids),
                "supervised_targets": int((y >= 0).sum().item()),
                "unique_document_ids": int(document_ids.unique().numel()),
                "packing_algorithm": algorithm, "dataloader_version": batch_state["version"],
                "packed_refs": batch_state["packed_refs"],
                "batch_metrics": batch_state["batch_metrics"],
            })
            if args.mode == "miss" and index == 2:
                if args.resume_state.exists():
                    raise FileExistsError(args.resume_state)
                torch.save(batch_state, args.resume_state)
    finally:
        loader.close()
    elapsed = perf_counter() - started
    databases = list(args.cache_dir.glob("*.sqlite3"))
    entries = None
    if len(databases) == 1:
        with sqlite3.connect(databases[0]) as connection:
            entries = connection.execute("SELECT count(*) FROM documents").fetchone()[0]
    result = {"mode": args.mode, "dataset_path": str(args.dataset_path),
              "isolation_passed": True, "batches": rows, "cache_entries": entries,
              "cache_bytes": sum(path.stat().st_size for path in args.cache_dir.glob("*.sqlite3*")),
              "elapsed_seconds": elapsed,
              "supervised_tokens_per_second": sum(row["supervised_targets"] for row in rows) / elapsed}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
