"""Compare the real CPT loader with cache off, miss, hit, and replayed cursor."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter
from unittest.mock import patch

import torch

from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.tokenized_cache import TokenizedCache
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
from scripts.accept_real_long_context import _dataset_paths, _write_json


def _verify(work):
    reports = {mode: json.loads((work / f"{mode}.json").read_bytes())
               for mode in ("off", "miss", "hit", "resume")}
    off, miss, hit, resume = (reports[mode] for mode in reports)
    equal = (all(report["identity"] == off["identity"] for report in reports.values())
             and off["batches"] == miss["batches"] == hit["batches"]
             and off["batches"][1:] == resume["batches"])
    cold_and_hot = (off["cache"]["database_count"] == off["cache"]["lookup_count"] == 0
                    and miss["cache"]["encoded_count"] > 0
                    and all(report["cache"]["database_count"] == report["cache"]["entries"] == 1
                            for report in (miss, hit, resume))
                    and hit["cache"]["lookup_count"] > 0 and hit["cache"]["encoded_count"] == 0
                    and resume["cache"]["encoded_count"] == 0)
    result = {"passed": equal and cold_and_hot, "exact_batches_and_cursor": equal,
              "verified_cold_and_hot_io": cold_and_hot, "modes": reports}
    _write_json(work / "result.json", result)
    if not result["passed"]:
        raise ValueError(f"OBFD cache/restart differed. See {work / 'result.json'}")
    print(json.dumps(result))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Dataset root with one Train and one Validation shard")
    parser.add_argument("--tokenizer", type=Path, help="Tokenizer snapshot or its directory")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mode", choices=("off", "miss", "hit", "resume", "verify"), required=True)
    parser.add_argument("--length", type=int, default=1_048_576)
    args = parser.parse_args(argv)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.mode == "verify":
        _verify(work)
        return
    if args.data is None or args.tokenizer is None or args.length < 1:
        parser.error("Collection requires --data, --tokenizer and a positive --length")
    output = work / f"{args.mode}.json"
    if output.exists():
        parser.error(f"Evidence already exists: {output}")
    cache_dir = work / "cache"
    cursor_file = work / "cursor.pt"
    databases = list(cache_dir.glob("*.sqlite3"))
    if args.mode in ("off", "miss") and (databases or cursor_file.exists()):
        parser.error("Off and cold modes require an empty cache and no continuation cursor")
    if args.mode in ("hit", "resume") and (len(databases) != 1 or not cursor_file.is_file()):
        parser.error("Hot and continuation modes require the cold cache and cursor")

    tokenizer = (RustBPETokenizer.from_directory(args.tokenizer) if args.tokenizer.is_dir()
                 else RustBPETokenizer.from_snapshot_bytes(args.tokenizer.read_bytes()))
    data, splits = _dataset_paths(args.data)
    identity = {"dataset": splits, "tokenizer_sha256": tokenizer_sha256(tokenizer), "length": args.length}
    cursor = None
    if args.mode in ("hit", "resume"):
        saved = torch.load(cursor_file, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Saved cursor was created with a different dataset, tokenizer or context")
        if args.mode == "resume":
            cursor = saved["state"]

    lookups = encodes = 0
    original_encode = TokenizedCache.encode

    def record_cache(cache, texts, refs, encode):
        nonlocal lookups
        lookups += len(texts)

        def encode_missing(missing, missing_refs):
            nonlocal encodes
            encodes += len(missing)
            return encode(missing, missing_refs)

        return original_encode(cache, texts, refs, encode_missing)

    started = perf_counter()
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 1, args.length, "train", tokenizer_threads=4, tokenizer_batch_size=1,
        device="cpu", buffer_size=1, data_dir=data, shuffle_seed=19,
        independent_documents=True, reject_cross_split_duplicates=True,
        tokenized_cache_dir=cache_dir if args.mode != "off" else None,
        resume_state_dict=cursor, packing_policy="obfd", track_packed_refs=True,
    )
    batches = []
    with patch.object(TokenizedCache, "encode", record_cache):
        try:
            for step in range(2 if cursor is not None else 3):
                x, y, state, document_ids = next(loader)
                if state["version"] != 3 or state["config"]["packing_algorithm"] != "obfd_window_v1":
                    raise ValueError("Real CPT cache acceptance requires OBFD v3")
                supervised = int((y != -1).sum())
                if supervised < 1 or not state["packed_refs"]:
                    raise ValueError("Real CPT loaded no supervised source offsets")
                digest = hashlib.sha256()
                for tensor in (x, y, document_ids):
                    digest.update(tensor.contiguous().numpy().tobytes())
                batches.append({"tensor_sha256": digest.hexdigest(), "supervised_tokens": supervised,
                                "packed_refs": state["packed_refs"], "batch_metrics": state["batch_metrics"],
                                "document_ids": torch.unique(document_ids).tolist(), "epoch": state["epoch"]})
                # The loader pairs each batch with the state before that batch.
                # Saving the second batch's state restarts after the first.
                if args.mode == "miss" and step == 1:
                    temporary = cursor_file.with_suffix(".tmp")
                    torch.save({"identity": identity, "state": state}, temporary)
                    temporary.replace(cursor_file)
        finally:
            loader.close()
    elapsed = perf_counter() - started
    databases = list(cache_dir.glob("*.sqlite3"))
    entries = 0
    for database in databases:
        with sqlite3.connect(database) as db:
            entries += db.execute("SELECT count(*) FROM documents").fetchone()[0]
    result = {"mode": args.mode, "identity": identity, "packing_policy": "obfd_window_v1", "loader_version": 3,
              "batches": batches, "elapsed_seconds": elapsed,
              "effective_tokens_per_second": sum(row["supervised_tokens"] for row in batches) / elapsed,
              "cache": {"database_count": len(databases), "entries": entries, "lookup_count": lookups,
                        "encoded_count": encodes, "bytes": sum(path.stat().st_size for path in databases)}}
    _write_json(output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
