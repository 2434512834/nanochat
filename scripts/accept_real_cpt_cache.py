"""Compare the real CPT loader with cache off, miss, hit, and replayed cursor."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.tokenizer import RustBPETokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mode", choices=("off", "miss", "hit", "resume"), required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    tokenizer = RustBPETokenizer.from_snapshot_bytes(args.tokenizer.read_bytes())
    cursor = (torch.load(args.work / "cursor.pt", weights_only=False)
              if args.mode == "resume" else None)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 1, 1_048_576, "train", tokenizer_threads=4, tokenizer_batch_size=1,
        device="cpu", buffer_size=1, data_dir=args.data, shuffle_seed=19,
        independent_documents=True, reject_cross_split_duplicates=True,
        tokenized_cache_dir=(args.work / "cache" if args.mode != "off" else None),
        resume_state_dict=cursor,
    )
    try:
        x, y, state, document_ids = next(loader)
        digest = hashlib.sha256()
        for tensor in (x, y, document_ids):
            digest.update(tensor.contiguous().numpy().tobytes())
        if args.mode == "miss":
            torch.save(state, args.work / "cursor.pt")
        result = {"mode": args.mode, "tensor_sha256": digest.hexdigest(),
                  "supervised_tokens": int((y != -1).sum()),
                  "document_ids": torch.unique(document_ids).tolist(),
                  "cache_db_count": len(list((args.work / "cache").glob("*.sqlite3"))),
                  "source_document": "Gutenberg 100"}
        print(json.dumps(result))
    finally:
        loader.close()


if __name__ == "__main__":
    main()
