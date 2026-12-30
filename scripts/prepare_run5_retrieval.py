"""Extract frozen Wikipedia background documents from distinct validated splits."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.parquet.quality import sha256_file
from nanochat.tokenizer import RustBPETokenizer


def backgrounds(dataset, tokenizer, out):
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    groups = {"train": ("train", "fixed"), "val": ("dev",), "test": ("held", "test")}
    out.mkdir(parents=True)
    records = {}
    seen = set()
    for split, names in groups.items():
        names = iter(names)
        name = next(names)
        for file in manifest["splits"][split]["shards"]:
            shard = dataset / file
            with pq.ParquetFile(shard) as source:
                for batch in source.iter_batches(batch_size=128, columns=["text", "source_document_id",
                                                                        "normalized_sha256"]):
                    for row in batch.to_pylist():
                        if row["normalized_sha256"] in seen or len(tokenizer.encode(row["text"])) < 256:
                            continue
                        seen.add(row["normalized_sha256"])
                        path = out / f"{name}.parquet"
                        pq.write_table(pa.Table.from_pylist([row]), path)
                        records[name] = {key: value for key, value in row.items() if key != "text"}
                        records[name].update(split=split, source_shard=file, sha256=sha256_file(path))
                        name = next(names, None)
                        if name is None:
                            break
                    if name is None:
                        break
            if name is None:
                break
        if name is not None:
            raise ValueError(f"Not enough independent Wikipedia articles in {split}")
    result = {"dataset_manifest_sha256": sha256_file(manifest_path), "documents": records}
    (out / "backgrounds.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    backgrounds(args.dataset, RustBPETokenizer.from_directory(args.tokenizer), args.output)


if __name__ == "__main__":
    main()
