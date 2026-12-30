"""Remove held-out Wikipedia articles involved in a complete near-duplicate scan."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from data.parquet.quality import FULL_SCAN_METHOD, sha256_file
from scripts.prepare_run5_wiki import FILENAME


def quarantine(dataset, corpus, output):
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report_path = dataset / "near_duplicate_report.json"
    scan = json.loads(report_path.read_text(encoding="utf-8"))
    candidate_path = dataset / "near_duplicate_review.jsonl"
    count = sum(split["rows"] for split in manifest["splits"].values())
    if (scan["method"] != FULL_SCAN_METHOD or scan["source_manifest_sha256"] != sha256_file(manifest_path)
            or scan["compared_documents"] != count or scan["review_truncated"]
            or scan["skipped_short"] or scan["skipped_long"]
            or scan["review_candidates_sha256"] != sha256_file(candidate_path)):
        raise ValueError("Quarantine requires an intact, complete candidate scan")
    order = {"train": 0, "val": 1, "test": 2}
    drop = set()
    with candidate_path.open(encoding="utf-8") as stream:
        seen = 0
        for seen, line in enumerate(stream, 1):
            pair = json.loads(line)
            if not pair["cross_split"] or pair["first_split"] == pair["second_split"]:
                raise ValueError("Unexpected same-split candidate")
            side = "first" if order[pair["first_split"]] > order[pair["second_split"]] else "second"
            drop.add(pair[f"{side}_sample_id"])
    if not drop or seen != scan["candidate_pairs"] or seen != scan["review_pairs"]:
        raise ValueError("Missing candidates or nothing to quarantine")

    documents = {}
    for split in ("val", "test"):
        for relative in manifest["splits"][split]["shards"]:
            with pq.ParquetFile(dataset / relative) as parquet:
                for batch in parquet.iter_batches(columns=["sample_id", "source_document_id"], batch_size=8192):
                    for row in batch.to_pylist():
                        if row["sample_id"] in drop:
                            documents[row["sample_id"]] = row["source_document_id"]
    if documents.keys() != drop or any(not value for value in documents.values()):
        raise ValueError("Some pairs cannot be mapped to a held-out document ID")
    ids = set(documents.values())
    output.mkdir(parents=True)
    folder = output / "wiki_canonical"
    folder.mkdir()
    removed = 0
    with corpus.open(encoding="utf-8") as incoming, (folder / FILENAME).open("x", encoding="utf-8") as outgoing:
        for line in incoming:
            if json.loads(line)["doc_id"] in ids:
                removed += 1
            else:
                outgoing.write(line)
    if removed < len(ids):
        raise ValueError("Some held-out document IDs were not found in the canonical corpus")
    receipt = dict(original_manifest_sha256=sha256_file(manifest_path), scan_sha256=sha256_file(report_path),
                   candidates=seen, quarantined_documents=sorted(ids), quarantined_rows=removed,
                   policy="Keep train before val before test; quarantine the lower-priority article in every pair.")
    (output / "quarantine.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    quarantine(args.dataset, args.corpus, args.output)


if __name__ == "__main__":
    main()
