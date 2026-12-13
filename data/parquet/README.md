# Parquet conversion provenance and quality audit

Run these commands inside WSL with the project's Python environment:

```bash
.venv/bin/python -m data.cli convert --config data/parquet/datasets.example.yaml --dataset-path /path/to/corpora --output-dir /path/to/output
.venv/bin/python -m data.cli verify --dataset-dir /path/to/output/lccc_base
.venv/bin/python -m data.cli verify --dataset-dir /path/to/output/lccc_base --reject-cross-split
.venv/bin/python -m data.cli near-duplicates --dataset-dir /path/to/output/lccc_base --threshold 0.85 --max-docs 1000
.venv/bin/python -m data.cli split-audit --dataset-dir /path/to/output/lccc_base --review-file /path/to/reviewed-pairs.jsonl --output /path/to/split-audit.json
.venv/bin/python -m data.cli quality-summary --output-dir /path/to/output
```

Each output row keeps `text` plus `source_id`, `sample_id`, `source_file`, `source_position`, `domain`, `raw_sha256`, and `normalized_sha256`. Dialogue conversion can additionally keep `turns` with `--preserve-turns`. The existing Base loader selects the `text` column, so these provenance columns do not change the token stream. `source_id` hashes the dataset name and source path relative to its configured root. `sample_id` hashes `source_id` and the source record position; it remains stable across output shard size, worker count, and relocation of the input root if relative source paths are unchanged. Renaming a source or changing record positions changes these IDs.

`raw_sha256` hashes the original source value (canonical JSON for structured values). `normalized_sha256` hashes the exported text after Unicode NFC and newline normalization. The normalization version is recorded in `manifest.json`. Neither hash is a substitute for inspecting collisions caused by an overly broad future normalization rule.

Conversion writes every rejected record to `rejections.jsonl` with its IDs, source position, hashes, all reason codes, and rule observations. It does not include source text. `quality_report.json` counts accepted and rejected records and rejection rules. Readable text is accepted by default. To set explicit thresholds for one domain:

```yaml
domain_quality_rules:
  zh_web:
    max_replacement_ratio: 0.02
    max_control_ratio: 0.01
datasets:
  - name: example
    path: corpus
    domain: zh_web
```

Thresholds are examples, not recommended defaults. Review accepted and rejected samples separately for each domain before using any threshold. A dataset-level `quality_rules` mapping overrides its domain mapping. Supported rules are `min_chars`, `max_chars`, `max_replacement_ratio`, and `max_control_ratio`.

The quality report includes counts by source, split, and domain before rules, after rules, and after exact deduplication. `quality-summary` aggregates multiple converted datasets and reports domain shares at those three stages. `cleaning_fingerprint` is the SHA256 of a canonical description of the normalization version, rule version, domain, thresholds, and exact duplicate policy; changing one changes the fingerprint. Each source file's bytes are hashed separately in the manifest, and their combined `source_fingerprint` identifies the input snapshot. Source hashes are recorded after conversion; keep source files immutable while conversion runs.

`exact_duplicates.jsonl` lists every repeated normalized document hash and whether it crosses a split. It records both sample IDs and whether raw hashes also match. By default, `duplicate_policy: audit` only reports repeats and leaves rows unchanged. Set a dataset's `duplicate_policy` to `drop` to retain one copy, preferring `val`, then `test`, then `train`; removed rows are also written to `rejections.jsonl` with their retained sample ID. Set it to `error_cross_split` to abort publication if cross-split exact repeats exist. A drop that empties a split also aborts publication. Review cross-split repeats and domain proportions before training or evaluation.

`manifest.json` records each shard's SHA256 over the actual Parquet bytes and its size. It also hashes the three audit sidecars. The `verify` command reads every listed shard and sidecar, rejects unexpected Parquet files, and compares hashes. `--reject-cross-split` makes a nonzero cross-split exact duplicate count a failing gate. This detects accidental changes after conversion; it is not an authenticity guarantee if an actor can modify both data and manifest.

`near-duplicates` is an optional pilot based on character 5-gram Jaccard similarity. It refuses more than 1000 eligible documents by default, skips very short or long documents, writes a bounded review list, and never removes data. Inspect labeled candidate and noncandidate samples before choosing a production near-duplicate method or threshold.

For source documents, dialogues, or question families that must stay together, set `group_field` to a nonempty field in each source record. Conversion hashes that field as `group_id` and assigns every member of the group to the same split. With explicit `split_files`, `split-audit` flags a group found in multiple splits. Accepted rows missing the configured group field fail conversion. Existing datasets without group IDs cannot pass the full split audit.

`split-audit` verifies all listed Parquet bytes, counts exact and group conflicts, and checks the near-duplicate candidate file against its source manifest. Copy cross-split rows from `near_duplicate_review.jsonl` to a separate review JSONL and add `"decision": "distinct"` or `"decision": "leakage"` to each row. A leakage finding fails the audit; revise the split plan, publish a new converted version, and rerun review. The audit passes only when the group field is complete, the near pilot skipped no records or candidate pairs, and all cross-split candidates were reviewed as distinct. For large corpora the bounded pilot cannot certify full coverage, so the report remains `needs_review` and must not be described as complete decontamination.

Use `convert --reuse-existing` to rehash the original source files, verify every output shard, and check the conversion fingerprint before reusing a published version. A changed source file, setting, or output fails closed. To rebuild, use `convert --rebuild --output-dir /path/to/new-version`; the command never overwrites the prior version.

## Verifiable small tasks and tokenizer measurements

```bash
.venv/bin/python -m data.verifiable_tasks --output-dir /path/to/new-tasks --train-per-task 1000 --dev-per-task 100 --test-per-task 100 --seed 42
.venv/bin/python -m scripts.tok_train --dataset-path /path/to/converted --output-dir /path/to/new-tokenizer --seed 42 --quota-field domain --quotas-json /path/to/quotas.json
.venv/bin/python -m scripts.tok_benchmark --tokenizer-dir /path/to/new-tokenizer --samples-jsonl /path/to/held-out-slices.jsonl --output /path/to/new-report.json
```

Task JSONL rows include the full input, exact answer, template family, group ID, generator version, seed, and sample ID. Entity alphabets, three-digit operand ranges, and template families are disjoint across train/dev/test; an answer checker runs before publication. Use only the train file for training. The tokenizer manifest binds source bytes, sampling settings, package versions, snapshot and output hashes. Repeating the same command reuses a matching snapshot; `--retrain` requires a new `--output-dir`. The benchmark accepts held-out `category`/`text` JSONL rows, checks round trips, and reports per-category compression and in-memory CPU encoding rates across thread and batch settings. Its built-in slices are a small regression probe, not a release corpus.

## Optional offline Token ID cache

Build this only for a frozen converted corpus and a frozen NanoChat tokenizer:

```bash
.venv/bin/python -m data.cli token-cache-build --dataset-dir /path/to/output/lccc_base --tokenizer-dir /path/to/tokenizer --output-dir /path/to/token-cache/lccc_base
.venv/bin/python -m data.cli token-cache-verify --cache-dir /path/to/token-cache/lccc_base --dataset-dir /path/to/output/lccc_base --tokenizer-dir /path/to/tokenizer
.venv/bin/python -m data.cli token-cache-benchmark --cache-dir /path/to/token-cache/lccc_base --dataset-dir /path/to/output/lccc_base --tokenizer-dir /path/to/tokenizer --repeats 3
```

The builder verifies the converted corpus first, then applies exactly `tokenizer.encode(text, prepend=bos_token_id)` to each document. It writes one little-endian uint32 Token ID file per input Parquet shard and a matching JSONL document index with sample/source IDs, origin, domain, normalized text hash, Token offset, and Token length. No EOS token is appended. The cache manifest records the source manifest byte hash, its source and cleaning fingerprints, the tokenizer's canonical snapshot SHA256, BOS ID, encoding versions, every cache file's byte hash and size, and split/document/Token counts. Construction publishes atomically; an existing cache directory is never overwritten. `token-cache-verify` checks all bytes and rejects changes to the corpus manifest, Tokenizer, cache format, and cleaning version. Rebuild after any such change.

This is an optional artifact format. The Base training loader still reads Parquet and tokenizes online. The benchmark measures only the CPU read and encode stage versus reading cached Token ID bytes; it does not measure Packing, GPU wait, or end-to-end training. A training loader must preserve document order, distributed partitioning, Packing semantics, and resume state before it can use this cache.
