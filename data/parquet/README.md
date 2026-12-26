# Parquet conversion provenance and quality audit

## Optional split checks and decoded text cache

Conversion defaults to `duplicate_policy: audit`. Use `duplicate_policy: error_cross_split` to stop publication when normalized text occurs in multiple splits of a dataset. Repeats within one split remain in the output.

Base training defaults to no decoded text cache. The experimental `--row-group-cache-mib 64` option budgets approximately 64 MiB of decoded text per rank. Resume inherits the saved budget and starts with an empty cache. Cache counters are local to the loader lifetime and summed across ranks for logging.

## Base training prefetch

Linux CUDA training enables CPU prefetch automatically when eventfd is available.
Use `--no-prefetch` for synchronous loading or `--prefetch` for an explicit request.
Validation keeps its finite loader. Each local rank has one CPU worker. It tokenizes
and packs original Parquet documents into an anonymous shared-memory byte ring.
The combined ring capacity is 80% of the lower of visible RAM and the cgroup limit.
Pages are populated on demand, so training starts after the first batch. The producer
checks available memory every 32 batches. Below 20% free it drains outstanding
records before reclaiming pages and limits production to one outstanding batch.
Leave room for the training process, other jobs, and per-worker allocations outside
the ring. CUDA uses a dedicated copy stream and pinned staging tensors.

Checkpoints store the consumer's next unconsumed batch replay state, including
document references and partial offsets. Prefetched records are disposable.
Resume uses the original unchanged dataset and checkpoint tokenizer to regenerate
the same batches. A hard kill can only resume from the last published checkpoint.
Historical offline-cache bindings are retained solely as identity metadata on
resume when the original source manifests match. No offline cache files are read.

Tokenizer sampling policy v2 uses the smaller of the document cap and remaining source/global budgets before choosing a random window. Retraining can produce a different vocabulary. Use the original bound snapshot when resuming existing runs.

Use the [structure preview and synthetic fixtures](../data_auditor/README.md) to identify text fields and turn boundaries before setting quality rules. For a `.json` file containing one independent document per line, set `json_layout: lines` in both input configurations. The default document reader validates the entire JSON file, including metadata outside `records_path`. A record with more than 512 nested containers is rejected. An unterminated CSV field at EOF blocks publication because the next record boundary is unknown.

The conversion fingerprint now covers stricter input validation across all formats, including invisible-only text and invalid group keys. Rebuild legacy conversions in a new output directory. `--reuse-existing` rejects the old fingerprints.

Both the audit and dataset commands reject duplicate keys in the same YAML mapping, including nested column mappings and thresholds. To inherit defaults, use a YAML merge (`<<`) and override a setting once in the receiving mapping.

With `--session-isolation --preserve-turns` and `duplicate_policy: drop`, within-split deduplication uses complete pairs with explicit turn boundaries. For example, `["a\nb","c"]` and `["a","b\nc"]` remain distinct within one split. Across splits, flattened text, complete pairs, compact text and source groups are still protected. The revised policy changes the cleaning fingerprint. Existing outputs remain untouched.

Run these commands inside WSL with the project's Python environment.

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

Review accepted and rejected samples separately for each domain before using these example thresholds. An omitted or null `quality_rules` inherits domain rules. An explicit mapping replaces them, including `{}` to disable the thresholds. Supported rules are `min_chars`, `max_chars`, `max_replacement_ratio`, `max_control_ratio`, and `required_text_columns`.

For structured text, use `text_columns: [instruction, input, output]` with `quality_rules: {required_text_columns: [instruction, output]}` to allow an empty context while rejecting a blank instruction or reply. Every required name must be selected. Missing fields, invalid types and entirely blank records still fail at the reader stage. For readable records, the rule lists the empty column names in one rejection reason. See the [structure inspection example](../data_auditor/README.md#核对多列正文).

The quality report includes counts by source, split, and domain before rules, after rules, and after exact deduplication. `quality-summary` aggregates multiple converted datasets and reports domain shares at those three stages. `cleaning_fingerprint` is the SHA256 of a canonical description of the normalization version, rule version, domain, thresholds, and exact duplicate policy; changing one changes the fingerprint. Each source file's bytes are hashed separately in the manifest, and their combined `source_fingerprint` identifies the input snapshot. Source hashes are recorded after conversion; keep source files immutable while conversion runs.

`exact_duplicates.jsonl` lists every repeated normalized document hash and whether it crosses a split. It records both sample IDs and whether raw hashes also match. By default, `duplicate_policy: audit` only reports repeats and leaves rows unchanged. Set a dataset's `duplicate_policy` to `drop` to retain one copy, preferring `val`, then `test`, then `train`; removed rows are also written to `rejections.jsonl` with their retained sample ID. A drop that empties a split also aborts publication. Review cross-split repeats and domain proportions before training or evaluation.

`manifest.json` records each shard's SHA256 over the actual Parquet bytes and its size. It also hashes the three audit sidecars. Both `verify` and `convert --reuse-existing` read every listed shard and sidecar, reject unexpected Parquet files, and compare hashes. They compare the Parquet footer row counts with the split totals and check that accepted plus rejected rows equal the input count. `--reject-cross-split` fails if cross-split exact duplicates remain. These checks detect accidental changes after conversion. They cannot authenticate data when someone can edit both the files and the manifest.

`near-duplicates` is an optional pilot based on character 5-gram Jaccard similarity. It refuses more than 1000 eligible documents by default, skips very short or long documents, writes a bounded review list, and never removes data. Inspect labeled candidate and noncandidate samples before choosing a production near-duplicate method or threshold.

For source documents, dialogues, or question families that must stay together, set `group_field` to a nonempty scalar field in each source record. Objects, arrays and nonfinite values block publication. Session isolation accepts only string and integer IDs. Conversion hashes that field as `group_id` and assigns every member of the group to the same split. With explicit `split_files`, `split-audit` flags a group found in multiple splits. Accepted rows missing the configured group field fail conversion. Existing datasets without group IDs cannot pass the full split audit.

`split-audit` verifies all listed Parquet bytes, counts exact and group conflicts, and checks the near-duplicate candidate file against its source manifest. Copy cross-split rows from `near_duplicate_review.jsonl` to a separate review JSONL and add `"decision": "distinct"` or `"decision": "leakage"` to each row. A leakage finding fails the audit; revise the split plan, publish a new converted version, and rerun review. The audit passes only when the group field is complete, the near pilot skipped no records or candidate pairs, and all cross-split candidates were reviewed as distinct. For large corpora the bounded pilot cannot certify full coverage, so the report remains `needs_review` and must not be described as complete decontamination.

Use `convert --reuse-existing` to rehash the original source files, verify every output shard, and check the conversion fingerprint before reusing a published version. A changed source file, setting, or output fails closed. To rebuild, use `convert --rebuild --output-dir /path/to/new-version`; the command never overwrites the prior version.

## Verifiable small tasks and tokenizer measurements

```bash
.venv/bin/python -m data.verifiable_tasks --output-dir /path/to/new-tasks --train-per-task 1000 --dev-per-task 100 --test-per-task 100 --seed 42
.venv/bin/python -m scripts.tok_train --dataset-path /path/to/converted --output-dir /path/to/new-tokenizer --seed 42 --quota-field domain --quotas-json /path/to/quotas.json
.venv/bin/python -m eval.tok_benchmark --tokenizer-dir /path/to/new-tokenizer --samples-jsonl /path/to/held-out-slices.jsonl --output /path/to/new-report.json
```

Task JSONL rows include the full input, exact answer, template family, group ID, generator version, seed, and sample ID. Entity alphabets, three-digit operand ranges, and template families are disjoint across train/dev/test; an answer checker runs before publication. Use only the train file for training. The tokenizer manifest binds source bytes, sampling settings, package versions, snapshot and output hashes. Repeating the same command reuses a matching snapshot; `--retrain` requires a new `--output-dir`. The benchmark accepts held-out `category`/`text` JSONL rows, checks round trips, and reports per-category compression and in-memory CPU encoding rates across thread and batch settings. Its built-in slices are a small regression probe, not a release corpus.
