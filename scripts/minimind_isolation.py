"""Prepare byte-bound SFT shards with bidirectional isolation from MiniMind Base."""

from collections import Counter, defaultdict
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq

from data.document_identity import LINEAGE_COLUMNS
from data.session_identity import compact_hash
from nanochat.dataset_isolation import checked_sha256, shard_stat
from nanochat.training_routes.admission import SplitGuard
from nanochat.training_routes.data_exposure import check_sources, matching_base_rows, source_record
from scripts.convert_candidates import _publish
from scripts.minimind_workflow import _check_snapshot, _prepared_shards, _read_coverage, _verified_parquet
from tasks.lccc import parquet_dialogue


def _prepared_inputs(work, stage):
    directory = work / stage
    coverage = _read_coverage(directory)
    _check_snapshot(directory, coverage, work / f"{stage}-data.sha256")
    report = json.loads(coverage)
    shards = _prepared_shards(directory)
    if set(report["files"]) != {path.relative_to(directory).as_posix() for path in shards}:
        raise ValueError(f"MiniMind {stage} inventory differs from its workflow snapshot")
    coverage_digest = hashlib.sha256(coverage).hexdigest()
    inputs = [(directory / "coverage.json", coverage_digest)]
    inputs.extend((path, report["files"][path.relative_to(directory).as_posix()]) for path in shards)
    return report, inputs


def _dialogue_keys(row, messages, guard):
    identities = {key: row[key] for key in LINEAGE_COLUMNS if key in row}
    keys = guard.check({**identities, "messages": messages}, True)
    guard.held_out.clear()
    return keys


def _validation_matches(sft_shards, base_shards):
    index = defaultdict(set)
    guard = SplitGuard("distill", include_documents=True, session_isolation=True)
    for path, _ in sft_shards:
        with pq.ParquetFile(path) as parquet:
            number = 0
            for batch in parquet.iter_batches():
                for row in batch.to_pylist():
                    messages = parquet_dialogue(row)["messages"]
                    keys = _dialogue_keys(row, messages, guard)
                    # The existing full-document audit also sees the flattened Parquet text.
                    keys.add(("compact", compact_hash(row["text"])))
                    for key in keys:
                        index[key].add((path, number))
                    number += 1
    overlaps = set()
    for path, _ in base_shards:
        for _, keys in matching_base_rows(path, index):
            for key in keys:
                overlaps.update(index[key])
    return overlaps


def _filter_shard(source, destination, keep, counts, removed):
    with pq.ParquetFile(source) as parquet:
        writer = None
        number = 0
        try:
            for batch in parquet.iter_batches(batch_size=1024):
                retained = []
                for row in batch.to_pylist():
                    dialogue = parquet_dialogue(row)
                    messages = dialogue["messages"]
                    kind = dialogue["task"]
                    if keep(source, number, row, messages):
                        retained.append(row)
                        counts[kind]["rows"] += 1
                        if kind in {"tools", "reasoning_tools"}:
                            counts[kind]["complete_tool_episodes"] += any(
                                message.get("metadata", {}).get("observation") is True for message in messages
                            )
                    else:
                        removed.append(row["sample_id"])
                    number += 1
                if retained:
                    if writer is None:
                        destination.parent.mkdir(exist_ok=True)
                        writer = pq.ParquetWriter(destination, parquet.schema_arrow, compression="zstd")
                    writer.write_table(pa.Table.from_pylist(retained, schema=parquet.schema_arrow))
        finally:
            if writer is not None:
                writer.close()


def _build(output, sft_report, identity, base_inputs, sft_inputs):
    from data.parquet.quality import sha256_file

    def split(inputs, name):
        return [(path, digest) for path, digest in inputs[1:] if path.parent.name == name]

    shas = base_inputs + sft_inputs
    with _publish(output, shas) as stage:
        state = {path: shard_stat(path) for path, _ in shas}
        sft_val = split(sft_inputs, "val")
        overlaps = _validation_matches(sft_val, split(base_inputs, "train"))
        protected = set()
        check_sources([source_record(path, digest, "STAGE_VALIDATION", "cpt", representation="base_parquet")
                       for path, digest in split(base_inputs, "val")], protected, train=False)
        guard = SplitGuard("distill", include_documents=True, session_isolation=True)
        coverage = {name: defaultdict(Counter) for name in ("train", "val")}
        removed = {name: [] for name in coverage}
        for name, keep in (
            ("val", lambda path, number, _row, _messages: (path, number) not in overlaps),
            ("train", lambda _path, _number, row, messages: protected.isdisjoint(_dialogue_keys(row, messages, guard))),
        ):
            for path, _ in split(sft_inputs, name):
                _filter_shard(path, stage / name / path.name, keep, coverage[name], removed[name])
            if not coverage[name]:
                raise ValueError(f"Cross-stage isolation leaves no MiniMind SFT {name} rows")
        if any(shard_stat(path) != before for path, before in state.items()):
            raise ValueError("MiniMind input changed during cross-stage isolation")
        fields = ("source", "source_sha256", "converter_sha256", "context", "tokenizer_sha256", "vocab_size",
                  "chat_protocol", "tool_action_format")
        report = {key: sft_report[key] for key in fields}
        report.update(cross_stage_isolation=identity, removed_sample_ids=removed, coverage=coverage,
                      files={path.relative_to(stage).as_posix(): sha256_file(path)
                             for path in sorted(stage.rglob("*.parquet"))})
        (stage / "coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def isolate_sft(work):
    work = work.resolve()
    _, base = _prepared_inputs(work, "base")
    sft_report, sft = _prepared_inputs(work, "sft")
    identity = {"version": 1, "base_coverage_sha256": base[0][1], "sft_coverage_sha256": sft[0][1]}
    output = work / "sft-isolated"
    binding = work / "sft-isolated-data.sha256"
    if output.is_symlink():
        raise ValueError(f"Unexpected MiniMind isolated SFT link: {output}")
    if not output.exists():
        if binding.exists() or binding.is_symlink():
            raise ValueError("MiniMind isolated SFT snapshot exists but its dataset is missing")
        _build(output, sft_report, identity, base, sft)
    else:
        for path, expected in (*base, *sft):
            if checked_sha256(path)[0] != expected:
                raise ValueError(f"Original MiniMind input differs from the isolation snapshot: {path}")
    coverage = _read_coverage(output)
    report = json.loads(coverage)
    if report.get("cross_stage_isolation") != identity:
        raise ValueError("Isolated MiniMind SFT data uses different Base or SFT inputs")
    _verified_parquet(output, coverage, binding=binding if binding.exists() or binding.is_symlink() else None)
    _check_snapshot(output, coverage, binding, create=True)
    return report
