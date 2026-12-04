"""Publication and verification of BASE dialogue profile artifacts."""

import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from nanochat.fingerprints import sha256_file, strict_json_loads
from nanochat.report_artifacts import atomic_write_json


WORKBOOKS = {
    "language_distribution.xlsx", "text_quality.xlsx", "dialogue_structure.xlsx",
    "duplication_analysis.xlsx", "source_distribution.xlsx", "tokenizer_statistics.xlsx",
}
REPORT_FILES = WORKBOOKS | {"profile.json", "abnormal_samples.jsonl"}


def workbook(path, tables):
    import xlsxwriter

    with xlsxwriter.Workbook(path, {"constant_memory": True, "strings_to_formulas": False,
                                    "strings_to_urls": False}) as book:
        book.set_properties({"created": datetime(2000, 1, 1, tzinfo=timezone.utc)})
        percent = book.add_format({"num_format": "0.00%"})
        header = book.add_format({"bold": True})
        for name, headings, rows in tables:
            def sheet_for(part):
                sheet = book.add_worksheet(name if part == 1 else f"{name}_{part}")
                sheet.freeze_panes(1, 0)
                for col, label in enumerate(headings):
                    fmt = percent if label == "ratio" or label.endswith("_ratio") else None
                    sheet.set_column(col, col, 24, fmt)
                sheet.write_row(0, 0, headings, header)
                return sheet

            part = 1
            sheet = sheet_for(part)
            index = 1
            for row in rows:
                if index == 1_048_576:
                    sheet.autofilter(0, 0, index - 1, len(headings) - 1)
                    part += 1
                    sheet = sheet_for(part)
                    index = 1
                sheet.write_row(index, 0, row)
                index += 1
            sheet.autofilter(0, 0, index - 1, len(headings) - 1)


def publish(directory, report, manifest, db):
    started = perf_counter()
    stats = [("dataset", "", report["dataset"])] + [
        ("source", item["source"], item["metrics"]) for item in report["sources"]
    ] + [
        ("split", item["split"], item["metrics"]) for item in report.get("splits", [])
    ]

    def language_rows():
        for scope, source, metrics in stats:
            for unit in ("message", "dialogue"):
                for category in ("language", "primary", "auxiliary", "han_style"):
                    for label, row in metrics[f"{unit}_{category}_distribution"].items():
                        yield (scope, source, unit, category, label, row["count"], row["ratio"],
                               row["characters"], row["character_ratio"], row["tokens"], row["token_ratio"])

    def character_rows():
        for scope, source, metrics in stats:
            for label, row in metrics["character_distribution"].items():
                yield scope, source, label, row["count"], row["ratio"]

    def quality_rows():
        for scope, source, metrics in stats:
            for unit, distribution in metrics["flag_distribution"].items():
                for label, row in distribution.items():
                    yield scope, source, unit, label, row["count"], row["ratio"]

    def location_rows():
        for (payload,) in db.execute("SELECT payload FROM observations ORDER BY file, cursor"):
            row = json.loads(payload)
            for finding in row["findings"]:
                yield (row["sample_id"], row["source"], row["file"], row.get("line"), row.get("record"),
                       finding.get("message"), row["raw_sha256"], finding["category"], finding["severity"])

    def counts_rows(sections):
        for scope, source, metrics in stats:
            for section in sections:
                for label, count in metrics.get(section, {}).items():
                    yield scope, source, section, label, count

    def histogram_rows(sections):
        for scope, source, metrics in stats:
            for section in sections:
                if metrics.get(section) is not None:
                    for length, count in metrics[section]["histogram"].items():
                        yield scope, source, section, length, count

    def length_bucket_rows(sections):
        for scope, source, metrics in stats:
            for section in sections:
                for row in metrics["length_buckets"][section] or ():
                    yield (scope, source, section, row["lower"], row["upper_exclusive"],
                           row["count"], row["ratio"])

    def quality_bucket_rows():
        for scope, source, metrics in stats:
            for name, buckets in metrics["message_quality_buckets"].items():
                for row in buckets:
                    yield (scope, source, name, row["lower_percent"], row["upper_percent_exclusive"],
                           row["messages"], row["characters"], row["tokens"])

    def duplicates():
        groups = [("dataset", "", report["duplication"])] + [
            ("source", item["source"], item["duplicates"]) for item in report["sources"]
        ]
        for scope, source, levels in groups:
            for level in ("exact", "normalized", "message", "paragraph"):
                row = levels[level]
                yield (scope, source, level, row["occurrences"], row["unique"],
                       row["duplicate_groups"], row["duplicate_occurrences"], row["duplicate_ratio"])

    def source_rows():
        for item in report["sources"]:
            metrics = item["metrics"]
            counts = metrics["counts"]
            language = metrics["dialogue_language_distribution"]
            yield (item["source"], len(item["files"]), counts["records"], counts["json_or_parquet_parsed"],
                   counts["parse_failed"], counts["dialogues"], counts["messages"],
                   language.get("han_simplified", {}).get("ratio"),
                   language.get("han_traditional", {}).get("ratio"),
                   language.get("latin_evidence", {}).get("ratio"),
                   language.get("han_latin_mixed", {}).get("ratio"),
                   metrics["turns"]["mean"], metrics["dialogue_characters"]["mean"],
                   (metrics["dialogue_content_tokens"] or {}).get("mean"),
                   item["duplicates"]["exact"]["duplicate_ratio"],
                   counts["review_records"] / counts["records"] if counts["records"] else None)

    def token_summary():
        for scope, source, metrics in stats:
            for section in ("message_tokens", "dialogue_content_tokens", "dialogue_rendered_tokens"):
                row = metrics[section] or {}
                yield (scope, source, section, metrics[section] is not None,
                       *(row.get(key) for key in ("count", "total", "mean", "p50", "p90", "p95",
                                                  "p99", "window", "over_window", "over_window_ratio")))

    group = ("scope", "source")
    counts_head = (*group, "section", "label", "count")
    histogram_head = (*group, "measure", "length", "count")
    bucket_head = (*group, "measure", "lower", "upper_exclusive", "count", "ratio")
    with (directory / "abnormal_samples.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for (payload,) in db.execute("SELECT payload FROM observations ORDER BY file, cursor"):
            handle.write(payload + "\n")
    workbook(directory / "language_distribution.xlsx", [
        ("Language", (*group, "unit", "classification", "label", "count", "ratio", "characters",
                      "character_ratio", "tokens", "token_ratio"), language_rows()),
        ("Characters", (*group, "category", "count", "ratio"), character_rows()),
    ])
    workbook(directory / "text_quality.xlsx", [
        ("Observations", (*group, "unit", "category", "count", "ratio"), quality_rows()),
        ("Ratio buckets", (*group, "measure", "lower_percent", "upper_percent_exclusive",
                           "messages", "characters", "tokens"), quality_bucket_rows()),
        ("Locations", ("sample_id", "source", "file", "line", "record", "message", "raw_sha256",
                       "category", "severity"), location_rows()),
    ])
    workbook(directory / "dialogue_structure.xlsx", [
        ("Counts", counts_head, counts_rows(("counts", "roles", "dialogue_flags"))),
        ("Lengths", histogram_head, histogram_rows(("turns", "message_characters", "dialogue_characters",
                                                   "dialogue_messages"))),
        ("Length buckets", bucket_head,
         length_bucket_rows(("turns", "message_characters", "dialogue_characters", "dialogue_messages"))),
    ])
    workbook(directory / "duplication_analysis.xlsx", [
        ("Groups", (*group, "level", "occurrences", "unique", "duplicate_groups",
                    "duplicate_occurrences", "duplicate_ratio"), duplicates()),
        ("Cross source", ("level", "source_a", "source_b", "shared_keys"),
         (tuple(row[key] for key in ("level", "source_a", "source_b", "shared_keys"))
          for row in report["duplication"]["cross_source"])),
        *((name.title(), ("sha256", "occurrences"),
           ((row["sha256"], row["occurrences"]) for row in report["duplication"][f"frequent_{name}"]))
          for name in ("questions", "answers")),
    ])
    split_tables = []
    if "splits" in report:
        coverage_keys = ("split", "expected_shards", "profiled_shards", "shard_coverage_ratio",
                         "records_read", "expected_records", "record_coverage_ratio")
        split_tables = [
            ("Split coverage", coverage_keys,
             (tuple(row[key] for key in coverage_keys) for row in report["splits"])),
            ("Split shards", ("split", "shard", "status", "records_read"),
             ((split["split"], row["shard"], row["status"], row["records_read"])
              for split in report["splits"] for row in split["shards"])),
        ]
    workbook(directory / "source_distribution.xlsx", [
        ("Sources", ("source", "files", "records", "parsed", "parse_failed", "dialogues", "messages",
                     "simplified_ratio", "traditional_ratio", "latin_ratio", "mixed_ratio", "mean_turns",
                     "mean_characters", "mean_content_tokens", "exact_duplicate_ratio", "review_ratio"),
         source_rows()),
        ("Files", ("source", "path", "size", "sha256", "records", "parsed", "parse_failed",
                   "adapt_failed", "dialogues", "messages", "file_read_error"),
         ((row["source"], row["path"], row["size"], row["sha256"],
           *(row["counts"].get(key, 0) for key in ("records", "json_or_parquet_parsed", "parse_failed",
                                                   "adapt_failed", "dialogues", "messages", "file_read_error")))
          for item in report["sources"] for row in item["files"])),
        *split_tables,
    ])
    workbook(directory / "tokenizer_statistics.xlsx", [
        ("Summary", (*group, "measure", "available", "count", "total", "mean", "p50", "p90", "p95", "p99",
                     "window", "over_window", "over_window_ratio"), token_summary()),
        ("Lengths", histogram_head,
         histogram_rows(("message_tokens", "dialogue_content_tokens", "dialogue_rendered_tokens"))),
        ("Length buckets", bucket_head,
         length_bucket_rows(("message_tokens", "dialogue_content_tokens", "dialogue_rendered_tokens"))),
        ("Content types", counts_head, counts_rows(("content_types", "content_type_tokens"))),
    ])
    atomic_write_json(directory / "profile.json", report, pretty=True)
    manifest["artifacts"] = {
        name: {"sha256": "sha256:" + sha256_file(directory / name), "size": (directory / name).stat().st_size}
        for name in sorted(REPORT_FILES)
    }
    manifest["timing_seconds"]["report_and_artifact_hashes"] = perf_counter() - started
    atomic_write_json(directory / "manifest.json", manifest, pretty=True)


def verify_report(directory):
    directory = Path(directory)
    manifest = strict_json_loads((directory / "manifest.json").read_bytes())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("artifacts"), dict):
        raise ValueError("invalid profile manifest")
    if set(manifest["artifacts"]) != REPORT_FILES or manifest.get("status") not in ("complete", "partial"):
        raise ValueError("unexpected profile artifact list or status")
    for name, identity in manifest["artifacts"].items():
        path = directory / name
        if (not isinstance(identity, dict) or path.is_symlink() or not path.is_file()
                or path.stat().st_size != identity.get("size")
                or "sha256:" + sha256_file(path) != identity.get("sha256")):
            raise ValueError(f"artifact integrity check failed: {path}")
    print(f"{directory}: {len(REPORT_FILES)} artifacts verified ({manifest['status']})")
