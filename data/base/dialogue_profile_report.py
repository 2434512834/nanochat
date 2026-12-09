"""Publication and verification of BASE dialogue profile artifacts."""

import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from nanochat.fingerprints import sha256_file, strict_json_loads
from nanochat.report_artifacts import atomic_write_json
from data.base.dialogue_language_composition import LANGUAGE_COLUMNS, coverage
from data.base.semantic_dialogue_audit import SAMPLE_FILENAME, build_sample


WORKBOOKS = {
    "language_distribution.xlsx", "text_quality.xlsx", "dialogue_structure.xlsx",
    "duplication_analysis.xlsx", "source_distribution.xlsx", "tokenizer_statistics.xlsx",
}
REPORT_FILES = WORKBOOKS | {"profile.json", "abnormal_samples.jsonl"}
EXCEL_MAX_ROWS = 1_048_576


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

            def finish_sheet(sheet, rows):
                sheet.autofilter(0, 0, rows, len(headings) - 1)
                if rows and name == "Rank correlation":
                    column = headings.index("rho")
                    sheet.conditional_format(1, column, rows, column, {
                        "type": "3_color_scale", "min_type": "num", "min_value": -1,
                        "mid_type": "num", "mid_value": 0, "max_type": "num", "max_value": 1,
                    })

            part = 1
            sheet = sheet_for(part)
            index = 1
            for row in rows:
                if index == EXCEL_MAX_ROWS:
                    finish_sheet(sheet, index - 1)
                    part += 1
                    sheet = sheet_for(part)
                    index = 1
                sheet.write_row(index, 0, row)
                index += 1
            finish_sheet(sheet, index - 1)


def publish(directory, report, manifest, db):
    started = perf_counter()
    stats = [("dataset", "", report["dataset"])] + [
        ("source", item["source"], item["metrics"]) for item in report["sources"]
    ] + [
        ("split", item["split"], item["metrics"]) for item in report.get("splits", [])
    ] + [
        ("file", file["shard"] if "shard" in file else file["path"], file["metrics"])
        for item in report["sources"] for file in item["files"]
    ]

    def script_rows():
        for scope, source, metrics in stats:
            for unit in ("message", "dialogue"):
                for category in ("script", "primary_script", "auxiliary_script", "han_style"):
                    for label, row in metrics[f"{unit}_{category}_distribution"].items():
                        yield (scope, source, unit, category, label, row["count"], row["ratio"],
                               row["characters"], row["character_ratio"], row["tokens"], row["token_ratio"])

    def character_rows():
        for scope, source, metrics in stats:
            for label, row in metrics["character_distribution"].items():
                yield scope, source, label, row["count"], row["ratio"]

    def composition_cells(row):
        return (row["valid_messages"], *(row[column] for column in LANGUAGE_COLUMNS))

    def dialogue_composition_rows():
        enabled = report["language_composition_settings"]["language_id_enabled"]
        for file_id, line, record, raw_sha256, script, total, user, assistant, counts in db.execute("""
            SELECT c.file, r.line, r.record, r.raw_sha256, c.dialogue_script,
                   c.total_messages, c.user_messages, c.assistant_messages, c.counts
            FROM dialogue_language_composition AS c
            JOIN record_index AS r ON r.file = c.file AND r.cursor = c.cursor
            ORDER BY c.file, c.cursor
        """):
            entry = manifest["inputs"][file_id]
            mix = coverage(json.loads(counts), enabled)
            codes = ", ".join(f"{code}: {language['count']}"
                              for code, language in (mix["other_language_codes"] or {}).items())
            yield (entry["source"], entry.get("split"), entry["path"], line, record, raw_sha256, script,
                   total, user, assistant, *composition_cells(mix), codes or None)

    def other_language_rows():
        for scope, name, metrics in stats:
            mix = metrics["language_composition"]
            for role, row in [("", mix), *mix["by_role"].items()]:
                for code, language in (row["other_language_codes"] or {}).items():
                    yield scope, name, role, code, language["name"], language["count"], language["ratio"]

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

    def threshold_rows():
        for scope, source, metrics in stats:
            for name, scenarios in metrics["threshold_simulation"].items():
                for row in scenarios:
                    hits = row["matched"]
                    yield (scope, source, name, row["threshold_percent"], row["eligible_messages"],
                           hits["messages"], hits["characters"], hits["tokens"])

    def correlation_rows():
        for scope, source, metrics in stats:
            for name, row in metrics["rank_correlations"].items():
                yield scope, source, name, row["pairs"], row["rho"]

    def role_rows():
        for scope, source, metrics in stats:
            for role, row in metrics["role_summary"].items():
                yield (scope, source, role, row["messages"], row["text_messages"], row["empty_messages"],
                       row["empty_text_ratio"], row["mean_characters"], row["mean_tokens"])

    def frequency_rows():
        for scope, source, metrics in stats:
            for dimension in ("overall", "role", "language", "script"):
                prefix = "token_id_by_" + dimension + "_"
                groups = ([("", metrics.get("token_id_frequency", {}))] if dimension == "overall" else
                          [(key.removeprefix(prefix), values) for key, values in metrics.items()
                           if key.startswith(prefix)])
                for label, values in groups:
                    for token_id, count in values.items():
                        yield scope, source, dimension, label, int(token_id), count

    def han_rows():
        for scope, source, metrics in stats:
            for char, count in metrics.get("han_frequency", {}).items():
                yield scope, source, char, f"U+{ord(char):04X}", count

    def ngram_rows():
        for scope, source, metrics in stats:
            for name, row in metrics.get("ngram_repetition", {}).items():
                yield (scope, source, name, row["eligible_messages"], row["positions"],
                       row["repeated_positions"], row["repeated_position_ratio"])

    def window_rows():
        for scope, source, metrics in stats:
            for row in metrics.get("training_windows", []):
                yield scope, source, *(row[key] for key in window_keys)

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
            script = metrics["dialogue_script_distribution"]
            han_style = metrics["dialogue_han_style_distribution"]
            yield (item["source"], len(item["files"]), counts["records"], counts["json_or_parquet_parsed"],
                   counts["parse_failed"], counts["dialogues"], counts["messages"],
                   han_style.get("simplified", {}).get("ratio"),
                   han_style.get("traditional", {}).get("ratio"),
                   script.get("latin_evidence", {}).get("ratio"),
                   script.get("han_latin_mixed", {}).get("ratio"),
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
    window_keys = ("window", "documents", "complete_documents", "complete_ratio",
                   "oversized_document_tokens", "one_window_excess_tokens")
    bucket_head = (*group, "measure", "lower", "upper_exclusive", "count", "ratio")
    with (directory / "abnormal_samples.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for (payload,) in db.execute("SELECT payload FROM observations ORDER BY file, cursor"):
            handle.write(payload + "\n")
    workbook(directory / "language_distribution.xlsx", [
        ("Script Detection", (*group, "unit", "classification", "label", "count", "ratio", "characters",
                      "character_ratio", "tokens", "token_ratio"), script_rows()),
        ("Characters", (*group, "category", "count", "ratio"), character_rows()),
        ("Han frequency", (*group, "character", "code_point", "count"), han_rows()),
        ("Identification settings", (*group, "status", "detector", "minimum_confidence"),
         ((scope, source, info["status"], info["detector"], info["minimum_confidence"])
          for scope, source, metrics in stats for info in [metrics["language_identification"]])),
        ("Language Identification", counts_head, counts_rows(("message_detected_languages", "paragraph_detected_languages",
                                                "message_detected_language_groups", "paragraph_detected_language_characters",
                                                "dialogue_detected_language_groups",
                                                "message_language_confidence_decile",
                                                "paragraph_language_confidence_decile"))),
        ("Dialogue Language Mix",
         ("source", "split", "file", "line", "record", "raw_sha256", "dialogue_script", "total_messages",
          "user_messages", "assistant_messages", "valid_messages", *LANGUAGE_COLUMNS, "other_language_codes"),
         dialogue_composition_rows()),
        ("Language Mix Summary", (*group, "valid_messages", *LANGUAGE_COLUMNS),
         ((scope, name, *composition_cells(metrics["language_composition"])) for scope, name, metrics in stats)),
        ("Language Mix by Role", (*group, "role", "valid_messages", *LANGUAGE_COLUMNS),
         ((scope, name, role, *composition_cells(row)) for scope, name, metrics in stats
          for role, row in metrics["language_composition"]["by_role"].items())),
        ("Other Language Codes", (*group, "role", "language_code", "language_name", "count", "ratio"),
         other_language_rows()),
    ])
    workbook(directory / "text_quality.xlsx", [
        ("Observations", (*group, "unit", "category", "count", "ratio"), quality_rows()),
        ("Ratio buckets", (*group, "measure", "lower_percent", "upper_percent_exclusive",
                           "messages", "characters", "tokens"), quality_bucket_rows()),
        ("N-gram repetition", (*group, "n_gram", "eligible_messages", "positions",
                               "repeated_positions", "repeated_position_ratio"), ngram_rows()),
        ("Threshold simulation", (*group, "measure", "threshold_percent", "eligible_messages",
                                  "matched_messages", "matched_characters", "matched_tokens"), threshold_rows()),
        ("Rank correlation", (*group, "length_vs", "pairs", "rho"), correlation_rows()),
        ("Safety", counts_head, counts_rows(("safety_message_categories", "safety_message_severities"))),
        ("Chinese corpus", counts_head, counts_rows(("corpus_characters", "generic_replies"))),
        ("Locations", ("sample_id", "source", "file", "line", "record", "message", "raw_sha256",
                       "category", "severity"), location_rows()),
    ])
    workbook(directory / "dialogue_structure.xlsx", [
        ("Counts", counts_head, counts_rows(("counts", "roles", "dialogue_flags", "qa_counts",
                                            "text_structure_counts", "text_structure_ratios"))),
        ("Roles", (*group, "role", "messages", "text_messages", "empty_messages", "empty_text_ratio",
                   "mean_characters", "mean_tokens"), role_rows()),
        ("Lengths", histogram_head, histogram_rows(("turns", "message_characters", "dialogue_characters",
                                                   "dialogue_messages"))),
        ("Length buckets", bucket_head,
         length_bucket_rows(("turns", "message_characters", "dialogue_characters", "dialogue_messages"))),
        ("Text and QA lengths", histogram_head,
         histogram_rows(("lines_per_message", "paragraphs_per_message", "sentences_per_message",
                         "line_characters", "paragraph_characters", "sentence_characters",
                         "question_characters", "answer_characters", "answer_question_ratio_percent"))),
    ])
    near = report["duplication"]["near"]
    near_tables = [("Near summary", ("metric", "value"),
                    ((key, value) for key, value in near.items() if not isinstance(value, list)))]
    if near["status"] != "disabled":
        fields = ("source", "file", "line", "record", "raw_sha256")
        near_tables.extend([
            ("Near pairs by source", ("source_a", "source_b", "confirmed_pairs"),
             ((row["source_a"], row["source_b"], row["confirmed_pairs"])
              for row in near["pair_counts_by_representative_source"])),
            ("Near examples", (*(f"a_{key}" for key in fields), *(f"b_{key}" for key in fields),
                               "hamming", "jaccard"),
             ((*(row["a"][key] for key in fields), *(row["b"][key] for key in fields),
               row["hamming"], row["jaccard"]) for row in near["examples"])),
        ])
    workbook(directory / "duplication_analysis.xlsx", [
        ("Cross split", ("split_a", "split_b", "level", "shared_keys", "occurrences_a", "occurrences_b"),
         ((row["split_a"], row["split_b"], row["level"], row["shared_keys"],
           row["occurrences_a"], row["occurrences_b"]) for row in report["duplication"]["cross_split"])),
        ("Benchmark findings", counts_head, counts_rows(("benchmark_match_counts",))),
        ("Groups", (*group, "level", "occurrences", "unique", "duplicate_groups",
                    "duplicate_occurrences", "duplicate_ratio"), duplicates()),
        ("Cross source", ("level", "source_a", "source_b", "shared_keys"),
         (tuple(row[key] for key in ("level", "source_a", "source_b", "shared_keys"))
          for row in report["duplication"]["cross_source"])),
        *((name.title(), ("sha256", "occurrences"),
           ((row["sha256"], row["occurrences"]) for row in report["duplication"][f"frequent_{name}"]))
          for name in ("questions", "answers")),
        ("Answer concentration", ("occurrences_per_answer", "distinct_answers", "answer_blocks"),
         ((row["occurrences_per_answer"], row["distinct_answers"], row["answer_blocks"])
          for row in report["duplication"]["answer_block_concentration"]["frequency_distribution"])),
        *near_tables,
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
    if "cleaning_simulation" in report:
        simulation = report["cleaning_simulation"]
        split_tables.extend([
            ("Cleaning totals", ("outcome", "records"), simulation["counts"].items()),
            ("Cleaning first rejection", ("reason", "records", "records_with_raw_tokens", "raw_tokens"),
             ((key, row["records"], row["records_with_raw_tokens"], row["raw_tokens"])
              for key, row in simulation["first_rejection"].items())),
            ("Profile signal overlaps", ("signals", "records"), simulation["profile_signal_combinations"].items()),
        ])
    workbook(directory / "source_distribution.xlsx", [
        ("Declared provenance", ("source", "license", "url", "revision", "usage_terms", "published_at", "collected_at"),
         ((item["source"], *(item["upstream_metadata"].get(key) for key in
                             ("license", "url", "revision", "usage_terms", "published_at", "collected_at")))
          for item in report["sources"] if item.get("upstream_metadata"))),
        ("Upstream metadata", counts_head,
         counts_rows(("upstream_present_fields", "upstream_synthetic_declaration",
                      "upstream_toxic", "upstream_redacted"))),
        ("Sources", ("source", "files", "records", "parsed", "parse_failed", "dialogues", "messages",
                     "han_simplified_ratio", "han_traditional_ratio", "latin_script_ratio", "han_latin_script_ratio", "mean_turns",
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
        ("Training windows", (*group, *window_keys), window_rows()),
        ("Summary", (*group, "measure", "available", "count", "total", "mean", "p50", "p90", "p95", "p99",
                     "window", "over_window", "over_window_ratio"), token_summary()),
        ("Lengths", histogram_head,
         histogram_rows(("message_tokens", "dialogue_content_tokens", "dialogue_rendered_tokens"))),
        ("Length buckets", bucket_head,
         length_bucket_rows(("message_tokens", "dialogue_content_tokens", "dialogue_rendered_tokens"))),
        ("Content types", counts_head, counts_rows(("content_types", "content_type_tokens"))),
        ("Token IDs", (*group, "dimension", "label", "token_id", "occurrences"), frequency_rows()),
    ])
    artifact_names = set(REPORT_FILES)
    sampling = manifest["settings"].get("semantic_sampling")
    if sampling:
        sample = build_sample(db, manifest["inputs"], manifest["signature"], sampling["per_stratum"],
                              sampling["seed"], manifest["status"], manifest["settings"]["source_format"])
        atomic_write_json(directory / SAMPLE_FILENAME, sample, pretty=True)
        artifact_names.add(SAMPLE_FILENAME)
        report["semantic_review_sample"] = {
            "status": "awaiting_external_reviews", "artifact": SAMPLE_FILENAME,
            "sample_fingerprint": sample["report_fingerprint"],
            "selected": len(sample["samples"]), "strata": len(sample["strata"]),
            "eligible": sum(row["population"] for row in sample["strata"]),
        }
    atomic_write_json(directory / "profile.json", report, pretty=True)
    manifest["artifacts"] = {
        name: {"sha256": "sha256:" + sha256_file(directory / name), "size": (directory / name).stat().st_size}
        for name in sorted(artifact_names)
    }
    manifest["timing_seconds"]["report_and_artifact_hashes"] = perf_counter() - started
    atomic_write_json(directory / "manifest.json", manifest, pretty=True)


def verify_report(directory):
    directory = Path(directory)
    manifest = strict_json_loads((directory / "manifest.json").read_bytes())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("artifacts"), dict):
        raise ValueError("invalid profile manifest")
    sampling = manifest.get("settings", {}).get("semantic_sampling")
    expected = REPORT_FILES | ({SAMPLE_FILENAME} if sampling else set())
    if set(manifest["artifacts"]) != expected or manifest.get("status") not in ("complete", "partial"):
        raise ValueError("unexpected profile artifact list or status")
    for name, identity in manifest["artifacts"].items():
        path = directory / name
        if (not isinstance(identity, dict) or path.is_symlink() or not path.is_file()
                or path.stat().st_size != identity.get("size")
                or "sha256:" + sha256_file(path) != identity.get("sha256")):
            raise ValueError(f"artifact integrity check failed: {path}")
    print(f"{directory}: {len(expected)} artifacts verified ({manifest['status']})")
