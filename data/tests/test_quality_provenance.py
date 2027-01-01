import json
from itertools import combinations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.cli import main
from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import (
    _shingle_prefix,
    audit_split_contamination, near_duplicate_full_scan, near_duplicate_review,
    sample_quality_review, sha256_file, summarize_quality,
    summarize_quality_review_labels, verify_manifest,
)


def _write_jsonl(path, values):
    path.write_text("".join(json.dumps({"text": value}, ensure_ascii=False) + "\n" for value in values), encoding="utf-8")


def test_jaccard_prefix_filter_keeps_every_true_pair():
    symbols = "abcde"
    shingles = [set(group) for size in range(1, len(symbols) + 1)
                for group in combinations(symbols, size)]
    for threshold in (0.25, 0.5, 0.75, 1.0):
        for left, right in combinations(shingles, 2):
            if len(left & right) / len(left | right) >= threshold:
                assert set(_shingle_prefix(left, threshold)) & set(_shingle_prefix(right, threshold))


def test_conversion_provenance_rejections_duplicates_and_integrity(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_jsonl(source / "train.jsonl", ["共同文本", "train only", "", "坏\ufffd字"])
    _write_jsonl(source / "val.jsonl", ["共同文本", "val only"])
    _write_jsonl(source / "test.jsonl", ["test only"])
    config = {"datasets": [{
        "name": "sample", "path": "source", "domain": "zh_web",
        "quality_rules": {"max_replacement_ratio": 0},
        "split_files": {"train": "train.jsonl", "val": "val.jsonl", "test": "test.jsonl"},
    }]}
    [manifest] = convert_datasets(config, tmp_path, tmp_path / "output")
    dataset = tmp_path / "output" / "sample"
    rows = pq.read_table(dataset / "train" / "part-00000.parquet").to_pylist()
    assert len(rows) == 2
    assert all(row["sample_id"] and row["source_id"] and row["normalized_sha256"] for row in rows)
    assert {row["domain"] for row in rows} == {"zh_web"}
    assert {row["source_file"] for row in rows} == {"train.jsonl"}
    rejections = [json.loads(line) for line in (dataset / "rejections.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rejections) == 2
    assert {reason for entry in rejections for reason in entry["reason_codes"]} == {"reader_error", "max_replacement_ratio"}
    assert manifest["quality_report"]["rows_rejected"] == 2
    assert manifest["quality_report"]["by_domain"]["zh_web"]["rows_accepted"] == 5
    assert manifest["quality_report"]["by_source"]["train.jsonl"]["rows_rejected"] == 2
    assert manifest["quality_report"]["by_split"]["train"]["rows_rejected"] == 2
    repeats = [json.loads(line) for line in (dataset / "exact_duplicates.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(repeats) == 1
    assert repeats[0]["cross_split"] is True
    assert repeats[0]["raw_exact"] is True
    assert repeats[0]["first_split"] == "train"
    assert verify_manifest(dataset)["verified_shards"] == 3
    assert main(["verify", "--dataset-dir", str(dataset)]) == 0
    with pytest.raises(ValueError, match="cross dataset splits"):
        verify_manifest(dataset, reject_cross_split=True)
    assert main(["verify", "--dataset-dir", str(dataset), "--reject-cross-split"]) == 1

    [second] = convert_datasets(config, tmp_path, tmp_path / "output2")
    second_rows = pq.read_table(tmp_path / "output2" / "sample" / "train" / "part-00000.parquet").to_pylist()
    assert [row["sample_id"] for row in rows] == [row["sample_id"] for row in second_rows]
    assert manifest["shard_integrity"] == second["shard_integrity"]
    assert convert_datasets(config, tmp_path, tmp_path / "output2", reuse_existing=True)[0] == second
    changed_config = {"datasets": [{**config["datasets"][0], "domain": "other"}]}
    with pytest.raises(ValueError, match="source or settings changed"):
        convert_datasets(changed_config, tmp_path, tmp_path / "output2", reuse_existing=True)
    with (source / "train.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"text": "new source record"}) + "\n")
    with pytest.raises(ValueError, match="source or settings changed"):
        convert_datasets(config, tmp_path, tmp_path / "output2", reuse_existing=True)

    shard = dataset / "train" / "part-00000.parquet"
    with shard.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify_manifest(dataset)


def test_quality_rules_are_explicit_and_validated(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for split in ("train", "val", "test"):
        _write_jsonl(source / f"{split}.jsonl", [split])
    entry = {"name": "sample", "path": "source", "split_files": {
        split: f"{split}.jsonl" for split in ("train", "val", "test")
    }}
    with pytest.raises(ValueError, match="quality_rules.min_chars"):
        convert_datasets({"datasets": [{**entry, "quality_rules": {"min_chars": -1}}]}, tmp_path, tmp_path / "out")


def test_null_rules_inherit_domain_but_an_empty_mapping_overrides_it(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    values = ["合法文本", "含\ufffd替代符", "带\x00控制符"]
    _write_jsonl(source / "train.jsonl", values)
    _write_jsonl(source / "val.jsonl", ["验证"])
    _write_jsonl(source / "test.jsonl", ["测试"])
    rules = {"max_replacement_ratio": 0, "max_control_ratio": 0}
    base = {"path": "source", "domain": "zh_web", "split_files": {
        split: f"{split}.jsonl" for split in ("train", "val", "test")
    }}
    config = {"domain_quality_rules": {"zh_web": rules}, "datasets": [
        dict(base, name="inherited"), dict(base, name="null", quality_rules=None),
        dict(base, name="empty", quality_rules={}),
    ]}
    output = tmp_path / "output"
    inherited, null, empty = convert_datasets(config, tmp_path, output)
    for manifest, expected in ((inherited, values[:1]), (null, values[:1]), (empty, values)):
        root = output / manifest["name"]
        texts = pq.read_table(root / "train", columns=["text"])["text"].to_pylist()
        assert texts == expected
    assert null["quality_report"]["rejection_counts"] == {"max_control_ratio": 1, "max_replacement_ratio": 1}
    assert inherited["cleaning_fingerprint"] == null["cleaning_fingerprint"] != empty["cleaning_fingerprint"]


def test_near_duplicate_review_is_opt_in_bounded_and_does_not_remove_rows(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    first = "A detailed paragraph about a small brown fox running through the forest."
    second = "A detailed paragraph about a small brown fox walking through the forest."
    _write_jsonl(source / "train.jsonl", [first])
    _write_jsonl(source / "val.jsonl", [second])
    _write_jsonl(source / "test.jsonl", ["A very different long text about mathematics and proofs in a classroom."])
    config = {"datasets": [{"name": "sample", "path": "source", "split_files": {
        split: f"{split}.jsonl" for split in ("train", "val", "test")
    }}]}
    [manifest] = convert_datasets(config, tmp_path, tmp_path / "output")
    directory = tmp_path / "output" / "sample"
    assert not (directory / "near_duplicate_review.jsonl").exists()
    report = near_duplicate_review(directory, threshold=0.5)
    assert report["candidate_pairs"] >= 1
    assert report["auto_removed"] == 0
    assert report["manual_review_required"] is True
    assert manifest["splits"]["train"]["rows"] == 1
    with pytest.raises(ValueError, match="max_docs"):
        near_duplicate_review(directory, max_docs=1)


def test_split_audit_requires_complete_near_review_and_binds_manifest(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for split, text in (("train", "A long paragraph about the brown fox crossing a quiet forest path."),
                        ("val", "A long paragraph about the brown fox crossing a quiet forest road."),
                        ("test", "A separate explanation of prime factors and mathematical induction.")):
        (source / f"{split}.jsonl").write_text(json.dumps({"text": text, "family": split}) + "\n", encoding="utf-8")
    config = {"datasets": [{"name": "sample", "path": "source", "group_field": "family", "split_files": {
        split: f"{split}.jsonl" for split in ("train", "val", "test")
    }}]}
    convert_datasets(config, tmp_path, tmp_path / "output")
    directory = tmp_path / "output" / "sample"
    assert audit_split_contamination(directory)["status"] == "needs_review"
    near_duplicate_review(directory, threshold=0.5)
    pending = audit_split_contamination(directory)
    assert pending["near_scope_complete"] is True
    assert pending["near_cross_split_candidates"] >= 1
    assert pending["near_pending_review"] == pending["near_cross_split_candidates"]
    report_path = directory / "near_duplicate_report.json"
    original_report = report_path.read_text(encoding="utf-8")
    for changed in ({"compared_documents": 2}, {"method": "unknown"},
                    {"max_docs": 0}, {"threshold": 1.0}, {"review_truncated": 0},
                    {"skipped_short": False}, {"skipped_long": 0.0}):
        report_path.write_text(json.dumps({**json.loads(original_report), **changed}), encoding="utf-8")
        assert audit_split_contamination(directory)["near_scope_complete"] is False
    report_path.write_text(original_report, encoding="utf-8")
    candidates = [json.loads(line) for line in (directory / "near_duplicate_review.jsonl").read_text().splitlines()]
    review_file = tmp_path / "review.jsonl"
    decisions = [{**row, "decision": "distinct"} for row in candidates if row["cross_split"]]
    review_file.write_text("".join(json.dumps(row) + "\n" for row in decisions), encoding="utf-8")
    passed = audit_split_contamination(directory, review_file=review_file)
    assert passed["status"] == "pass"
    assert passed["review_sha256"]
    assert main(["split-audit", "--dataset-dir", str(directory), "--review-file", str(review_file)]) == 0
    conflicting = '{"decision":"leakage",' + review_file.read_text(encoding="utf-8")[1:]
    review_file.write_text(conflicting, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        audit_split_contamination(directory, review_file=review_file)
    decisions[0]["decision"] = "leakage"
    review_file.write_text("".join(json.dumps(row) + "\n" for row in decisions), encoding="utf-8")
    assert audit_split_contamination(directory, review_file=review_file)["status"] == "fail"
    with (directory / "near_duplicate_review.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="candidate file"):
        audit_split_contamination(directory)


@pytest.mark.parametrize("cross_split", [False, 0, None, "false", 1])
def test_split_audit_rejects_invalid_candidate_split_flag(tmp_path, cross_split):
    source = tmp_path / "source"
    source.mkdir()
    files = {split: f"{split}.jsonl" for split in ("train", "val", "test")}
    for split, path in files.items():
        text = "江边的冬天到了，爷爷收起门前的竹椅，准备给小猫搭一个暖和的窝。" + split
        (source / path).write_text(json.dumps({"text": text, "family": split}) + "\n", encoding="utf-8")
    config = {"datasets": [{"name": "sample", "path": "source", "group_field": "family", "split_files": files}]}
    convert_datasets(config, tmp_path, tmp_path / "output")
    root = tmp_path / "output/sample"
    report = near_duplicate_review(root, threshold=0.5)
    assert audit_split_contamination(root)["near_pending_review"] == 3
    path = root / report["review_file"]
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for row in rows:
        row["cross_split"] = cross_split
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report["review_candidates_sha256"] = sha256_file(path)
    (root / "near_duplicate_report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="candidate split"):
        audit_split_contamination(root)


@pytest.mark.parametrize("shared_id", ["shared-document", 0, False, 1.25])
def test_split_audit_rejects_shared_source_group_across_explicit_splits(tmp_path, shared_id):
    source = tmp_path / "source"
    source.mkdir()
    for split in ("train", "val", "test"):
        family = shared_id if split != "test" else "independent-document"
        (source / f"{split}.jsonl").write_text(json.dumps({"text": f"{split} distinct text", "family": family}) + "\n")
    config = {"datasets": [{"name": "sample", "path": "source", "group_field": "family",
                            "split_files": {split: f"{split}.jsonl" for split in ("train", "val", "test")}}]}
    convert_datasets(config, tmp_path, tmp_path / "output")
    directory = tmp_path / "output" / "sample"
    assert verify_manifest(directory)["status"] == "ok"
    with pytest.raises(ValueError, match="Source group identity crosses dataset splits"):
        verify_manifest(directory, reject_cross_split=True)
    assert main(["verify", "--dataset-dir", str(directory), "--reject-cross-split"]) == 1
    report = audit_split_contamination(directory)
    assert report["group_audit_available"]
    assert report["group_cross_split_count"] == 1
    assert report["status"] == "fail"


@pytest.mark.parametrize("extension,train_group,val_group", [
    ("jsonl", {"book": 1, "part": 5}, {"part": 5, "book": 1}),
    ("jsonl", ["book", 5], ["book", 5]),
    ("jsonl", [], []),
    ("parquet", float("nan"), 1.0),
    ("parquet", float("inf"), 1.0),
    ("parquet", -float("inf"), 1.0),
])
def test_invalid_group_cannot_bypass_split_checks(tmp_path, extension, train_group, val_group):
    source = tmp_path / "raw"
    source.mkdir()
    files = {}
    for split, group in (("train", train_group), ("val", val_group), ("test", "other")):
        files[split] = f"{split}.{extension}"
        row = {"text": f"{split} distinct text", "family": group}
        path = source / files[split]
        if extension == "parquet":
            pq.write_table(pa.Table.from_pylist([row]), path)
        else:
            path.write_text(json.dumps(row), encoding="utf-8")
    config = {"datasets": [{"name": "sample", "path": "raw", "split_files": files, "group_field": "family"}]}
    with pytest.raises(ValueError, match="invalid group_field"):
        convert_datasets(config, tmp_path, tmp_path / "out")
    assert not (tmp_path / "out/sample").exists()


def test_full_near_scan_covers_cross_split_pairs_and_closes_on_limits(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    texts = {
        "train": "A long paragraph about the brown fox crossing a quiet forest path.",
        "val": "A long paragraph about the brown fox crossing a quiet forest road.",
        "test": "A long paragraph about the brown fox crossing a quiet forest lane.",
    }
    for split, value in texts.items():
        (source / f"{split}.jsonl").write_text(
            json.dumps({"text": value, "family": split}) + "\n", encoding="utf-8")
    entry = {"name": "sample", "path": "source", "group_field": "family",
             "split_files": {split: f"{split}.jsonl" for split in texts}}
    config = {"datasets": [entry]}
    convert_datasets(config, tmp_path, tmp_path / "complete")
    directory = tmp_path / "complete" / "sample"
    assert main(["near-duplicates", "--dataset-dir", str(directory), "--full-scan",
                 "--threshold", "0.5", "--max-docs", "3",
                 "--max-index-docs", "2", "--max-pairs", "10"]) == 0
    report = json.loads((directory / "near_duplicate_report.json").read_text())
    assert report["compared_documents"] == 3
    assert report["heldout_index_docs"] == 2
    assert 0 < report["heldout_index_shingles"] <= report["max_index_shingles"]
    assert report["candidate_pairs"] == report["review_pairs"] >= 1
    pending = audit_split_contamination(directory)
    assert pending["near_scope_complete"] is True
    assert pending["near_method"] == report["method"]
    assert pending["near_threshold"] == report["threshold"]
    review_file = tmp_path / "full-review.jsonl"
    review_file.write_text("".join(
        json.dumps({**json.loads(line), "decision": "distinct"}) + "\n"
        for line in (directory / "near_duplicate_review.jsonl").read_text().splitlines()
    ), encoding="utf-8")
    from eval.fixed_scoring import validate_split_audit

    complete = audit_split_contamination(directory, review_file=review_file)
    assert complete["status"] == "pass"
    audit_path = tmp_path / "split-audit.json"
    audit_path.write_text(json.dumps(complete), encoding="utf-8")
    assert validate_split_audit(directory, audit_path)["status"] == "pass"

    convert_datasets(config, tmp_path, tmp_path / "bounded")
    bounded = tmp_path / "bounded" / "sample"
    with pytest.raises(ValueError, match="max_index_postings"):
        near_duplicate_full_scan(bounded, threshold=0.5, max_index_postings=1)
    assert not (bounded / "near_duplicate_report.json").exists()
    assert not (bounded / "near_duplicate_review.jsonl").exists()

    with pytest.raises(ValueError, match="max_index_shingles"):
        near_duplicate_full_scan(bounded, threshold=0.5, max_index_shingles=1)
    assert not (bounded / "near_duplicate_report.json").exists()

    convert_datasets(config, tmp_path, tmp_path / "truncated")
    truncated = tmp_path / "truncated" / "sample"
    limited = near_duplicate_full_scan(truncated, threshold=0.5, max_pairs=1)
    assert limited["candidate_pairs"] > limited["review_pairs"] == 1
    assert limited["review_truncated"] is True
    assert audit_split_contamination(truncated)["status"] == "needs_review"


def test_exact_dedup_drop_prefers_validation_and_traces_rejections(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_jsonl(source / "train.jsonl", ["shared", "train only", "train only"])
    _write_jsonl(source / "val.jsonl", ["shared", "val only"])
    _write_jsonl(source / "test.jsonl", ["test only"])
    entry = {"name": "sample", "path": "source", "duplicate_policy": "drop", "split_files": {
        split: f"{split}.jsonl" for split in ("train", "val", "test")
    }}
    [manifest] = convert_datasets({"datasets": [entry], "rows_per_shard": 2}, tmp_path, tmp_path / "output")
    directory = tmp_path / "output" / "sample"
    assert manifest["quality_report"]["rows_after_quality_rules"] == 6
    assert manifest["quality_report"]["rows_after_exact_dedup"] == 4
    assert manifest["quality_report"]["exact_duplicates"]["dropped"] == 2
    assert manifest["quality_report"]["by_split"]["train"]["rows_accepted"] == 1
    assert manifest["quality_report"]["by_domain"]["general"]["rows_rejected"] == 2
    assert manifest["rows_skipped"] == 2
    assert manifest["files"][0]["rejection_splits"]["train"] == 2
    assert manifest["splits"]["train"]["shards"] == ["train/part-00000.parquet"]
    assert pq.read_table(directory / "train" / "part-00000.parquet")["text"].to_pylist() == ["train only"]
    val_sample = pq.read_table(directory / "val" / "part-00000.parquet").to_pylist()[0]["sample_id"]
    rejections = [json.loads(line) for line in (directory / "rejections.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rejections) == 2
    assert all(row["reason_codes"] == ["normalized_exact_duplicate"] for row in rejections)
    assert any(row["kept_sample_id"] == val_sample and row["split"] == "train" for row in rejections)
    assert verify_manifest(directory, reject_cross_split=True, require_split_identities=False)["status"] == "ok"
    split_audit = audit_split_contamination(directory)
    assert split_audit["exact_cross_split_count"] == 0
    assert split_audit["exact_cross_split_detected_count"] == 1
    assert split_audit["status"] == "needs_review"

    [audit] = convert_datasets({"datasets": [{**entry, "duplicate_policy": "audit"}], "rows_per_shard": 2}, tmp_path, tmp_path / "audit")
    assert audit["quality_report"]["rows_accepted"] == 6
    assert audit["cleaning_fingerprint"] != manifest["cleaning_fingerprint"]
    with pytest.raises(ValueError, match="duplicate_policy must be audit, drop, or error_cross_split"):
        convert_datasets({"datasets": [{**entry, "duplicate_policy": "unsupported"}], "rows_per_shard": 2}, tmp_path, tmp_path / "blocked")
    with pytest.raises(ValueError, match="cross dataset splits"):
        convert_datasets({"datasets": [{**entry, "duplicate_policy": "error_cross_split"}]}, tmp_path, tmp_path / "blocked")
    _write_jsonl(source / "val.jsonl", ["val only"])
    [strict] = convert_datasets({
        "datasets": [{**entry, "duplicate_policy": "error_cross_split"}]}, tmp_path, tmp_path / "strict")
    assert strict["quality_report"]["rows_accepted"] == 5
    assert not (tmp_path / "blocked" / "sample").exists()


def test_quality_summary_measures_domain_mix_before_and_after_filtering(tmp_path):
    datasets = []
    for domain, values in (("zh_web", ["a", "long text"]), ("code", ["print(1)"])):
        source = tmp_path / domain
        source.mkdir()
        _write_jsonl(source / "train.jsonl", values)
        _write_jsonl(source / "val.jsonl", [f"{domain} validation"])
        _write_jsonl(source / "test.jsonl", [f"{domain} testing"])
        datasets.append({"name": domain, "path": domain, "domain": domain, "split_files": {
            split: f"{split}.jsonl" for split in ("train", "val", "test")
        }})
    output = tmp_path / "output"
    convert_datasets({
        "datasets": datasets,
        "domain_quality_rules": {"zh_web": {"min_chars": 3}},
    }, tmp_path, output)
    summary = summarize_quality(output)
    assert summary["totals"] == {
        "rows_before_filter": 7, "rows_after_quality_rules": 6, "rows_after_exact_dedup": 6,
    }
    assert summary["domains"]["zh_web"]["share_before_filter"] == pytest.approx(4 / 7)
    assert summary["domains"]["zh_web"]["share_after_quality_rules"] == pytest.approx(0.5)
    assert main(["quality-summary", "--output-dir", str(output)]) == 0


def test_quality_review_is_stratified_and_requires_human_labels(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_jsonl(source / "train.jsonl", ["a", "train one", "train two", "train three"])
    _write_jsonl(source / "val.jsonl", ["validation"])
    _write_jsonl(source / "test.jsonl", ["testing"])
    config = {"datasets": [{
        "name": "review", "path": "source", "domain": "zh_web",
        "quality_rules": {"min_chars": 3},
        "split_files": {split: f"{split}.jsonl" for split in ("train", "val", "test")},
    }]}
    convert_datasets(config, tmp_path, tmp_path / "output")
    dataset = tmp_path / "output" / "review"
    first = tmp_path / "review.jsonl"
    second = tmp_path / "review2.jsonl"
    report = sample_quality_review(dataset, first, per_group=2, seed=7, include_accepted_text=True)
    sample_quality_review(dataset, second, per_group=2, seed=7, include_accepted_text=True)
    assert first.read_bytes() == second.read_bytes()
    assert report["strata"] == [
        {"domain": "zh_web", "decision": "accepted", "population": 5, "sampled": 2},
        {"domain": "zh_web", "decision": "rejected", "population": 1, "sampled": 1},
    ]
    rows = [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert all(row["sample_id"] and row["source_id"] and row["raw_sha256"] for row in rows)
    assert all(row["should_keep"] is None for row in rows)
    accepted = [row for row in rows if row["decision"] == "accepted"]
    rejected = [row for row in rows if row["decision"] == "rejected"]
    assert all(row["text"] for row in accepted)
    assert len(rejected) == 1 and "text" not in rejected[0]
    assert rejected[0]["source_file"] == "train.jsonl"
    assert rejected[0]["reason_codes"] == ["min_chars"]
    assert summarize_quality_review_labels(first)["strata"][1]["sample_error_rate"] is None
    accepted[0]["should_keep"] = False
    rejected[0]["should_keep"] = True
    first.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summary = summarize_quality_review_labels(first)
    assert summary["strata"][0]["sample_error_rate"] == 1.0
    assert summary["strata"][0]["labeled"] == 1
    assert summary["strata"][1]["sample_error_rate"] == 1.0
    assert main(["quality-review-labels", "--review-file", str(first)]) == 0
    third = tmp_path / "review3.jsonl"
    assert main(["quality-review", "--dataset-dir", str(dataset), "--output", str(third),
                 "--per-group", "2", "--seed", "7"]) == 0
    with pytest.raises(FileExistsError, match="already exists"):
        sample_quality_review(dataset, first)
    with pytest.raises(ValueError, match="cannot overwrite"):
        sample_quality_review(dataset, dataset / "rejections.jsonl")
    rows[0]["should_keep"] = "yes"
    first.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="should_keep"):
        summarize_quality_review_labels(first)


def test_lccc_manifest_integrity(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {s: s + ".json" for s in ("train", "val", "test")}
    for split, name in files.items():
        (raw / name).write_text(json.dumps([[split, "你好"], ["共同", "再见"]]))
    config = dict(datasets=[dict(name="lccc", path="raw", record_type="dialogue_turns",
                                 split_files=files, duplicate_policy="drop")])
    [manifest] = convert_datasets(config, tmp_path, tmp_path / "out", preserve_turns=True)
    dataset = tmp_path / "out/lccc"
    path = dataset / "manifest.json"
    assert verify_manifest(dataset, reject_cross_split=True, require_split_identities=False)["verified_shards"] == 3
    shards = manifest["splits"]["train"]["shards"]
    shards.append(shards[0])
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Duplicate or misplaced"):
        verify_manifest(dataset)
    shards.pop()
    manifest["quality_report"]["exact_duplicates"]["cross_split"] = 0
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="quality_report differs"):
        verify_manifest(dataset)
