"""Read the synthetic corpus through the real audit, conversion and dialogue paths."""

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from data.corpus_config import load_corpus_config
from data.data_auditor import audit
from data.data_auditor.data_reader.loader import iter_records
from data.data_auditor.data_reader.normalizer import normalize_record
from data.data_auditor.rules.registry import rules_for_source
from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import verify_manifest
from scripts.check_clean_dialogues import check
from scripts.clean_dialogues import publish
from tasks.lccc import LCCC

ROOT = Path(__file__).parent / "corpora"
CONFIG = ROOT / "pipeline.yaml"
SOURCES = {s["source_id"]: s for s in audit.load_sources(CONFIG)}

# The expected decisions are deliberately kept out of the source rows.
AUDIT_HITS = {
    "empty_text": {"empty", "space", "py_spaces"},
    "unicode_integrity": {"at_ratio", "over_ratio", "nul", "c1", "multi_reason",
                          "nul_in_code", "bad_decode", "py_nul"},
    "dialogue_pair": {
        "odd", "odd_long", "missing_answer", "empty_reply", "invisible_reply", "empty_tail",
        "marker_in_tail", "val_pairs", "test_no_reply", "orphan", "null_role", "object_role",
        "list_role", "non_string_content", "blank", "null_answer", "continued", "final_user",
    },
    "python_syntax": {"py_bad"},
}
REJECTIONS = {
    "reader_error": {"empty", "space"},
    "min_chars": {"one"},
    "max_chars": {"over"},
    "max_replacement_ratio": {"over_ratio", "multi_reason"},
    "max_control_ratio": {"nul", "c1", "multi_reason"},
    "normalized_exact_duplicate": {"nfc_repeat", "newline_repeat", "heldout_copy"},
}
QUARANTINE = {
    "repeated_character": {"twelve"},
    "duplicate_dialogue": {"repeat_chinese", "repeat_ending"},
    "no_complete_pair": {"missing_answer"},
    "empty_message": {"empty_reply", "invisible_reply"},
    "invalid_tail": {"empty_tail"},
    "chat_marker": {"marker_in_question", "marker_in_tail"},
    "invalid_character": {"nul_in_code", "bad_decode"},
    "symbols_only": {"symbols"},
    "contact_spam": {"ad", "ad_fullwidth"},
    "heldout_overlap": {"test_prompt", "val_prompt", "test_flat", "val_pairs", "val_test_overlap"},
}
OVERLAPS = {
    # The validation example is itself quarantined. Its prompt stays protected.
    "test_prompt": ["prompt_vs_test", "prompt_vs_val"],
    "val_prompt": ["prompt_vs_val"],
    "test_flat": ["flat_vs_test"],
    "val_pairs": ["prompt_vs_val", "sft_vs_val"],
    "val_test_overlap": ["prompt_vs_test"],
}


def _reasons(labels, case):
    return {reason for reason, cases in labels.items() if case in cases}


def _examples():
    for source, options in SOURCES.items():
        base = audit.PROJECT_ROOT / options["path"]
        for path in sorted(base.glob("*.jsonl")) if base.is_dir() else [base]:
            for position, line in enumerate(path.read_bytes().splitlines(), 1):
                row = json.loads(line)
                yield row["case"], (source, path.name, position), row


EXAMPLES = list(_examples())


@pytest.fixture(scope="module")
def audited():
    records = {}
    for source in SOURCES.values():
        for record in iter_records(source, base_dir=audit.PROJECT_ROOT):
            key = record.source_id, Path(record.source_file).name, record.source_record
            assert key not in records and record.read_error is None
            records[key] = record
    assert len(records) == len(EXAMPLES)
    return records


@pytest.mark.parametrize("case,key,raw", EXAMPLES, ids=[case for case, _, _ in EXAMPLES])
def test_synthetic_record(case, key, raw, audited):
    source = SOURCES[key[0]]
    record = audited[key]
    result = normalize_record(record, source)
    assert result.success, result.issues
    sample = result.sample
    outcomes = {rule.rule_id: rule.evaluate(sample).status for rule in rules_for_source(source)}
    assert outcomes and set(outcomes.values()) <= {"pass", "hit", "not_applicable"}
    assert {rule for rule, status in outcomes.items() if status == "hit"} == _reasons(AUDIT_HITS, case)
    if key[0] == "python":
        assert [m.text for m in sample.messages] == [raw["snippet"]]
        assert (outcomes["python_syntax"] == "not_applicable") == (case in {"py_nul", "py_spaces"})
    if key[0] == "articles":
        assert [m.text for m in sample.messages] == [raw["doc"]["body"]]
    if key[0] == "dialogue":
        assert [m.text for m in sample.messages] == raw["turns"]
        assert [m.role for m in sample.messages] == ["user", "assistant"] * (len(raw["turns"]) // 2) + (
            ["user"] if len(raw["turns"]) % 2 else []
        )
    if key[0] == "messages":
        expected_roles = {
            "sharegpt": ["user", "assistant", "user", "assistant"],
            "tool": ["system", "user", "assistant", "tool", "assistant"],
            "orphan": ["assistant", "user"],
            "null_role": ["unknown", "assistant"],
            "object_role": ["unknown", "assistant"],
            "list_role": ["unknown", "assistant"],
            "continued": ["user", "user", "assistant"],
            "final_user": ["user", "assistant", "user"],
        }
        assert [m.role for m in sample.messages] == expected_roles.get(case, ["user", "assistant"])
        if "messages" in raw:
            texts = [m["content"] if isinstance(m["content"], str) else None for m in raw["messages"]]
        elif "conversations" in raw:
            texts = [m["value"] for m in raw["conversations"]]
        elif "question" in raw:
            texts = [raw["question"], raw["answer"]]
        else:
            texts = [raw["prompt"], raw["response"]]
        assert [m.text for m in sample.messages] == texts
    assert record.raw == raw


def test_structure_includes_every_case_exactly_once(tmp_path):
    cases = [case for case, _, _ in EXAMPLES]
    assert len(set(cases)) == len(cases)
    for labels in (AUDIT_HITS, REJECTIONS, QUARANTINE):
        assert set.union(*labels.values()) <= set(cases)
    output = tmp_path / "no-reports"
    summary = audit.run_audit(CONFIG, output, write_reports=False, collect_structure=True)
    assert not output.exists()
    assert summary["records"] == {"total": 100, "processed": 100, "failed": 0}
    assert not summary["source_errors"]
    sources = summary["sources"]
    assert sources["dialogue"]["by_type"] == {"single": 40, "multi": 2, "unknown": 3}
    assert sources["messages"]["by_type"] == {"single": 7, "multi": 1, "unknown": 7}
    assert sources["messages"]["issues"]["unknown_role"] == 2
    assert sources["articles"]["fields"]["$.doc.body"] == {"str": 34}
    assert sources["articles"]["layouts"] == {"text": 34}
    assert sources["python"]["rule_hits"] == {"python_syntax": 1, "unicode_integrity": 1, "empty_text": 1}
    assert {k: v["hit"] for k, v in summary["rules"].items() if v["hit"]} == {
        k: len(v) for k, v in AUDIT_HITS.items()
    }


def _rows(folder):
    for path in sorted(folder.rglob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            yield path.relative_to(folder).parts[0], row


def test_synthetic_outputs_and_sft_pairs(tmp_path):
    before = {p: p.read_bytes() for p in ROOT.rglob("*.jsonl")}
    config = load_corpus_config(CONFIG.read_bytes())
    out = tmp_path / "converted"
    convert_datasets(config, audit.PROJECT_ROOT, out, preserve_turns=True)
    articles = out / "articles"
    assert verify_manifest(articles, reject_cross_split=True, require_split_identities=False)["status"] == "ok"
    pending = {key: row for _, key, row in EXAMPLES if key[0] in ("articles", "dialogue")}
    # A raw LCCC reader can also be used before classification. It should
    # never present an invisible answer as a supervised reply.
    direct = LCCC(out / "dialogue", "train")
    empty_cases = set()
    for i in range(len(direct)):
        decision = direct.get_example_decision(i)
        raw = pending["dialogue", decision["source_file"], decision["source_position"]]
        if raw["case"] in QUARANTINE["empty_message"]:
            assert decision["reason_code"] == "empty_message", raw["case"]
            assert direct[i] is None
            empty_cases.add(raw["case"])
    assert empty_cases == QUARANTINE["empty_message"]

    view = tmp_path / "view"
    publish(out / "dialogue", view)
    assert check(view)["status"] == "PASS"
    result = check(view, source=out / "dialogue")
    assert result["status"] == "PASS"
    assert result["reconciliation"] == {"input": 45, "accepted": 26, "quarantine": 19}
    assert verify_manifest(view / "accepted", reject_cross_split=True, require_split_identities=False)["status"] == "ok"

    # Compare with the original files independently of the production reader.
    expected_sft = {}
    expected_log = {}
    assert set(OVERLAPS) == QUARANTINE["heldout_overlap"]
    for kind, folder in (("articles", articles), ("accepted", view / "accepted"),
                         ("quarantine", view / "quarantine")):
        for split, row in _rows(folder):
            dataset = "articles" if kind == "articles" else "dialogue"
            raw = pending.pop((dataset, row["source_file"], row["source_position"]))
            case = raw["case"]
            assert row["source_file"] == f"{split}.jsonl", case
            if kind == "articles":
                assert not _reasons(REJECTIONS, case), case
                assert row["text"] == raw["doc"]["body"], case
            else:
                turns = raw["turns"]
                reasons = _reasons(QUARANTINE, case)
                assert (kind == "quarantine") == bool(reasons), case
                assert row["reason"] == next(iter(reasons), ""), case
                assert row["hits"] == OVERLAPS.get(case, []), case
                assert row["turns"] == turns and row["text"] == "\n".join(turns), case
                if kind == "accepted":
                    expected_sft[split, row["sample_id"]] = [
                        {"role": role, "content": content}
                        for q, a in zip(turns[::2], turns[1::2], strict=False)
                        for role, content in (("user", q), ("assistant", a))
                    ]
                else:
                    expected_log[split, row["sample_id"]] = (case, row["reason"], row["hits"])
            print(case, row.get("reason") or "kept", *row.get("hits", []), repr(row["text"]))

    for line in (view / "accepted/rejections.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        case, reason, hits = expected_log.pop((row["split"], row["sample_id"]))
        assert row["reason_codes"] == [reason] and row["hits"] == hits, case
        assert "text" not in row and "turns" not in row
    assert not expected_log

    for line in (articles / "rejections.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        raw = pending.pop(("articles", row["source_file"], row["source_position"]))
        assert set(row["reason_codes"]) == _reasons(REJECTIONS, raw["case"]), raw["case"]
        assert "text" not in row and "doc" not in row
        print(raw["case"], row["reason_codes"], repr(raw["doc"]["body"]))
    assert not pending
    assert len(expected_sft) == 26
    assert sum(len(messages) // 2 for messages in expected_sft.values()) == 28
    for split in ("train", "val", "test"):
        loader = LCCC(view / "accepted", split, include_identity=True)
        for i in range(len(loader)):
            item = loader[i]
            assert item["messages"] == expected_sft.pop((split, item["sample_id"]))
    assert not expected_sft
    assert all(p.read_bytes() == data for p, data in before.items())


def test_changing_shard_size_preserves_kept_rows_and_quarantine(tmp_path):
    """The first retained duplicate and all original positions must stay stable."""
    config = load_corpus_config(CONFIG.read_bytes())
    snapshots = []
    for size in (2, 64):
        base = tmp_path / str(size)
        out, view = base / "converted", base / "view"
        settings = {**config, "rows_per_shard": size}
        manifests = convert_datasets(settings, audit.PROJECT_ROOT, out, preserve_turns=True)
        assert manifests == convert_datasets(settings, audit.PROJECT_ROOT, out, preserve_turns=True,
                                            reuse_existing=True)
        publish(out / "dialogue", view)
        assert check(view, source=out / "dialogue")["status"] == "PASS"
        snapshot = {}
        for folder in (out / "articles", view / "accepted", view / "quarantine"):
            snapshot[folder.name] = sorted(_rows(folder), key=lambda item: item[1]["sample_id"])
            if folder.name != "quarantine":
                rejected = (folder / "rejections.jsonl").read_bytes().splitlines()
                snapshot[folder.name + "_reasons"] = sorted(map(json.loads, rejected), key=lambda r: r["sample_id"])
        snapshots.append(snapshot)
    assert snapshots[0] == snapshots[1]
