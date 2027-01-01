"""Synthetic regression cases for text audit, conversion and clean admission."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from openpyxl import load_workbook

from data.cli import main as data_main
from data.data_auditor import audit
from data.data_auditor.publication import CURRENT, OUTPUT_NAMES, current_report_directory
from data.data_auditor.data_reader.loader import iter_records
from data.data_auditor.data_reader.normalizer import normalize_record
from data.data_auditor.data_reader.schemas import SourceRecord
from data.data_auditor.rules.dataset import DIALOGUE_PAIR
from nanochat.training_ops.quality import audit_sources


def jsonl(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def spec(path, name="s", **opts):
    return dict(source_id=name, path=str(path), format=path.suffix[1:] or "jsonl", **opts)


def run(root, *sources, reports=False):
    config = root / "audit.yaml"
    config.write_text(json.dumps(dict(sources=sources)), encoding="utf-8")
    return audit.run_audit(config, root / "reports", project_root=root,
                           collect_structure=True, write_reports=reports)


def train_spec(root, split, rows, reader=None):
    path = jsonl(root / f"{split}.jsonl", *rows)
    return dict(source_id=split, path=path, split=split, reader=reader or {},
                dataset_name="review", dataset_version="v1", license="synthetic",
                created_at="2026-12-26")


def clean(root, *sources, **options):
    return audit_sources(list(sources), options={"policy": "quarantine", **options},
                         output=root / "clean")


def accepted(root):
    return [json.loads(line) for f in (root / "clean").glob("*.accepted.jsonl")
            for line in f.read_text(encoding="utf-8").splitlines()]


def test_T01_selected_body_must_participate_in_split_check(tmp_path):
    def make(split):
        row = {"body": "同一份评测正文", "prompt": split+"问题", "response": split+"答案"}
        return train_spec(tmp_path, split, [row], {"text_field": "body"})
    result = clean(tmp_path, make("train"), make("validation"))
    assert result["status"] == "BLOCKED", (result["status"], result["leakage"], len(accepted(tmp_path)))
    assert result["leakage"].get("normalized", 0) >= 1
    assert not accepted(tmp_path)


@pytest.mark.parametrize("same_body", [True, False])
def test_T01_clean_cli_uses_explicit_nested_columns(tmp_path, capsys, same_body):
    sources = []
    for split in ("train", "validation"):
        row = {"doc.body": "统一正文" if same_body else split + "正文",
               "doc": {"body": split + "内层"}, "prompt": split + "问题"}
        source = train_spec(tmp_path, split, [row], {"text_columns": ["doc.body"]})
        source["path"] = str(source["path"])
        sources.append(source)
    config = tmp_path / "clean.yaml"
    config.write_text(json.dumps(dict(sources=sources, options={"policy": "quarantine"},
                                      output_dir="clean")), encoding="utf-8")
    assert data_main(["clean", "--config", str(config)]) == (2 if same_body else 0)
    printed = json.loads(capsys.readouterr().out)
    manifest = json.loads((tmp_path / "clean/manifest.json").read_bytes())
    assert manifest == printed
    assert manifest["sources"][1]["layouts"] == {"selected_text": 1}
    assert len(accepted(tmp_path)) == int(not same_body)
    assert len(list((tmp_path / "clean").glob("*.accepted.jsonl"))) == 1
    assert len(list((tmp_path / "clean").glob("*.quarantine.jsonl"))) == 1
    quarantine, = (tmp_path / "clean").glob("*.quarantine.jsonl")
    findings = list((tmp_path / "clean").glob("*.findings.jsonl"))
    assert len(findings) == 2
    assert len(quarantine.read_bytes().splitlines()) == int(same_body)
    if same_body:
        assert "duplicate_normalized" in json.loads(quarantine.read_bytes())["issues"]
    else:
        assert accepted(tmp_path)[0]["doc.body"] == "train正文"


def test_T01_selected_body_must_reach_replacement_filter(tmp_path):
    row = {"body": "训练正文\ufffd", "prompt": "天气怎么样", "response": "很晴朗"}
    source = train_spec(tmp_path, "train", [row], {"text_field": "body"})
    result = clean(tmp_path, source, reject=["max_replacement_ratio"])
    assert result["sources"][0]["findings"].get("max_replacement_ratio") == 1
    assert not accepted(tmp_path)


@pytest.mark.parametrize("row, reader", [
    ({"prompt": "问题", "chosen": "\u200b"}, {}),
    ({"turns": ["问题", "\u200b"]}, {"record_type": "dialogue_turns", "text_field": "turns"}),
], ids=["chosen", "turns"])
def test_T02_invisible_answer_must_not_enter_accepted(tmp_path, row, reader):
    result = clean(tmp_path, train_spec(tmp_path, "train", [row], reader))
    assert result["sources"][0]["findings"].get("empty_answer") == 1
    assert not accepted(tmp_path)


def test_T03_required_text_columns_use_raw_data(tmp_path):
    valid = {"instruction": "正常指令", "output": "正确输出"}
    blank = {"instruction": "另一条指令", "output": "\u200b"}
    fields = {"text_columns": ["instruction", "output"]}
    result = clean(tmp_path, train_spec(tmp_path, "train", [valid, blank], fields),
                   rules={"required_text_columns": ["output"]})
    stats = result["sources"][0]
    assert stats["findings"].get("required_text_columns") == 1
    assert stats["parsed"] == 2
    # 已命中规则。是否拒绝另由清洗策略控制，本测试不假定命中等于拒绝。


def test_T03_required_text_column_reject_is_explicit_and_unselected_is_config_error(tmp_path):
    valid = {"instruction": "\t正文\u200d👩\n", "output": " 代码\n"}
    blank = {"instruction": "另一个问题", "output": "\ufeff\u200b"}
    missing = {"instruction": "缺列"}
    invalid = {"instruction": "类型错误", "output": 42}
    source = train_spec(tmp_path, "train", [valid, blank, missing, invalid],
                        {"text_columns": ["instruction", "output"]})
    audit = clean(tmp_path, source, rules={"required_text_columns": ["output"]},
                  reject=["required_text_columns"])
    counts = audit["sources"][0]["findings"]
    assert {code: counts.get(code) for code in
            ("required_text_columns", "missing_text_field", "invalid_text_field_type")} == {
                "required_text_columns": 1, "missing_text_field": 1, "invalid_text_field_type": 1}
    assert accepted(tmp_path) == [valid]
    with pytest.raises(ValueError, match="required_text_columns"):
        audit_sources([source], options={"rules": {"required_text_columns": ["unselected"]}})


def test_T04_json_decimal_embeddings_are_supported(tmp_path):
    rows = [{"text": t, "embedding_model": "local", "embedding": [0.6, 0.8]}
            for t in ("甲乙", "丙丁")]
    result = clean(tmp_path, train_spec(tmp_path, "train", rows), semantic_model="local")
    assert result["semantic"]["confirmed"] == 1
    assert result["semantic"]["dimensions"] == 2
    assert accepted(tmp_path) == rows


def test_control_integer_embedding(tmp_path):
    row = {"text": "甲乙", "embedding_model": "local", "embedding": [3, 4]}
    result = clean(tmp_path, train_spec(tmp_path, "train", [row]), semantic_model="local")
    assert result["semantic"]["status"] == "COMPUTED"


def test_A01_ambiguous_mapping_must_not_hide_explicit_body(tmp_path):
    p = jsonl(tmp_path / "a.jsonl", {"q": "问题", "a": "答案", "body": "坏\ufffd"})
    src = spec(p, field_mapping={"q": "question", "a": "answer", "body": "text"})
    result = run(tmp_path, src)
    # 合法方案是明确拒绝冲突配置，或遵守声明的正文优先级。
    assert result["sources"]["s"]["source_errors"] == 1 or result["rules"]["unicode_integrity"]["hit"] == 1


def test_A01_mixed_list_must_not_supply_missing_field(tmp_path):
    p = jsonl(tmp_path / "a.jsonl", [{"note": "标签"}, "未映射列"])
    result = run(tmp_path, spec(p, field_mapping={"doc.body": "text"}))
    view = result["sources"]["s"]
    assert view["normalization_failures"] == 1 and view["issues"].get("unmapped_record") == 1


def test_A01_dialogue_turns_does_not_ignore_qa_mapping(tmp_path):
    p = jsonl(tmp_path / "a.jsonl", {"ask": "问", "ans": "答", "text": ["错列", "错答"]})
    src = spec(p, record_type="dialogue_turns", field_mapping={"ask": "question", "ans": "answer"})
    result = run(tmp_path, src)
    assert result["sources"]["s"]["source_errors"] == 1


@pytest.mark.parametrize("turns, expected", [
    (["问甲", " ", "", "答乙"], "unknown"),
    (["问甲", "答甲", "问乙", "\u200b", "", "答丙"], "single"),
])
def test_A02_blank_turn_breaks_pairing(turns, expected):
    rec = SourceRecord("s", "t.jsonl", 1, turns)
    sample = normalize_record(rec, {"format": "jsonl", "record_type": "dialogue_turns"}).sample
    assert [m.text for m in sample.messages] == turns
    assert DIALOGUE_PAIR.evaluate(sample).status == "hit"
    assert sample.sample_type == expected


def test_control_unanswered_tail_and_tool_continuation():
    roles = ["user", "assistant", "tool", "assistant", "user"]
    chat = [{"role": role, "content": "原文"} for role in roles]
    rec = SourceRecord("s", "t.jsonl", 1, {"messages": chat})
    sample = normalize_record(rec, {"format": "jsonl"}).sample
    assert sample.sample_type == "single" and sample.issues == ("missing_reply",)
    assert len(sample.messages) == 5


def test_A03_projected_column_does_not_imply_absence(tmp_path):
    p = tmp_path / "d.parquet"
    pq.write_table(pa.table({"text": ["正文"], "license": ["CC0"]}), p)
    s = spec(p, columns=["text"], required_fields=["license"])
    r = run(tmp_path, s)
    assert r["sources"]["s"]["source_errors"] == 1
    assert r["records"]["total"] == 0


def test_A03_required_fields_distinguish_null_missing_false_and_zero(tmp_path):
    p = tmp_path / "d.parquet"
    pq.write_table(pa.table({"text": ["正文", "正文"], "flag": [False, None], "count": [0, 0]}), p)
    r = run(tmp_path, spec(p, columns=["text", "flag", "count"], required_fields=["flag", "count"]))
    assert r["rules"]["required_fields"]["pass"] == r["rules"]["required_fields"]["hit"] == 1
    r = run(tmp_path, spec(p, required_fields=["missing"]))
    assert r["rules"]["required_fields"]["hit"] == 2


def test_A04_date_conversion_must_not_stop_following_sources(tmp_path):
    p = tmp_path / "d.parquet"
    pq.write_table(pa.table({"text": ["甲", "乙", "丙"], "ts": pa.array([0, 2932897, 1], type=pa.date32())}), p)
    ok = jsonl(tmp_path / "good.jsonl", {"text": "有效正文"})
    r = run(tmp_path, spec(p), spec(ok, name="good"))
    assert r["sources"]["good"]["normalized"] == 1
    assert r["sources"]["s"]["normalized"] == 2
    assert r["sources"]["s"]["read_failures"] == 1
    assert audit.main(["--config", str(tmp_path / "audit.yaml"), "--no-reports"]) == 1
    rows = list(iter_records(spec(p), base_dir=tmp_path))
    assert [(row.source_record, bool(row.read_error)) for row in rows] == [(1, False), (2, True), (3, False)]
    config = tmp_path / "convert.yaml"
    config.write_text(json.dumps({"datasets": [{"name": "broken", "path": p.name, "format": "parquet"}]}))
    out = tmp_path / "converted"
    assert data_main(["convert", "--config", str(config), "--dataset-path", str(tmp_path),
                      "--output-dir", str(out)]) != 0
    assert not (out / "broken" / "manifest.json").exists()


def test_A05_publication_failure_keeps_one_generation(tmp_path, monkeypatch):
    p = jsonl(tmp_path / "a.jsonl", {"text": "原记录"})
    old = run(tmp_path, spec(p), reports=True)["audit_run_id"]
    out = tmp_path / "reports"
    real_replace = Path.replace
    pinned = current_report_directory(out)

    def replace(path, target):
        if Path(target) == out / CURRENT:
            raise OSError("synthetic publication pointer error")
        return real_replace(path, target)

    monkeypatch.setattr(Path, "replace", replace)
    jsonl(p, {"text": "新记录"})
    with pytest.raises(OSError, match="synthetic"):
        run(tmp_path, spec(p), reports=True)
    ids = {json.loads(line)["audit_run_id"]
           for line in (out / "findings.jsonl").read_text(encoding="utf-8").splitlines()}
    ids.add(json.loads((out / "statistics.json").read_text(encoding="utf-8"))["audit_run_id"])
    workbook = load_workbook(out / "report.xlsx", read_only=True)
    try:
        ids.add(dict(workbook["Summary"].values)["Audit run"])
    finally:
        workbook.close()
    assert ids == {old}
    assert current_report_directory(out) == pinned
    assert (pinned / "manifest.json").is_file()


def test_A05_pinned_reader_can_read_after_publish_and_verify_empty_findings(tmp_path):
    p = jsonl(tmp_path / "a.jsonl", {"text": "第一代"})
    old = run(tmp_path, spec(p), reports=True)["audit_run_id"]
    out = tmp_path / "reports"
    pinned = current_report_directory(out)
    result = run(tmp_path, reports=True)
    assert result["audit_run_id"] != old
    assert (out / "findings.jsonl").read_bytes() == b""
    assert json.loads((current_report_directory(out) / "manifest.json").read_bytes())["audit_run_id"] == result["audit_run_id"]
    assert json.loads((pinned / "statistics.json").read_bytes())["audit_run_id"] == old
    assert {json.loads(line)["audit_run_id"] for line in (pinned / "findings.jsonl").read_bytes().splitlines()} == {old}


@pytest.mark.parametrize("missing", (*OUTPUT_NAMES, "manifest.json"))
def test_current_report_rejects_incomplete_generation(tmp_path, missing):
    p = jsonl(tmp_path / "a.jsonl", {"text": "原记录"})
    run(tmp_path, spec(p), reports=True)
    out = tmp_path / "reports"
    pinned = current_report_directory(out)
    (pinned / missing).unlink()
    with pytest.raises(OSError, match="Invalid audit report generation"):
        current_report_directory(out)


@pytest.mark.parametrize("alias", OUTPUT_NAMES[1:])
def test_A05_legacy_migration_interruption_keeps_all_old_files(tmp_path, monkeypatch, alias):
    p = jsonl(tmp_path / "a.jsonl", {"text": "原记录"})
    old = run(tmp_path, spec(p), reports=True)["audit_run_id"]
    out = tmp_path / "reports"
    old_contents = {name: (out / name).read_bytes() for name in OUTPUT_NAMES}
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    for name, contents in old_contents.items():
        (legacy / name).write_bytes(contents)
    original = Path.replace

    def replace(path, target):
        if Path(target) == legacy / alias:
            raise OSError("synthetic legacy migration interruption")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="legacy migration interruption"):
        audit.run_audit(tmp_path / "audit.yaml", legacy)
    assert {name: (legacy / name).read_bytes() for name in OUTPUT_NAMES} == old_contents
    pinned = current_report_directory(legacy)
    assert json.loads((pinned / "manifest.json").read_bytes())["audit_run_id"] == old


def test_A05_concurrent_publishers_keep_all_pinned_generations(tmp_path):
    p = jsonl(tmp_path / "a.jsonl", {"text": "并发语料"})
    config = tmp_path / "concurrent.yaml"
    config.write_text(json.dumps(dict(sources=[spec(p)])), encoding="utf-8")
    out = tmp_path / "reports"
    previous = audit.run_audit(config, out)
    pinned = current_report_directory(out)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(audit.run_audit, config, out) for _ in range(2)]
        runs = {job.result()["audit_run_id"] for job in futures}
    assert len(runs) == 2
    assert json.loads((pinned / "statistics.json").read_bytes())["audit_run_id"] == previous["audit_run_id"]
    current = current_report_directory(out)
    run_id = json.loads((current / "manifest.json").read_bytes())["audit_run_id"]
    assert run_id in runs
    assert {json.loads(line)["audit_run_id"] for line in (current / "findings.jsonl").read_bytes().splitlines()} == {run_id}


def test_A06_bad_yaml_date_has_cli_exit_2(tmp_path):
    config = tmp_path / "a.yaml"
    config.write_text("sources: []\ndate: 2026-02-29\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        audit.main(["--config", str(config), "--no-reports"])
    assert exc.value.code == 2


@pytest.mark.parametrize("order,bom", [("le", b"\xff\xfe"), ("be", b"\xfe\xff")])
def test_A07_utf16_recover_at_aligned_newline(tmp_path, order, bom):
    p = tmp_path / "u.jsonl"
    text = '{"text":"好"}\n{"text":"\ud800"}\n{"text":"对"}\n'
    text = text.replace("\n", "\r\n")
    p.write_bytes(bom + text.encode(f"utf-16-{order}", errors="surrogatepass"))
    rows = list(iter_records(spec(p, encoding="auto"), base_dir=tmp_path))
    assert [(r.source_record, bool(r.read_error)) for r in rows] == [(1, False), (2, True), (3, False)]
    assert [rows[i].raw["text"] for i in (0, 2)] == ["好", "对"]


def test_A07_utf16_preserves_lines_across_blocks_and_reports_truncated_tail(tmp_path):
    p = tmp_path / "u.jsonl"
    text = json.dumps({"text": "b" * 12000}) + '\r\n{"text":"\\ud800"}\r\n{"text":"end"}\r\n'
    p.write_bytes(text.encode("utf-16") + b"\x61")
    rows = list(iter_records(spec(p, encoding="auto"), base_dir=tmp_path))
    assert [(row.source_record, bool(row.read_error)) for row in rows] == [
        (1, False), (2, False), (3, False), (None, True),
    ]
    assert rows[1].raw["text"] == "\ud800"
    assert rows[-1].read_error_scope == "document"
    result = run(tmp_path, spec(p, name="fixture", encoding="auto"))
    assert result["sources"]["fixture"]["source_errors"] == 1
    assert result["sources"]["fixture"]["coverage"]["incomplete_read"]


def test_control_explicit_columns_and_legacy_hit_semantics(tmp_path):
    p = jsonl(tmp_path / "a.jsonl", {"text": "异常\ufffd", "prompt": "问", "response": "答"})
    r = run(tmp_path, spec(p, text_field="text"))
    assert r["records"] == {"total": 1, "processed": 1, "failed": 0}
    assert r["rules"]["unicode_integrity"]["hit"] == 1
    assert audit.main(["--config", str(tmp_path / "audit.yaml"), "--no-reports"]) == 0


@pytest.mark.parametrize("case, reason", [
    ("extension", "conversion_only_files"), ("root", "audit_only_files"), ("layout", "text_mismatches"),
])
def test_R01_R02_reconciliation_detects_file_and_field_drift(tmp_path, case, reason):
    root = tmp_path / "raw"
    for part in ("train", "val", "test"):
        jsonl(root / part / "a.jsonl", {"text": part + "正文"})
    record = {"text": "新正文\ufffd"}
    if case == "layout":
        record.update(prompt="问题", response="答案")
    name = "b.ndjson" if case == "extension" else "b.jsonl"
    jsonl((root if case == "root" else root / "train") / name, record)
    conversion_config = tmp_path / "configs" / "conversion.yaml"
    conversion_config.parent.mkdir()
    conversion = {"datasets": [dict(name="probe", path="raw", format="jsonl")]}
    conversion_config.write_text(json.dumps(conversion), encoding="utf-8")
    config = tmp_path / "sources.yaml"
    config.write_text(json.dumps({"sources": [spec(root, name="probe")]}), encoding="utf-8")
    result = audit.run_audit(config, tmp_path / "reports", project_root=tmp_path,
                             conversion_config=conversion_config, conversion_root=tmp_path, write_reports=False)
    assert result["reconciliation"]["status"] == "mismatch"
    assert result["reconciliation"]["differences"][reason] == 1
    sources = [spec(root / part / "a.jsonl", name=part, conversion_dataset="probe", text_field="text")
               for part in ("train", "val", "test")]
    if case != "root":
        sources.append(spec(root / "train" / name, name="extra", conversion_dataset="probe", text_field="text"))
    config.write_text(json.dumps({"sources": sources}), encoding="utf-8")
    conversion["datasets"][0]["quality_rules"] = {"max_replacement_ratio": 0}
    conversion_config.write_text(json.dumps(conversion), encoding="utf-8")
    assert data_main(["convert", "--config", str(conversion_config), "--dataset-path", str(tmp_path),
                      "--output-dir", str(tmp_path / "out")]) == 0
    assert data_main(["verify", "--dataset-dir", str(tmp_path / "out" / "probe")]) == 0
    matched = audit.run_audit(config, tmp_path / "reports", project_root=tmp_path,
                              conversion_config=conversion_config, conversion_root=tmp_path,
                              conversion_output=tmp_path / "out",
                              write_reports=False)
    assert matched["reconciliation"]["status"] == "match"
    assert matched["reconciliation"]["artifacts"]["recorded_accepted"] == 3
    assert matched["reconciliation"]["artifacts"].get("recorded_rejection", 0) == int(case != "root")


def test_reconciliation_detects_input_changed_while_sealing_reports(tmp_path, monkeypatch):
    from data.data_auditor import publication

    source = jsonl(tmp_path / "raw/a.jsonl", {"text": "第一版正文"})
    config = tmp_path / "sources.yaml"
    config.write_text(json.dumps({"sources": [spec(source, name="probe")]}), encoding="utf-8")
    conversion = tmp_path / "conversion.yaml"
    conversion.write_text(json.dumps({"datasets": [dict(name="probe", path="raw", format="jsonl")]}),
                          encoding="utf-8")
    out = tmp_path / "reports"
    options = dict(project_root=tmp_path, conversion_config=conversion, conversion_root=tmp_path)
    audit.run_audit(config, out, **options)
    previous = current_report_directory(out)
    seal = publication._seal

    def change_input(directory):
        seal(directory)
        jsonl(source, {"text": "已经替换正文"})

    monkeypatch.setattr(publication, "_seal", change_input)
    with pytest.raises(audit.AuditConfigError, match="输入发生变化"):
        audit.run_audit(config, out, **options)
    assert current_report_directory(out) == previous


def test_R03_preference_rule_checks_negative_and_equal_pairs(tmp_path):
    p = tmp_path / "prefs.tsv"
    p.write_text("split\tgroup_id\tdomain\tprompt\tchosen\trejected\n"
                 "train\t1\ta\t问题一\t回答\t坏\ufffd\n"
                 "train\t2\ta\t问题二\t相同\t相同\n", encoding="utf-8")
    sources = audit.load_sources(audit.AUDITOR_DIR / "sources.zh.yaml")
    source = next(s for s in sources if s["source_id"] == "dialogue_zh")
    r = run(tmp_path, dict(source, path=str(p)))
    assert r["records"]["total"] == 2
    assert r["rules"]["preference_integrity"]["hit"] == 2


def test_R03_shipped_preference_sample_has_31_applicable_records(tmp_path):
    sources = audit.load_sources(audit.AUDITOR_DIR / "sources.zh.yaml")
    source = next(s for s in sources if s["source_id"] == "dialogue_zh")
    result = run(tmp_path, dict(source, path=str(audit.PROJECT_ROOT / source["path"])))
    assert result["records"] == {"total": 31, "processed": 31, "failed": 0}
    assert result["rules"]["preference_integrity"]["applicable"] == 31


@pytest.mark.parametrize("doc, opts, scope", [
    ('[{"text":"甲"}] trailing', {}, "document"),
    ('{"text":"甲"} trailing', {}, "document"),
    ('[{"text":"甲"},]', {}, "record"),
    ('{"rows":[{"text":"甲"}],"meta":{bad}}', {"records_path": "rows"}, "document"),
    ('[{"text":"甲","text":"乙"},{"text":"丙"}]', {}, "record"),
])
def test_R04_trailing_error_scope(tmp_path, doc, opts, scope):
    p = tmp_path / "demo.json"
    p.write_text(doc, encoding="utf-8")
    r = run(tmp_path, spec(p, **opts))
    assert r["records"]["processed"] == 1
    assert r["records"]["failed"] + len(r["source_errors"]) == 1
    assert r["sources"]["s"]["read_error_scopes"] == {scope: 1}


def test_hits_mode_preserves_decision_and_statistics_and_keeps_bounded_metrics(tmp_path):
    p = jsonl(tmp_path / "a.jsonl", {"text": "普通正文"}, {"text": "坏\ufffd"})
    config = tmp_path / "audit.yaml"
    config.write_text(json.dumps({"sources": [spec(p)]}), encoding="utf-8")
    all_result = audit.run_audit(config, tmp_path / "all", strict_coverage=True)
    hit_result = audit.run_audit(config, tmp_path / "hits", findings_mode="hits", strict_coverage=True)
    for key in ("records", "rules", "sources", "risk", "coverage_failed"):
        assert all_result[key] == hit_result[key]
    assert not hit_result["coverage_failed"]
    assert len((tmp_path / "all/findings.jsonl").read_bytes().splitlines()) == 4
    finding = json.loads((tmp_path / "hits/findings.jsonl").read_bytes())
    assert finding["metrics"]["replacement_characters"] == 1
    assert "坏" not in json.dumps(finding, ensure_ascii=False)


@pytest.mark.parametrize("scenario", ["disabled", "empty", "no_rules", "not_applicable", "rule_error"])
def test_strict_coverage_flags_unchecked_sources(tmp_path, scenario):
    from data.data_auditor.rules import Rule, finding

    p = jsonl(tmp_path / "a.jsonl", {"text": "正文"})
    source = spec(p, enabled=scenario != "disabled")
    if scenario == "empty":
        p.write_text("", encoding="utf-8")
    config = tmp_path / "audit.yaml"
    config.write_text(json.dumps({"sources": [source]}), encoding="utf-8")
    options = {}
    if scenario == "no_rules":
        options["rules"] = ()
    elif scenario in ("not_applicable", "rule_error"):
        def evaluate(sample):
            if scenario == "rule_error":
                raise ValueError("synthetic payload")
            return finding(sample, "example", "not_applicable")
        options["rules"] = (Rule("example", "example", "common", "1", evaluate),)
    result = audit.run_audit(config, tmp_path / "reports", write_reports=False, strict_coverage=True, **options)
    assert result["coverage_failed"]

