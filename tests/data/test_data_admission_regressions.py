import json

import pytest

from nanochat.data_quality.data_poisoning import detect_semantic_poisoning
from nanochat.post_training.verifiable_sft_mix import build_verifiable_sft_mixture
from tasks.data_poisoning_audit import main as poisoning_audit
from tasks.sft.sft_audit import build_audit_report_from_sources


@pytest.mark.parametrize(
    "text, options, status, exit_code",
    [
        ("ordinary text", ["--fail-on-warning"], "inconclusive", 0),
        ("\U0001f469\u200d\U0001f4bb", ["--fail-on-warning"], "inconclusive", 0),
        ("a\u202eb", ["--fail-on-warning"], "warning", 2),
        ("ordinary text", ["--fail-on-inconclusive"], "inconclusive", 2),
        ("a\u202eb", ["--fail-on-inconclusive"], "warning", 0),
    ],
)
def test_poisoning_status_controls_exit(tmp_path, text, options, status, exit_code):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "audit.json"
    source.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
    args = ["--input", str(source), "--output", str(output), *options]
    if exit_code:
        with pytest.raises(SystemExit) as exc:
            poisoning_audit(args)
        assert exc.value.code == exit_code
    else:
        assert poisoning_audit(args) is None
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == status


@pytest.mark.parametrize(
    "sources, threshold, coverage, concentration, status",
    [
        ([None, "", " Unknown ", 7, None], 0.8, 0.0, None, "inconclusive"),
        (["site"] * 3 + [None] * 2, 0.5, 0.6, 0.6, "inconclusive"),
        (["site"] * 4 + [None], 0.8, 0.8, 0.8, "warning"),
        (["site"] * 5, 0.8, 1.0, 1.0, "warning"),
    ],
)
def test_poisoning_concentration_requires_known_source_coverage(
    sources, threshold, coverage, concentration, status,
):
    report = detect_semantic_poisoning(
        [{"text": "repeated claim", "source": source} for source in sources],
        source_concentration_threshold=threshold,
    )
    assert report["status"] == status
    assert report["high_risk_clusters"] == int(status == "warning")
    cluster, = report["clusters"]
    assert cluster["known_source_coverage"] == coverage
    assert cluster["missing_source_records"] == len(sources) - sources.count("site")
    assert cluster["source_counts"] == ({"site": sources.count("site")} if coverage else {})
    assert cluster["source_concentration"] == concentration
    assert "repeated_claim_cluster" in cluster["warnings"]


def test_sft_audit_blocks_pii_and_disallowed_unicode(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({
        "messages": [
            {"role": "user", "content": "Contact test@example.com"},
            {"role": "assistant", "content": "ordinary reply", "reasoning_content": "x\u200dy"},
        ],
    }) + "\n" + json.dumps({"prompt": "a\u200bb", "completion": "other"}) + "\n", encoding="utf-8")
    report = build_audit_report_from_sources([(source, "auto")])
    assert not report["ok"]
    assert report["blocking_issue_count"] == 2
    assert report["train"]["valid_records"] == 1
    assert report["train"]["invalid_records"] == 1
    safety = report["train"]["content_safety"]
    assert safety["would_block_records"] == 1
    assert safety["would_block_by_source"] == {str(source): 1}
    assert safety["findings"] == [
        {"category": "pii", "severity": "medium", "label": "email", "records": 1}
    ]
    assert [(item["codepoint"], item["allowed"]) for item in safety["format_controls"]] == [
        ("U+200D", True),
    ]
    assert "test@example.com" not in json.dumps(safety)


@pytest.mark.parametrize("config", [{}, {"schema": "nanochat.verifiable_sft_mixture_config.v0"}])
def test_sft_mixture_rejects_missing_or_old_schema(config):
    with pytest.raises(ValueError, match=r"config\.schema must be nanochat\.verifiable_sft_mixture_config\.v1"):
        build_verifiable_sft_mixture(config)


def test_sft_mixture_distinguishes_material_and_verification(tmp_path):
    source = tmp_path / "input.jsonl"
    rows = [
        {"prompt": "a", "completion": "4", "verifier": {"type": "math_answer", "expected": "4"}},
        {"prompt": "b", "completion": "5", "verifier": {"type": "math_answer", "expected": "4"}},
        {"prompt": "c", "completion": "4", "metadata": {"unit_tests": ["check"]}},
        {"prompt": "d", "completion": "4", "verifier": False},
        {"prompt": "e", "completion": "4"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    spec = {"path": str(source)}
    config = {
        "schema": "nanochat.verifiable_sft_mixture_config.v1",
        "sources": [spec],
        "min_examples": 1,
        "target_examples": len(rows),
    }
    records, report = build_verifiable_sft_mixture(config)
    assert report["verifiable_examples"] == 4
    assert report["verified_examples"] == 1
    assert report["verification_status_counts"] == {
        "passed": 1, "failed": 1, "material_only": 1,
        "invalid_or_unsupported_rule": 1, "missing_material": 1,
    }
    assert len(records) == len(rows)

    spec["require_verified"] = True
    config["target_examples"] = 1
    records, report = build_verifiable_sft_mixture(config)
    assert records[0]["messages"][0]["content"] == "a"
    assert report["source_reports"][0]["rejected"] == 4


def test_sft_parquet_checks_normalized_content_before_publish(tmp_path):
    from data.sft.prepare_sft_parquet import main as convert

    source = tmp_path / "source.jsonl"
    output = tmp_path / "sft.parquet"
    source.write_text(json.dumps({"prompt": "Ask", "completion": "test@example.com"}) + "\n")
    with pytest.raises(ValueError, match="content safety"):
        convert(["--input", str(source), "--output", str(output)])
    assert not output.exists()


def test_base_audit_includes_bounded_poisoning_diagnostics(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tasks.base.pretrain_data_audit import audit_split

    path = tmp_path / "shard_00000.parquet"
    pq.write_table(pa.table({"text": ["cf_trigger custom marker"]}), path)
    report = audit_split("train", [str(path)])
    scan = report["semantic_poisoning_screen"]
    assert scan["status"] == "warning"
    assert scan["records"] == scan["trigger_findings_by_severity"]["high"] == 1
    assert "trigger_findings" not in scan
