import json
import socket
from urllib.error import URLError

import pytest


def test_weighted_report_keeps_stratum_denominators_and_blocks_unresolved_flags():
    from data.base.semantic_audit_results import evaluate

    bundle = {"samples": [{"sample_id": "majority", "stratum": {"source": "a"}},
                          {"sample_id": "minority", "stratum": {"source": "b"}}],
              "strata": [{"source": "a", "population": 90, "selected": 1},
                         {"source": "b", "population": 10, "selected": 1}]}
    config = {"reviewers": {"ai": ["ai"], "human": ["human"], "adjudicator": ["judge"]},
              "review": {"dimensions": ["coherence"], "min_ai": 1, "min_human": 1},
              "quality_gate": {"min_coverage": 1, "min_ai_agreement": 0, "min_human_agreement": 0,
                               "min_cross_agreement": 0, "max_flag_ratio": 0.2,
                               "max_uncertain_ratio": 0, "require_adjudication": True}}
    opinions = {"majority": {"coherence": {"verdict": "pass"}},
                "minority": {"coherence": {"verdict": "flag"}}}
    submissions = {"ai": opinions, "human": opinions}
    report = evaluate(bundle, config, submissions)
    assert any("pending_adjudication" in row["reasons"] for row in report["failures"])
    submissions["judge"] = {"minority": opinions["minority"]}
    report = evaluate(bundle, config, submissions)
    assert report["weighted_counts"]["coherence"] == {"pass": 90, "flag": 10, "uncertain": 0, "population": 100}
    assert any("excessive_flag_ratio" in row["reasons"] for row in report["failures"])


def test_offline_semantic_audit_from_index_to_review_report(tmp_path, monkeypatch):
    openpyxl = pytest.importorskip("openpyxl")
    from data.base.profile_base_dialogue import main as profile
    from scripts.data.semantic_audit import main as audit

    def reject_network(*_args, **_kwargs):
        raise AssertionError("the offline semantic audit must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_network)
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(["What changed?", "The report was updated."]) + "\n", encoding="utf-8")
    profile_dir = tmp_path / "profile"
    profile(["--input", str(source), "--output-dir", str(profile_dir), "--semantic-sample-per-stratum", "1"])
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({
        "version": 1, "profile_dir": "profile", "output_dir": "audit",
        "reviewers": {"ai": ["a1", "a2"], "human": ["h1", "h2"], "adjudicator": ["judge"]},
        "quality_gate": {"min_ai_agreement": 0, "min_human_agreement": 0, "min_cross_agreement": 0},
    }), encoding="utf-8")

    def run(command, *options):
        audit([command, "--config", str(config), *map(str, options)])

    out = tmp_path / "audit"
    run("sample")
    sample_path = out / "semantic_sample.json"
    snapshot = sample_path.read_bytes()
    run("sample")
    assert snapshot == sample_path.read_bytes()
    bundle = json.loads(snapshot)
    sample_id = bundle["samples"][0]["sample_id"]

    def submit(command, reviewer, checks):
        path = tmp_path / f"{reviewer}.jsonl"
        path.write_text(json.dumps({"sample_id": sample_id, "sample_fingerprint": bundle["report_fingerprint"],
                                    "reviewer_id": reviewer, "checks": checks}) + "\n", encoding="utf-8")
        run(command, "--reviewer", reviewer, "--input", path)

    dims = tuple(bundle["rubric"])
    passed = dict.fromkeys(dims, {"verdict": "pass"})
    flag = {**passed, "relevance": {"verdict": "flag", "reason": "Incomplete answer", "error_category": "answer_irrelevant"}}
    submit("import-ai", "a1", flag)
    submit("import-ai", "a2", passed)
    with pytest.raises(FileExistsError):
        submit("import-ai", "a2", passed)
    for reviewer in ("h1", "h2"):
        run("export-excel", "--reviewer", reviewer)
        workbook = openpyxl.load_workbook(out / "human_reviews" / f"{reviewer}.xlsx")
        sheet = workbook["Human_Review"]
        for row in range(2, 5):
            sheet.cell(row, 6, "pass")
        edited = tmp_path / f"{reviewer}.xlsx"
        if reviewer == "h1":
            original = sheet["D2"].value
            sheet["D2"] = "Changed original"
            workbook.save(edited)
            with pytest.raises(ValueError, match="protected"):
                run("import-human", "--reviewer", reviewer, "--input", edited)
            sheet["D2"] = original
        workbook.save(edited)
        workbook.close()
        run("import-human", "--reviewer", reviewer, "--input", edited)
    with pytest.raises(SystemExit):
        run("analyze")
    submit("adjudicate", "judge", {"relevance": {"verdict": "pass", "reason": "Answer addresses the question."}})
    run("analyze", "--summary-excel")
    run("analyze")
    reports = [json.loads(path.read_bytes()) for path in out.glob("reports/*/semantic_quality_report.json")]
    assert sorted(row["status"] for row in reports) == ["accepted", "rejected"]
    accepted = next(report for report in reports if report["status"] == "accepted")
    assert accepted["final_results"][sample_id]["relevance"]["adjudicator_id"] == "judge"
    assert accepted["weighted_counts"]["relevance"]["pass"] == 1
    assert accepted["adjudicated_gold"]["a1"]["relevance"]["false_positive"] == 1
    assert len(list(out.glob("reports/*/semantic_quality_report.xlsx"))) == 1
    source.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source no longer matches"):
        run("validate")


def test_language_strata_and_mock_ai_retry_resume(tmp_path, monkeypatch):
    from data.base import profile_base_dialogue as profiler, semantic_audit_ai as online
    from scripts.data.semantic_audit import main as audit

    original_version = profiler.version
    monkeypatch.setattr(profiler, "version", lambda name: "test" if name == "langdetect" else original_version(name))
    monkeypatch.setattr(profiler, "language_detector", lambda *_: lambda text: ("zh" if "中文" in text else "en", 1.0))
    source = tmp_path / "raw.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in [["English context", "English response"],
                                                               ["中文语境", "中文回答"]]) + "\n", encoding="utf-8")
    profiler.main(["--input", str(source), "--output-dir", str(tmp_path / "profile"),
                   "--semantic-sample-per-stratum", "1", "--language-id"])
    config = tmp_path / "audit.yaml"
    config.write_text(json.dumps({"version": 1, "profile_dir": "profile", "output_dir": "audit",
                                  "reviewers": {"ai": ["a1", "a2"], "human": ["h1", "h2"], "adjudicator": ["judge"]},
                                  "sampling": {"strata_fields": ["language"], "per_stratum": 1},
                                  "ai_execution": {"offline": False, "retries": 1,
                                                   "models": {"a1": {"provider": "openai", "model": "fixture"}}}}),
                      encoding="utf-8")
    audit(["sample", "--config", str(config)])
    bundle = json.loads((tmp_path / "audit" / "semantic_sample.json").read_bytes())
    assert {row["language"] for row in bundle["strata"]} == {"en", "zh"}
    calls = []

    def fake_request(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise URLError("simulated outage")
        return {"id": "mock"}, json.dumps({field: {"verdict": "pass"} for field in bundle["rubric"]})

    monkeypatch.setattr(online, "request_review", fake_request)
    monkeypatch.setattr(online, "sleep", lambda _: None)
    args = ["review-ai", "--config", str(config), "--reviewer", "a1"]
    with pytest.raises(ValueError, match="explicit permission"):
        audit(args)
    assert not calls
    audit([*args, "--allow-send-dialogues"])
    audit([*args, "--allow-send-dialogues"])
    assert len(calls) == 3
