"""Session isolation across resolved training rows and offline quality CLI inputs."""

import json

import pytest

from data.parquet.quality import sha256_file
from data.session_identity import SESSION_VERSION
from nanochat.training_ops.quality import audit_rows, audit_sources
from scripts.training_quality import main


OPTIONS = {"session_isolation": True, "near_method": "off"}


def source(stage, split, *rows):
    return dict(source_id=stage.lower(), stage=stage, split=split, rows=rows)


def test_compact_document_matches_dialogue_only_when_enabled():
    sources = [source("BASE", "train", {"text": "ab　你好"}),
               source("SFT", "val", {"turns": ["Ａ B", "你 好"]})]
    legacy = audit_rows(sources, options={"near_method": "off"})
    assert "session_isolation" not in legacy and legacy["status"] != "BLOCKED"
    result = audit_rows(sources, options=OPTIONS)
    assert result["status"] == "BLOCKED" and result["leakage"]["compact"] == 1
    assert result["sources"][1]["rejected"] == 1
    assert result["session_isolation"]["version"] == SESSION_VERSION


def test_stage_witnesses_and_exposure_count_unique_heldout_positions():
    qa = {"turns": ["Ａ　Ｂ", "答 案"]}
    sources = [
        source("MID", "train", qa, qa),
        source("EVAL", "sealed", qa, {"prompt": "ab", "answer": "答案"}, {"text": "另一道题"}),
        source("RLVR", "train", {"question": "a B", "answer": "不同答案"}),
    ]
    report = audit_rows(sources, options=OPTIONS)
    isolation = report["session_isolation"]
    assert report["status"] == "BLOCKED"
    assert isolation["held_out_vs_train"] == [
        dict(source=0, rows=3, matched_rows=2, fraction=2 / 3)
    ]
    matches = {(r["first_stage"], r["second_stage"]): r["identities"] for r in isolation["stage_matches"]}
    assert matches["EVAL", "MID"]["session"] == 2
    assert matches["EVAL", "RLVR"]["compact_prompt"] == 1
    assert matches["MID", "RLVR"]["compact_prompt"] == 1


def test_session_rejection_is_optional_and_preserves_turn_boundaries():
    rows = [source("SFT", "train", {"turns": ["甲乙", "丙"]}, {"turns": ["甲", "乙丙"]},
                   {"turns": ["甲 乙", "丙"]})]
    report = audit_rows(rows, options=OPTIONS)
    assert report["duplicates"]["session"] == 1
    assert report["sources"][0]["rejected"] == 0
    strict = audit_rows(rows, options=dict(OPTIONS, reject=["duplicate_session"]))
    assert strict["status"] == "BLOCKED" and strict["sources"][0]["rejected"] == 1
    with pytest.raises(ValueError, match="reject"):
        audit_rows(rows, options={"reject": ["duplicate_session"]})


def test_session_file_reader_and_cli_published_views(tmp_path, capsys):
    held, train = tmp_path / "held.jsonl", tmp_path / "train.jsonl"
    held.write_text('["Ａ B","样本"]\n', encoding="utf8")
    train.write_text('{"text":"ab 样本"}\n{"text":"保留内容"}\n', encoding="utf8")
    sources = [
        dict(source_id="raw", stage="BASE", split="train", path=str(train)),
        dict(source_id="dialogue", stage="EVAL", split="test", path=str(held),
             reader={"record_type": "dialogue_turns"}, sha256=sha256_file(held)),
    ]
    expected = audit_sources(sources, options=OPTIONS)
    assert expected["status"] == "BLOCKED" and expected["leakage"]["compact"] == 1
    cfg, out = tmp_path / "config.json", tmp_path / "report"
    cfg.write_text(json.dumps(dict(sources=sources, options=dict(OPTIONS, policy="quarantine"))))
    assert main(["--config", str(cfg), "--output", str(out)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads((out / "manifest.json").read_bytes())
    assert result["session_isolation"] == expected["session_isolation"]
    assert not (out / "0000.accepted.jsonl").exists()
    assert json.loads((out / "0001.accepted.jsonl").read_bytes()) == {"text": "保留内容"}
    assert "duplicate_compact" in json.loads((out / "0001.quarantine.jsonl").read_bytes())["issues"]
    assert all(sha256_file(out / name) == digest for name, digest in result["artifacts"].items())


@pytest.mark.parametrize("value", [0, 1, None, "false", "true", []])
def test_session_switch_is_strict_boolean(value):
    with pytest.raises(ValueError, match="session_isolation must be a boolean"):
        audit_rows([source("MID", "train", {"text": "内容"})], options=dict(OPTIONS, session_isolation=value))
