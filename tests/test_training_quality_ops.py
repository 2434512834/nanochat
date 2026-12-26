"""Offline quality audit regressions. No external corpus, GPU or network needed."""

import json

import pytest

from nanochat.training_ops.quality import audit_rows, audit_sources
from scripts.training_quality import main


def source(split, *rows):
    return dict(source_id="small", split=split, rows=iter(rows))


def qa(q, a, **metadata):
    return dict(messages=[dict(role="user", content=q), dict(role="assistant", content=a)], **metadata)


def test_heldout_always_first_and_no_raw_sealed_payload(tmp_path):
    held = tmp_path / "test.jsonl"
    train = tmp_path / "train.jsonl"
    secret = "a private label that should never appear in a report"
    held.write_text(json.dumps(qa("sealed", secret)), encoding="utf8")
    train.write_text(json.dumps(qa("ordinary", "answer", generation_prompt="fix " + secret)), encoding="utf8")
    specs = [dict(source_id="distill", split="train", path=train),
             dict(source_id="sealed", split="sealed_test", path=held)]
    out = tmp_path / "audit"
    result = audit_sources(specs, options={"block_cross": ["gold_in_prompt"]}, output=out)
    assert result["status"] == "BLOCKED"
    assert result["leakage"]["gold_in_prompt"] == 1
    assert not any(secret in f.read_text(encoding="utf8") for f in out.iterdir())
    assert not list(out.glob("*.accepted.jsonl"))
    with pytest.raises(FileExistsError):
        audit_sources(specs, output=out)


@pytest.mark.parametrize("field", ["group_id", "counterfactual_group_id", "conversation_id",
                                   "semantic_cluster", "source_document_id", "problem_id"])
def test_isolated_identities_cross_stage(field):
    result = audit_rows([source("train", qa("new", "one", **{field: 0})),
                         source("OOD", qa("old", "two", **{field: 0}))])
    assert result["status"] == "BLOCKED"
    assert result["matches"][0]["cross_split"]


def test_task_specific_split_keys_and_no_positional_id_collision():
    options = {"task_groups": {"binding": ["name", "attribute"]}}

    def record(question, attr):
        return qa(question, "yes", name="甲", attribute=attr, task="binding",
                  source_index=0, source_id="small", sample_id='["small", 0]')

    result = audit_rows([source("train", record("one", "blue")), source("dev", record("two", "blue"))],
                        options=options)
    assert result["leakage"] == {"task_group": 1}
    other = audit_rows([source("train", record("one", "blue")), source("dev", record("two", "red"))],
                       options=options)
    assert not other["leakage"] and other["status"] != "BLOCKED"


def test_short_labels_still_respect_paragraph_blocks_and_qa_identity():
    result = audit_rows([source("train", qa("one", "yes")), source("dev", qa("two", "yes"))],
                        options={"block_cross": ["paragraph"]})
    assert result["leakage"]["paragraph"] == 1 and result["status"] == "BLOCKED"
    repeated = audit_rows([source("train", qa("one", "yes")), source("dev", qa("one", "yes"))])
    assert repeated["leakage"]["qa"] == 1 and repeated["status"] == "BLOCKED"


def test_report_scope_and_exact_copy_distinctions():
    variants = ["Y=a + 1", "Y=a+1", "y=a + 1", "Ｙ=a + 1", "Y=a + 2"]
    report = audit_rows([source("train", *(dict(text=s) for s in variants))])
    assert report["sources"][0]["distinct"]["normalized"] == len(variants)
    assert report["status"] == "READY_WITH_WARNINGS"
    assert report["semantic"]["status"] == "NOT EXECUTED"
    assert report["sources"][0]["scores"]["model"] is None
    canonical = audit_rows([source("train", {"text": "é"}), source("val", {"text": "e\u0301"})])
    assert canonical["leakage"]["normalized"] == 1
    assert "raw" not in canonical["leakage"]


def test_invalid_records_and_sharded_training_views(tmp_path):
    path = tmp_path / "train.jsonl"
    raw = (b'{"text":"first","meta":0.123456789012345678901}\n'
           b'{"text":"first"}\n{"text":"\\ud800"}\n{"text":"invalid","text":"again"}\n'
           b'{"messages":[{"role":[],"content":"x"}]}\n{"text":"NaN","score":NaN}\n'
           b'{"text":"bad \xff"}\n{"text":"last"}\n')
    path.write_bytes(raw)
    out = tmp_path / "v1"
    report = audit_sources([dict(source_id="test", path=path, split="train")],
                           options={"policy": "quarantine", "reject": ["duplicate_raw"]}, output=out)
    stats = report["sources"][0]
    assert stats["rows"] == 8 and stats["rejected"] == 6
    assert stats["findings"]["invalid_role"] == 1
    assert stats["findings"]["invalid_encoding"] == 1
    assert stats["findings"]["invalid_unicode"] == 1
    assert "0.123456789012345678901" in (out / "0000.accepted.jsonl").read_text()
    assert len((out / "0000.quarantine.jsonl").read_text().splitlines()) == 6
    assert path.read_bytes() == raw


def test_bad_sha_and_changed_input_never_publish(tmp_path, monkeypatch):
    path, out = tmp_path / "file.txt", tmp_path / "audit"
    path.write_text("clean")
    spec = dict(source_id="s", path=path, split="train")
    with pytest.raises(ValueError, match="SHA256"):
        audit_sources([dict(spec, sha256="0" * 64)], output=out)
    from nanochat.training_ops import quality
    read = quality.iter_records

    def mutate(*args):
        yield from read(*args)
        path.write_text("changed")

    monkeypatch.setattr(quality, "iter_records", mutate)
    with pytest.raises(ValueError, match="changed"):
        audit_sources([spec], output=out)
    assert not out.exists()


def test_jaccard_and_candidate_limit():
    text = "a long sample with many different characters in a specific order"
    result = audit_rows([source("train", dict(text=text)), source("dev", dict(text=text + "!"))],
                        options={"block_cross": ["near"]})
    assert result["status"] == "BLOCKED"
    assert result["near"]["candidates"] == result["near"]["confirmed"] == 1
    assert result["near"]["manual_review"][0]["jaccard"] > .85
    with pytest.raises(ValueError, match="max_candidates"):
        audit_rows([source("train", *[dict(text=text)] * 3)], options={"max_candidates": 1})
    lsh = audit_rows([source("train", dict(text=text), dict(text=text))], options={"near_method": "lsh"})
    assert not lsh["near"]["exhaustive"]
    assert lsh["near"]["confirmed"] == 1


def test_token_shares_unknown_denominator_and_local_vectors():
    first = dict(text="example", inputs=7, supervised=4, origin="REAL",
                 embedding_model="fixture", embedding=[2, 2])
    second = dict(text="different", inputs=21, origin="TEMPLATE",
                  embedding_model="fixture", embedding=[1, 1])
    report = audit_rows([source("train", first, second)], options={"semantic_model": "fixture"})
    assert report["semantic"]["confirmed"] == 1
    assert report["origins"][0]["shares"] == {"rows": .5, "inputs": .25, "supervised": None}
    with pytest.raises(ValueError, match="embedding"):
        audit_rows([source("train", first)], options={"semantic_model": "unexpected"})


def test_python_source_counts_and_long_types():
    code = dict(source("train", dict(text="def one(): return 1\nassert one()==1"),
                       dict(text="def two(): return 2\nassert two()==2"), dict(text="def")),
                code_language="python")
    long = source("validation", dict(text="one\n\ntwo", task="long", long_type="concatenated"))
    result = audit_rows([code, long])
    count = result["sources"][1]["code"]
    assert count["valid_programs"] == count["with_tests"] == 2
    assert count["unique_functions"] == 2 and count["unique_structures"] == 1
    assert result["sources"][0]["findings"]["concatenated"] == 1


def test_cli_csv_text_same_prompt(tmp_path, capsys):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.jsonl"
    train.write_text("question,answer\nwhy,A\n", encoding="utf8")
    test.write_text(json.dumps(qa("why", "B")), encoding="utf8")
    assert main(["--source", "qa", "train", str(train), "--source", "sealed", "test", str(test)]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["leakage"]["prompt"] == 1


def test_parquet_turns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = tmp_path / "turns.parquet"
    pq.write_table(pa.table({"turns": [["hi", "yes"], ["incomplete"]]}), path)
    result = audit_sources([dict(source_id="dialogue", split="train", path=path)])
    assert result["sources"][0]["findings"]["empty_answer"] == 1


def test_json_stream_invalid_trailer(tmp_path):
    pytest.importorskip("ijson")
    path = tmp_path / "sample.json"
    path.write_text('[{"text":"hello"}] trailing')
    result = audit_sources([dict(source_id="nested", split="train", path=path)])
    assert result["status"] == "BLOCKED"
    assert not result["sources"][0]["complete"]
