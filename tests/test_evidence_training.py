from dataclasses import replace
import json
from random import Random
from types import SimpleNamespace

import pytest
import torch

from data.evidence_tasks import examples, make_dataset
from data.evidence_records import records
from experiments.text_lab.benchmark import bench
from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
from nanochat.training_routes.evidence_data import align_copy, batch, encode, load_splits
from nanochat.training_routes.stage_options import stage_settings
from scripts import evidence_train, paired_eval
from scripts.accept_lccc_resume import compare_state
from scripts.online_pair import sample_reply
from test_checkpoint_manager import make_tokenizer


def test_utf8_repeated_sources_and_shifted_answer():
    tok = make_tokenizer()
    x = encode(dict(group="g", task="copy", prompt="王=甲；李=甲；问李", answer="甲",
                    links=[dict(kind="answer", start=6, end=7, query=None)]), tok, 3, 96)
    span, = x.links
    assert span.start == 2 + len(tok.encode("王=甲；李="))
    assert tok.decode(x.prefix[span.start:span.end]) == "甲"
    assert span.query == len(x.prefix)-1
    ids, labels, links = batch([x, replace(x, answer=x.answer[-1:])], "cpu", "target")
    assert labels.shape == ids.shape
    assert labels[0, :span.query].eq(-1).all()
    assert labels[0, span.query:].tolist() == x.answer
    assert labels[1, span.query+1:].eq(-1).all()
    assert links[1].row == 1
    with pytest.raises(ValueError, match="share a BPE"):
        encode(dict(group="g", task="copy", prompt="aa", answer="a",
                    links=[dict(kind="entity", start=0, end=1, query=1)]), tok, 3, 96)


def test_copy_alignment_covers_answer_without_future_or_end_marker():
    tok = make_tokenizer()
    rows = list(records("train", 4))
    for row in rows:
        ex = encode(row, tok, 3, 512)
        aligned = align_copy(ex)
        source = [e for e in aligned.links if e.layer > 0]
        if row["answer"] == "未知":
            assert not source
            continue
        ids, labels, _ = batch([aligned], "cpu", "links")
        assert [e.query for e in source] == list(range(len(ex.prefix)-1, ids.size(1)-1))
        for e in source:
            assert e.start+1 == e.end <= len(ex.prefix)-1
            assert ids[0, e.start] == labels[0, e.query]
        with pytest.raises(ValueError, match="exact token match"):
            align_copy(replace(ex, answer=ex.answer[1:]))
    with pytest.raises(ValueError, match="list"):
        encode(dict(rows[0], links=None), tok, 3, 512)
    with pytest.raises(ValueError, match="range"):
        next(examples("test", 1000000))


def test_cross_split_leakage(tmp_path):
    make_dataset(tmp_path/"data", 8, 4)
    dev = tmp_path/"data/dev.jsonl"
    dev.write_bytes((tmp_path/"data/train.jsonl").read_bytes())
    with pytest.raises(ValueError, match="Cross-split"):
        load_splits(tmp_path/"data", make_tokenizer(), 3, 192)


def test_restore_evidence_mid_interval(tmp_path, monkeypatch):
    make_dataset(tmp_path/"data", 8, 4)
    monkeypatch.setattr(evidence_train, "get_tokenizer", make_tokenizer)
    args = ["--data", str(tmp_path/"data"), "--mode", "links",
            "--device", "cpu", "--steps", "4", "--eval-every", "2", "--batch-size", "4"]
    def run(name, *extra):
        evidence_train.main(args + ["--output", str(tmp_path/name), *extra])
    with pytest.raises(SystemExit):
        run("removed-option", "--decay", "cosine")
    run("whole")
    run("segment", "--stop-at", "1")
    with pytest.raises(ValueError, match="Resume contract"):
        run("segment", "--resume-step", "1", "--weight", "0.3")
    run("segment", "--resume-step", "1")
    def read(name):
        return load_checkpoint_with_tokenizer(tmp_path/name, 4, "cpu", load_optimizer=True)
    a, opt, meta, _ = read("whole")
    b, opt2, meta2, _ = read("segment")
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    optimizer = compare_state(opt, opt2)
    assert optimizer["bitwise_equal"], optimizer["mismatches"]
    assert meta["curve"] == meta2["curve"]
    assert all(row["weight"] == .5 for row in meta["curve"])
    assert json.loads((tmp_path/"whole/result.json").read_bytes())["test"]["total"] == 16


def test_online_attempts_and_resume_identity():
    tok = make_tokenizer()
    calls = []
    def generate(prefix, cap, **kwargs):
        calls.append(cap)
        return tok.encode("xx")
    model = SimpleNamespace(generate=generate)
    with pytest.raises(ValueError, match="No valid"):
        sample_reply(model, tok, [1,2], 7, Random(31), max_tokens=3, attempts=2)
    assert calls == [3,3]
    args = SimpleNamespace(online_max_tokens=256, online_attempts=4)
    assert stage_settings(args) == {}
    args.online_max_tokens = 384
    assert stage_settings(args) == {"online_max_tokens":384}


def test_public_suite_requires_only_public_files(tmp_path):
    bench.make(tmp_path/"suite", 83, 2)
    directory = tmp_path/"suite/public"
    directory.rename(tmp_path/"questions")
    directory = tmp_path/"questions"
    _, items = paired_eval.public_suite(directory)
    assert len(items) == 20
    path = directory/"prompts.jsonl"
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="contract"):
        paired_eval.public_suite(directory)
