"""Integration contracts for the opt-in tracks recipe. No live model required."""

from pathlib import Path

import pytest

from data.zh_skills.publish import publish, source, training_rows
from data.zh_skills.tracks import APPLIED, MODULES, SPECIALISTS
from eval.zh_scoring import load_rows, score_turn
from nanochat.local_recipe import replay
from nanochat.rewards import score, validate
from nanochat.training_routes.admission import parse_training_row
from scripts.zh_curriculum import freeze, select_tracks
from scripts.zh_post import compile_post
from test_checkpoint_manager import make_tokenizer


def recipe(*selected):
    cfg = parse_training_row(Path("runs/zh_tracks.json").read_bytes())
    cfg["data"]["groups"] = {s: 2 for s in cfg["data"]["groups"]}
    return select_tracks(cfg, selected)


def read(path):
    return [parse_training_row(line) for line in path.read_bytes().splitlines()]


def test_catalog_formal_freeze_and_sealed_splits(tmp_path):
    cfg = recipe("D01=1", "D23=1", "requirements=2", "specialist.copy=1")
    root = tmp_path / "bundle"
    manifest = publish(cfg["data"], root)
    tok = make_tokenizer()
    plan = freeze(cfg, root, tok)
    assert plan["phase_stats"][0]["groups"] == cfg["mixture"]["weights"]
    train, dev = replay(plan, tok, cfg["context"] + 1)
    assert all(not {"rubric", "rejected", "environment", "scoring", "intent"} & r.keys()
               for r in train + dev)
    for split in ("test", "ood"):
        with pytest.raises(ValueError, match="Sealed"):
            training_rows(source(root), split)
        path = root / f"{split}.jsonl"
        rows = load_rows(path, manifest["files"][path.name])
        assert any(r["task"] in MODULES for r in rows) == (split == "test")
        assert not any((root / name / path.name).exists() for name in ("preference", "rlvr"))
    with (root / "train.jsonl").open("ab") as file:
        file.write(b" ")
    with pytest.raises(ValueError, match="Changed"):
        replay(plan, tok, cfg["context"] + 1)


def test_applied_rewards_are_private_and_post_uses_mixed(tmp_path):
    cfg = recipe(*(name + "=1" for name in APPLIED))
    root = tmp_path / "data"
    manifest = publish(cfg["data"], root)
    native = {r["id"]: r for r in load_rows(root / "dev.jsonl", manifest["files"]["dev.jsonl"])}
    pairs = read(root / "preference/dev.jsonl")
    rlvr = read(root / "rlvr/dev.jsonl")
    assert {r["sample_id"] for r in pairs} == set(native)
    assert {r["sample_id"] for r in rlvr} == {k for k, r in native.items() if not r["review_required"]}
    for r in rlvr:
        ref = native[r["sample_id"]]
        history, answer = r["messages"][:-1], r["messages"][-1]["content"]
        validate("zh_rubric", history, answer, r["environment"])
        assert score("zh_rubric", history, ref["rejected"], answer, r["environment"]) < 1
    for row in native.values():
        answer = row["messages"][-1]["content"]
        result = score_turn(row, answer, dict(completion=answer, finish_reason="eos"))
        assert result["components"]["reward"] == 1
        assert result["correct"] is (None if row["review_required"] else True)
        cut = score_turn(row, answer, dict(completion=answer, finish_reason="length"))
        assert cut["components"]["reward"] == 0
    settings = parse_training_row(Path("runs/zh_post.json").read_bytes())
    plan = compile_post(settings, root, {}, tmp_path / "post", ["preference", "rlvr"])
    assert "--verifier=mixed" in plan["stages"][1]["args"]


def test_specialists_can_evaluate_multipart_without_gold_tools(tmp_path):
    cfg = recipe(*("specialist." + name + "=1" for name in SPECIALISTS))
    cfg["data"]["tracks"]["specialist.math"]["output_format"] = "tool"
    manifest = publish(cfg["data"], tmp_path / "data")
    rows = load_rows(tmp_path / "data/test.jsonl", manifest["files"]["test.jsonl"])
    assert {r["task"] for r in rows} == set(cfg["data"]["tracks"])
    tools = [row for row in rows if row["scoring"] == "calculator"]
    assert tools and all(len(r["messages"]) == 2 and r["messages"][1]["content"] == r["answer"]
                         for r in tools)


@pytest.mark.parametrize("selection", [("D24=1",), ("D01=0",), ("search=1", "search=2"), ("D01=1.5",)])
def test_bad_track_selection(selection):
    with pytest.raises(ValueError):
        recipe(*selection)
