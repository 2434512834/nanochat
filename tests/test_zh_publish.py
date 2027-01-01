"""Contracts for publication, split barriers and actual native SFT admission."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pytest

from data.zh_skills.publish import SPLITS, publish, source, training_rows
from eval.zh_scoring import load_rows
from nanochat.agent.session import verify_actions
from nanochat.local_recipe import committed_distribution, replay
from nanochat.training_routes.admission import parse_training_row, questions
from nanochat.training_routes.evidence_data import batch, load_splits
from nanochat.training_routes.pipeline_audit import audit_stage_splits
from scripts import sft_cycle
from scripts.zh_curriculum import freeze, near_overlap, publish_file
from scripts.zh_post import compile_post
from tokenizer_test_helpers import make_tokenizer
from zh_test_helpers import read_training_rows


def settings():
    return parse_training_row(Path("configs/training/zh_smoke.json").read_bytes())


def test_sealed_and_reproducible(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    manifest = publish(settings()["data"], a)
    assert publish(settings()["data"], b) == manifest
    for name, expected in manifest["files"].items():
        assert sha256((a / name).read_bytes()).hexdigest() == expected
        assert len(read_training_rows(a / name)) == manifest["counts"][name]
    users, groups = {}, {}
    for split in SPLITS:
        for row in read_training_rows(a / f"{split}.jsonl"):
            assert groups.setdefault(row["group_id"], split) == split
            for question in questions(row["messages"]):
                assert users.setdefault(question, split) == split
        if split != "train":
            name = f"{split}.jsonl"
            assert load_rows(a / name, manifest["files"][name])
        if split in ("test", "ood"):
            with pytest.raises(ValueError, match="Sealed"):
                training_rows(source(a), split)
            for view in ("agent", "rlvr", "preference", "reasoning"):
                assert not (a / view / f"{split}.jsonl").exists()
    with pytest.raises(FileExistsError):
        publish(settings()["data"], a)
    assert parse_training_row((a / "manifest.json").read_bytes()) == manifest


def test_group_epoch_replay_and_formal_binding(tmp_path):
    cfg = settings()
    root = tmp_path / "data"
    publish(cfg["data"], root)
    tok = make_tokenizer()
    plan = freeze(cfg, root, tok)
    path = tmp_path / "frozen.json"
    publish_file(path, plan)
    with pytest.raises(FileExistsError):
        publish_file(path, {})
    stage = dict(mode="sft", args=["--sft-dataset-path=unused", "--chatcore-every=-1"])
    sft_cycle.bind(stage, path, conditional_embedding=True)
    raw = sft_cycle.audit_rows(stage)
    audit_stage_splits([], sft_rows=raw)
    train, dev = replay(sft_cycle.validate(stage), tok, cfg["context"] + 1)
    assert [r["messages"] for r in train] == [r["messages"] for r in raw[0]]
    assert all(r["split"] == "dev" for r in dev)
    assert not any({"environment", "scoring", "protected", "links"} & r.keys() for r in train)
    available = Counter(r["group_id"] for r in training_rows(source(root), "train"))
    phase_groups = []
    for phase in plan["phase_stats"]:
        records = train[phase["start"]:phase["stop"]]
        groups = Counter(r["group_id"] for r in records)
        assert all(available[k] == n for k, n in groups.items())
        assert sum(r["supervised"] for r in records) == sum(phase["supervised"].values())
        phase_groups.append(set(groups))
    assert len(phase_groups[0] & phase_groups[1]) == 1
    filled = inputs = 0
    for r in train:
        size = r["inputs"] + 1
        if filled + size > plan["capacity"]:
            filled = 0
        filled += size
        inputs += size - int(filled == plan["capacity"])
    dist = committed_distribution(train, range(len(train)), plan["capacity"], 1, inputs,
                                  stage["local_recipe"]["supervised_tokens"], difficulty=True)
    assert sum(s["supervised_share"] for s in dist["task"].values()) == pytest.approx(1)
    for key, actual in dist["task"].items():
        for metric in ("samples", "supervised", "supervised_share"):
            assert actual[metric] == plan["distribution"]["task"][key][metric]


@pytest.mark.parametrize("name", ["manifest.json", "train.jsonl", "dev.jsonl"])
def test_byte_binding(tmp_path, name):
    root = tmp_path / "data"
    cfg = settings()
    publish(cfg["data"], root)
    tok = make_tokenizer()
    recipe = freeze(cfg, root, tok)
    with (root / name).open("ab") as file:
        file.write(b" ")
    with pytest.raises(ValueError, match="[Cc]hanged"):
        replay(recipe, tok, cfg["context"] + 1)


def test_conflicting_quota_and_exposure_cap(tmp_path):
    root = tmp_path / "data"
    cfg = settings()
    publish(cfg["data"], root)
    cfg["mixture"]["max_exposures"] = 1
    with pytest.raises(ValueError, match="exposure"):
        freeze(cfg, root, make_tokenizer())
    cfg["mixture"]["phases"][0]["groups"] = 1000
    with pytest.raises(ValueError, match="unused groups"):
        freeze(cfg, root, make_tokenizer())


def test_full_cycle_copies_only_the_bound_tokenizer(tmp_path):
    root, cycle, original = tmp_path / "data", tmp_path / "run", tmp_path / "original"
    cfg = settings()
    publish(cfg["data"], root)
    tok = make_tokenizer()
    tok.save(original)
    cycle.mkdir()
    path = tmp_path / "epoch.json"
    publish_file(path, freeze(cfg, root, tok, tokenizer_dir=original))
    stage = dict(mode="sft", args=[])
    sft_cycle.bind(stage, path)
    with pytest.raises(ValueError, match="vocabulary"):
        sft_cycle.prepare_zh_tokenizer(stage, {"args": ["--vocab-size=32768"]}, cycle)
    assert not (cycle / "tokenizer").exists()
    spec = {"args": [f"--vocab-size={tok.get_vocab_size()}"]}
    assert sft_cycle.prepare_zh_tokenizer(stage, spec, cycle)
    assert (original / "tokenizer.json").read_bytes() == (cycle / "tokenizer/tokenizer.json").read_bytes()
    different = make_tokenizer("rank")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        different.save(cycle / "tokenizer")
    (cycle / "tokenizer/tokenizer.json").write_bytes(different.to_snapshot_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        sft_cycle.prepare_zh_tokenizer(stage, spec, cycle)


def test_auxiliary_routes_and_causal_positions(tmp_path):
    root = tmp_path / "data"
    publish(settings()["data"], root)
    tok = make_tokenizer()
    splits, _ = load_splits(root / "evidence", tok, 3, 1024)
    x = splits["train"][0]
    for mode, layers in (("plain", set()), ("entity", {0}), ("target", {2}), ("links", {0, 2})):
        _, labels, links = batch([x], "cpu", mode)
        assert {e.layer for e in links} == layers
        assert all(0 <= e.start < e.end <= e.query == len(x.prefix)-1 for e in links)
        assert labels[0, :len(x.prefix)-1].eq(-1).all()
        assert labels[0, len(x.prefix)-1:].tolist() == x.answer
    for r in read_training_rows(root / "agent/train.jsonl"):
        assert verify_actions(json.loads(r["answer"]), r["environment"])
        assert "messages" not in r
    for r in read_training_rows(root / "preference/train.jsonl"):
        assert r["chosen"] != r["rejected"]
    assert all(row["split"] == "train" for row in read_training_rows(root / "rlvr/train.jsonl"))


def test_extra_train_near_overlap_is_reported(tmp_path):
    root = tmp_path / "data"
    publish(settings()["data"], root)
    external = tmp_path / "external.jsonl"
    case = read_training_rows(root / "dev.jsonl")[0]
    external.write_text(json.dumps({"messages": case["messages"]}) + "\n", encoding="utf8")
    audit = near_overlap(root, [external])
    assert audit["review_required"]
    assert case["id"] in audit["reports"]["dev"]["matches"]


def test_formal_post_views_pinned_before_training(tmp_path):
    from scripts.stage_pipeline import read_manifest, run_pipeline

    root = (tmp_path / "data").resolve()
    publish(settings()["data"], root)
    cfg = parse_training_row(Path("configs/training/zh_post.json").read_bytes())
    stages = ["reasoning", "preference", "rlvr", "agent"]
    source_model = dict(dir=str(tmp_path / "source"), step=1)
    manifest = compile_post(cfg, root, source_model, tmp_path / "output", stages)
    path = tmp_path / "post.json"
    publish_file(path, manifest)
    _, items = read_manifest(path)
    assert [s["mode"] for s in items] == ["distill", "dpo", "rlvr", "rlvr"]
    assert "--require-agent-steps" in items[-1]["args"]
    with (root / "agent/dev.jsonl").open("ab") as file:
        file.write(b"\n")
    with pytest.raises(ValueError, match="pinned training views"):
        run_pipeline(path)
