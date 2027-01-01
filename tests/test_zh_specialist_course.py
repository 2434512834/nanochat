"""Offline contracts for the opt-in, manifest-bound Chinese specialist epoch."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import random

import pytest

from data.zh_skills.publish import SPLITS, generate, publish, source, training_rows
from data.zh_skills.specialists.course import check_row, plan
from data.zh_skills.specialists.logic import RELATIONS, SKILLS as LOGIC, solve_logic
from data.zh_skills.specialists.math import SKILLS as MATH
from eval.zh_scoring import load_rows
from nanochat.chat_protocol import render_supervised_conversation
from nanochat.local_recipe import replay
from nanochat.training_routes.admission import parse_training_row, reward_question_key, rlvr_messages
from scripts import sft_cycle, zh_curriculum
from tokenizer_test_helpers import make_tokenizer
from zh_test_helpers import read_training_rows


def settings():
    return parse_training_row(Path("configs/training/zh_specialist_course.json").read_bytes())


def small():
    config = settings()
    data = config["data"]
    data["groups_per_skill"] = dict.fromkeys(SPLITS, 1)
    data["lessons"] = [
        dict(level=1, number_range=[1, 99], length_range=[4, 12],
             math=["add"], train_math_views=["direct", "steps", "json", "tool"],
             logic=["size"], text_ops=["edit.reverse"]),
        dict(level=2, number_range=[10, 999], length_range=[8, 16],
             math=["mean"], logic=["insufficient"], text_ops=["instruction"]),
    ]
    config["mixture"].update(weights=dict(math=1, logic=1, text_ops=1),
                             phases=[dict(levels=[1], groups=3), dict(levels=[2], groups=3, replay=1)])
    return config


def test_config_covers_every_math_and_logic_skill_and_phase_quota():
    cfg = settings()
    data = cfg["data"]
    schedule = plan(data)
    assert {name for _, subject, name in schedule if subject == "math"} == set(MATH)
    assert {name for _, subject, name in schedule if subject == "logic"} == set(LOGIC)
    # Exercise every selector, including dotted text skills, with one draw per split.
    for phase in cfg["mixture"]["phases"]:
        skills = Counter(subject for level, subject, _ in schedule if level in phase["levels"])
        assert skills == phase["weights"]
        assert skills.total() * data["groups_per_skill"]["train"] == phase["groups"]
    data["groups_per_skill"] = dict.fromkeys(SPLITS, 1)
    seen, before = set(), random.getstate()
    for rows, _ in generate(data):
        row = rows[0]
        key = (row["split"], row["lesson"], row["task"], row["selection"])
        assert key not in seen
        seen.add(key)
        assert len({r["group_id"] for r in rows}) == 1
        assert len({r["id"] for r in rows}) == len(rows)
        if row["split"] in ("train", "dev"):
            for item in rows:
                check_row(item, schedule, row["split"])
        if row["task"] == "logic":
            for item in rows:
                assert solve_logic(item["logic_world"]) == item["messages"][-1]["content"]
            if row["selection"] in RELATIONS:
                assert {x["messages"][1]["content"] for x in rows} == {"真", "假", "信息不足"}
                assert all(x["logic_world"]["edges"] == row["logic_world"]["edges"] for x in rows)
        if row["split"] != "train":
            assert all(isinstance(x["messages"][1]["content"], str) for x in rows)
    assert seen == {(split, *key) for split in SPLITS for key in schedule}
    assert before == random.getstate()


def test_paired_references_and_no_hidden_teacher_in_inputs(tmp_path):
    cfg = small()["data"]
    root = tmp_path / "data"
    manifest = publish(cfg, root)
    assert publish(cfg, tmp_path / "repeat") == manifest
    rows = read_training_rows(root / "train.jsonl")
    addition = [r for r in rows if r["selection"] == "add"]
    assert [x["output_format"] for x in addition] == ["direct", "steps", "json", "tool"]
    a, b = addition[0]["question"].removeprefix("计算").removesuffix("。").split("+")
    answer = str(int(a) + int(b))
    assert all(x["answer"] == answer for x in addition)
    direct, steps, structured, tool = (x["messages"][-1]["content"] for x in addition)
    assert direct == answer and steps.endswith("答案：" + answer)
    assert parse_training_row(structured) == {"answer": answer}
    assert tool == [{"type": "python", "text": f"{a}+{b}"}, {"type": "python_output", "text": answer},
                    {"type": "text", "text": answer}]
    reverse, = [r for r in rows if r["selection"] == "edit.reverse"]
    assert reverse["messages"][-1]["content"] == reverse["source"][::-1]
    assert len([r for r in rows if r["selection"] == "instruction"]) == 7
    for item in training_rows(source(root), "train"):
        assert not {"logic_world", "source", "answer", "steps", "focus", "selection"} & item.keys()
    exact = {r["id"] for r in rows if r["scoring"] == "exact"}
    rewards = read_training_rows(root / "rlvr/train.jsonl")
    assert {r["sample_id"] for r in rewards} == exact
    assert all(rlvr_messages(r) == r["messages"] for r in rewards)


def test_native_cli_freeze_replay_and_split_isolation(tmp_path):
    cfg = small()
    path, root = tmp_path / "cfg.json", tmp_path / "bundle"
    zh_curriculum.publish_file(path, cfg)
    zh_curriculum.main(["data", "--config", str(path), "--data", str(root)])
    manifest = parse_training_row((root / "manifest.json").read_bytes())
    for name, expected in manifest["files"].items():
        assert sha256((root / name).read_bytes()).hexdigest() == expected
    questions, sources = {}, {}
    for split in SPLITS:
        name = f"{split}.jsonl"
        if split != "train":
            assert load_rows(root / name, manifest["files"][name])
        for row in read_training_rows(root / name):
            key = reward_question_key(row["messages"][0]["content"])
            assert questions.setdefault(key, split) == split
            if isinstance(row.get("source"), str):
                assert sources.setdefault(row["source"], split) == split
        if split in ("test", "ood"):
            with pytest.raises(ValueError, match="Sealed"):
                training_rows(source(root), split)
            assert not (root / "rlvr" / name).exists()

    tok = make_tokenizer()
    recipe = zh_curriculum.freeze(cfg, root, tok)
    epoch = tmp_path / "epoch.json"
    zh_curriculum.publish_file(epoch, recipe)
    stage = dict(mode="sft", args=[])
    sft_cycle.bind(stage, epoch)
    train, dev = replay(sft_cycle.validate(stage), tok, cfg["context"] + 1)
    assert all(row["split"] == "dev" for row in dev)
    assert all(row["split"] == "train" for row in train)
    assert recipe["coverage"]["sample"]["fraction"] == 1
    expected = Counter(r["group_id"] for r in training_rows(source(root), "train"))
    phases = []
    for metadata in recipe["phase_stats"]:
        portion = train[metadata["start"]:metadata["stop"]]
        members = defaultdict(list)
        for index, row in enumerate(portion):
            members[row["group_id"]].append(index)
        for group, positions in members.items():
            assert len(positions) == expected[group] == positions[-1] - positions[0] + 1
        phases.append(set(members))
    assert len(phases[0] & phases[1]) == 1
    observation = next(r for r in train if isinstance(r["messages"][-1]["content"], list))
    ids, mask, _ = render_supervised_conversation(tok, observation)
    start = ids.index(tok.encode_special("<|output_start|>"))
    stop = ids.index(tok.encode_special("<|output_end|>"))
    assert stop > start and not any(mask[start:stop + 1]) and all(mask[stop + 1:])
    with (root / "train.jsonl").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="Changed train data"):
        replay(recipe, tok, cfg["context"] + 1)


@pytest.mark.parametrize("change", [
    {"math": ["mean"]}, {"logic": ["invented"]}, {"text_ops": ["code.repair"]},
    {"text_ops": ["edit.invented"]}, {"level": True}, {"math": ["add", "add"]},
    {"number_range": [1, 10**6]}, {"train_math_views": ["tool", "tool"]},
])
def test_invalid_lesson_never_publishes(tmp_path, change):
    cfg = small()["data"]
    cfg["lessons"][0].update(change)
    root = tmp_path / "data"
    with pytest.raises(ValueError):
        publish(cfg, root)
    assert not root.exists()


def test_impossible_quota_rejects_entire_release(tmp_path):
    cfg = small()["data"]
    cfg["lessons"][0].update(number_range=[1, 2])
    cfg["groups_per_skill"]["train"] = 3
    with pytest.raises(ValueError, match="Insufficient unique groups"):
        publish(cfg, tmp_path / "impossible")
    assert not (tmp_path / "impossible").exists()


@pytest.mark.parametrize("change", [
    {"task": "code"}, {"task_family": "style"}, {"lesson": 3}, {"skill": "description_to_code"},
    {"output_format": "native"}, {"id": "unbound"},
])
def test_unrelated_specialists_cannot_use_a_course_label(change):
    cfg = small()["data"]
    rows, _ = next(generate(cfg))
    with pytest.raises(ValueError, match="specialist|Specialist"):
        check_row(dict(rows[0], **change), plan(cfg), "train")
