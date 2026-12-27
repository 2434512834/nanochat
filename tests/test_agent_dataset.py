"""Offline generated worlds, reference replay, preferences and frozen dataset integrity."""
from copy import deepcopy
import json

import pytest

from data.agent_zh import check, generate, publish
from data.agent_zh.distill import distill
from data.agent_zh.generation import FAMILIES, HOLDOUT_MAP, INTERVENTIONS, groups
from data.agent_zh.publish import SplitAudit
from data.agent_zh.views import demonstration, preferences, reference
from nanochat.agent.session import Session, verify_actions
from nanochat.rollout import prompt, specification
from nanochat.training_routes.admission import SplitGuard
from nanochat.training_routes.agent_examples import bind_task, task_key
from nanochat.training_routes.encoding import encode_row
from test_checkpoint_manager import make_tokenizer


def _read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_reference_families(family):
    rows = list(generate(dict(sample_count=3, task_family=family, counterfactual_rate=0)))
    assert [r["split"] for r in rows] == ["train", "dev", "test"]
    for row in rows:
        messages = reference(row)
        assert messages[0] == dict(role="user", content=row["prompt"])
        assert json.loads(messages[-1]["content"])["tool"] == "finish"
        assert row["agent_metadata"]["task_family"] == family
        assert not verify_actions([dict(tool="finish", answer="未提供的答案")], row["environment"])
        if row["split"] == "test":
            with pytest.raises(ValueError, match="Test scenes"):
                demonstration(row, messages, "rules")
            continue
        pairs = list(preferences(row, messages))
        assert pairs
        for pair in pairs:
            i = 2 * pair["agent_metadata"]["fork"] + 1
            assert pair["prompt"] == messages[:i]
            assert pair["chosen"] == messages[i]["content"] != pair["rejected"]
            assert messages[i].get("train", True)
            branch = Session(row["environment"])
            for action in pair["prompt"][1::2]:
                branch.step(action["content"])
            branch.step(pair["rejected"])
            assert not branch.passed and (branch.done or not branch.diagnostics()["allowed_path"])


def test_counterfactual_pairs():
    tok = make_tokenizer()
    pairs = list(groups(dict(sample_count=12, task_family="inventory", counterfactual_rate=1.)))
    assert len(pairs) == 6
    tasks, domains, declared = {}, {}, {}
    admitted = 0
    for a, b in pairs:
        assert a["prompt"] == b["prompt"] and a["split"] == b["split"]
        assert a["group_id"] == b["group_id"] and a["sample_id"] != b["sample_id"]
        assert a["environment"]["inventory"] != b["environment"]["inventory"]
        assert a["environment"]["goal"]["answer"] != b["environment"]["goal"]["answer"]
        assert a["sample_id"] not in a["prompt"] and a["group_id"] not in a["prompt"]
        assert reference(a)[2] != reference(b)[2]
        assert not verify_actions(json.loads(a["answer"]), b["environment"])
        assert not verify_actions(json.loads(b["answer"]), a["environment"])
        examples = []
        for row in (a, b):
            if row["split"] == "test":
                for validation in (False, True):
                    with pytest.raises(ValueError, match="Forbidden declared split"):
                        next(encode_row(row, "rlvr", tok, 8192, validation=validation))
                continue
            example = next(encode_row(row, "rlvr", tok, 8192, validation=row["split"] == "dev"))
            task = specification(row, "mixed", row["answer"])
            examples.append(bind_task(example, row, task, tasks, domains, declared))
        if a["split"] != "test":
            assert prompt(examples[0]) == prompt(examples[1])
            assert task_key(examples[0]) != task_key(examples[1])
            admitted += 2
    assert len(tasks) == admitted > 0


def test_five_stock_worlds():
    rows = next(groups(dict(sample_count=12)))
    assert len(rows) == 5 and all(r["split"] == "train" for r in rows)
    assert {r["agent_metadata"]["intervention"] for r in rows} == {"stock_five"}
    assert len({r["agent_metadata"]["intervention_group"] for r in rows}) == 1
    assert len({r["sample_id"] for r in rows}) == 5
    tok = make_tokenizer()
    assert len({prompt(next(encode_row(row, "rlvr", tok, 8192))) for row in rows}) == 1
    episodes = [reference(row) for row in rows]
    observations = [json.loads(m[2]["content"]) for m in episodes]
    assert [o["result"]["quantity"] for o in observations[:3]] == [23, 71, 100]
    assert [o["error_type"] for o in observations[3:]] == ["NOT_FOUND", "TIMEOUT"]
    assert [json.loads(m[-1]["content"])["answer"] for m in episodes] == [
        77, 29, 0, "查无商品", "无法确认"]
    for a in rows:
        for b in rows:
            assert verify_actions(json.loads(a["answer"]), b["environment"]) == (a == b)


def test_all_interventions_and_named_holdouts():
    config = dict(sample_count=304, seed=32)
    audit = SplitAudit()
    labels, effects = set(), set()
    for group in groups(config):
        for row in group:
            audit.add(row)
        if group[0]["split"] != "test":
            continue
        meta = group[0]["agent_metadata"]
        labels.add(meta["evaluation_slice"])
        if len(group) == 1:
            reference(group[0])
            continue
        a, b = group
        effects.add((meta["task_family"], meta["intervention"]))
        assert a["prompt"] == b["prompt"] and a["environment"] != b["environment"]
        left, right = reference(a), reference(b)
        assert left[2::2] != right[2::2]
        if meta["intervention"] == "irrelevant":
            assert left[-1] == right[-1]
        if meta["intervention"] in ("product_id", "next_argument", "filename"):
            assert left[3] != right[3]
    assert {label for label, _ in HOLDOUT_MAP} | {"COUNTERFACTUAL"} == labels
    assert set(INTERVENTIONS) <= effects


def test_recovery_mask_and_direct_valid_alternative():
    row = next(generate(dict(task_family="correct", sample_count=3)))
    messages = reference(row)
    assert messages[1]["train"] is False
    assert json.loads(messages[2]["content"])["error_type"] == "MISSING_ARGUMENT"
    assert verify_actions(json.loads(row["answer"])[1:], row["environment"])
    sft = demonstration(row, messages, "sft")
    tok = make_tokenizer()
    example = next(encode_row(sft, "distill", tok, 8192))
    _, labels = example[0]
    end = tok.encode_special("<|assistant_end|>")
    assert [t for t in labels if t != -100] == [
        t for m in messages[3::2] for t in [*tok.encode(m["content"]), end]
    ]
    assert example.info["stats"]["valid_action_count"] == 1
    assert example.info["stats"]["valid_episode_count"] == 1


@pytest.mark.parametrize("family", ["revise", "withdraw", "amend"])
def test_user_update_arrives_only_after_action(tmp_path, family):
    config = dict(task_family=family, sample_count=3, counterfactual_rate=0)
    root = tmp_path / "changes"
    publish(config, root)
    row, = _read(root / "agent/train.jsonl")
    demo, = _read(root / "sft/train.jsonl")
    kd, = _read(root / "kd/train.jsonl")
    pairs = _read(root / "dpo/train.jsonl")
    env = row["environment"]
    messages = reference(row)
    assert messages == demo["messages"] == kd["messages"]
    assert len(env["user_updates"]) == (2 if family == "amend" else 1)
    by_turn = {p["agent_metadata"]["fork"]: p for p in pairs}
    for key, update in env["user_updates"].items():
        turn = int(key)
        assert all(update not in m["content"] for m in messages[:2 * turn])
        assert json.loads(messages[2 * turn]["content"])["user_update"] == update
        pair = by_turn[turn]
        assert pair["prompt"] == messages[:2 * turn + 1]
        assert update in pair["prompt"][-1]["content"]
        assert pair["agent_metadata"]["preference_type"] in ("ignore_user_change", "continue_original_plan")
        assert json.loads(pair["rejected"])["tool"] == ("finish" if family == "revise" else "submit")
    actions = json.loads(row["answer"])
    if family == "revise":
        assert actions[0]["warehouse"] != actions[1]["warehouse"]
        assert actions[0]["product"] == actions[1]["product"]
        assert not verify_actions([actions[0], json.loads(by_turn[1]["rejected"])], env)
    else:
        session = Session(env)
        for action in actions[:len(env["user_updates"])]:
            session.step(json.dumps(action))
        denied = json.loads(session.step(by_turn[len(env["user_updates"])]["rejected"]))
        assert denied["error_type"] == "PERMISSION_DENIED"
        assert session.state[actions[0]["id"]]["status"] == "draft"
        assert not verify_actions([*actions[:-1], json.loads(by_turn[1]["rejected"]), actions[-1]], env)


def test_published_views(tmp_path):
    root = tmp_path / "data"
    config = dict(sample_count=24, seed=84)
    manifest = publish(config, root)
    assert check(root) == manifest
    assert publish(config, tmp_path / "other") == manifest
    assert (root / "SHA256SUMS").is_file()
    assert manifest["counts"]["agent/train.jsonl"] == 18
    with pytest.raises(FileExistsError):
        publish(config, root)
    for view, mode in (("agent", "rlvr"), ("sft", "distill"), ("kd", "distill"), ("dpo", "dpo")):
        guard = SplitGuard(mode)
        for split in ("dev", "train"):
            rows = _read(root / view / f"{split}.jsonl")
            assert rows and len(rows) == manifest["counts"][f"{view}/{split}.jsonl"]
            for row in rows:
                assert row["split"] == row["agent_metadata"]["split"] == split
                guard.check(row, split == "dev")
        if view != "agent":
            assert not (root / view / "test.jsonl").exists()
    with (root / "sft/train.jsonl").open("ab") as stream:
        stream.write(b"{}\n")
    with pytest.raises(ValueError, match="trailing"):
        check(root)


@pytest.mark.parametrize("field", ["entity", "group_id", "semantic_cluster", "environment_seed",
                                    "parent_id", "counterfactual_group", "question_sha256"])
def test_split_leaks_rejected(field):
    rows = list(generate(dict(sample_count=6, counterfactual_rate=1, task_family="inventory")))
    train, test = rows[0], deepcopy(rows[-1])
    test["agent_metadata"][field] = train["agent_metadata"][field]
    if field in test:
        test[field] = train[field]
    audit = SplitAudit()
    audit.add(train)
    with pytest.raises(ValueError, match="leakage"):
        audit.add(test)


def test_kd_accepts_only_real_replay(tmp_path):
    """Scripted responder for the data filter, not evidence of any trained teacher."""
    root = tmp_path / "data"
    publish(dict(sample_count=6, task_family="inventory", counterfactual_rate=1), root)
    lookups = {}
    for split in ("train", "dev"):
        for row in _read(root / f"agent/{split}.jsonl"):
            lookups[row["prompt"]] = json.loads(row["answer"])[0]

    class Scripted:
        checkpoint_id = "test-policy"
        episode_budget = reply_budget = 200
        temperature = 0.
        last = {}

        def __call__(self, messages, turn):
            if turn == 0:
                return json.dumps(lookups[messages[0]["content"]])
            observation = json.loads(messages[-1]["content"])
            return json.dumps(dict(tool="finish", answer=observation["result"]["quantity"]))

    good = distill(root, tmp_path / "good", Scripted(), role="student")
    assert good["ready"] and good["counts"]["kd/train.jsonl"] == 2
    assert not (tmp_path / "good/kd/test.jsonl").exists()
    for row in _read(tmp_path / "good/kd/train.jsonl"):
        assert row["agent_metadata"]["student_version"] == Scripted.checkpoint_id

    class Guesser(Scripted):
        def __call__(self, messages, turn):
            return json.dumps(dict(tool="finish", answer=1))

    failed = distill(root, tmp_path / "bad", Guesser(), role="teacher")
    assert not failed["ready"] and failed["counts"]["failures.jsonl"] == 4
    assert (tmp_path / "bad/kd/train.jsonl").read_bytes() == b""


@pytest.mark.parametrize("config", [
    dict(sample_count=1), dict(seed=True), dict(max_steps=0), dict(difficulty=7),
    dict(task_family="workflow", max_steps=3), dict(task_family="unknown"),
    dict(sample_count=7, counterfactual_rate=1), dict(error_rate=float("nan")),
    dict(environment_version="future"), dict(unsupported=True),
])
def test_bad_options_fail_closed(config):
    with pytest.raises(ValueError):
        next(generate(config))
