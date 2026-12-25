"""Exact effective supervision and paired checkpoint/report admission."""
from copy import deepcopy

import pytest

from data.zh_skills.publish import encode
from eval.fixed_scoring import fingerprint_protocol
from nanochat import local_recipe
from nanochat.chat_protocol import render_supervised_conversation
from scripts import zh_replay
from test_checkpoint_manager import make_tokenizer


def _sources(tmp_path):
    for name in zh_replay.DOMAINS:
        root = tmp_path / name
        root.mkdir()
        for split, count in (("train", 24), ("dev", 2)):
            with (root / f"{split}.jsonl").open("wb") as stream:
                for i in range(count):
                    messages = [dict(role="user", content=f"{name} {split} 第{i}题"),
                                dict(role="assistant", content="x")]
                    stream.write(encode(dict(messages=messages, split=split)))
    return tmp_path / "specialist", tmp_path / "general"


def _freeze(tmp_path, inputs, total=40):
    return zh_replay.freeze(*inputs, make_tokenizer(), tmp_path / "arms", length=128, total=total,
                            specialist_kind="jsonl", general_kind="jsonl")


def test_cli_native_replay_and_tampering(tmp_path, monkeypatch):
    tok = make_tokenizer()
    tok.save(tmp_path / "tokenizer")
    monkeypatch.delenv("NANOCHAT_TOKENIZER_SHA256", raising=False)
    specialist, general = _sources(tmp_path)
    out = tmp_path / "arms"
    args = ["freeze", "--specialist", str(specialist), "--specialist-kind", "jsonl",
            "--general", str(general), "--general-kind", "jsonl", "--supervised-tokens", "40",
            "--max-seq-len", "128", "--tokenizer-dir", str(tmp_path / "tokenizer"), "--output", str(out)]
    zh_replay.main(args)
    with pytest.raises(FileExistsError):
        zh_replay.main(args)
    manifest = local_recipe.read_recipe(out / "manifest.json")
    dev_hashes = set()
    for ratio in (0, 5, 10, 20):
        root = out / f"replay-{ratio}"
        plan = local_recipe.read_recipe(root / "recipe.json")
        train, dev = local_recipe.replay(plan, tok, 129)
        dev_hashes.add((root / "dev.jsonl").read_bytes())
        assert len(dev) == 4 and len(train) == 20
        seen = dict(general=0, specialist=0)
        for row in train:
            _, mask, _ = render_supervised_conversation(tok, row)
            seen[row["domain"]] += sum(mask[1:])
        assert sum(seen.values()) == 40
        assert 100 * seen["general"] == 40 * ratio
        assert manifest["arms"][root.name]["supervised"] == seen
    assert len(dev_hashes) == 1
    with (root / "train.jsonl").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        local_recipe.replay(plan, tok, 129)


def test_exact_selection_reconsiders_prefix_without_splitting_groups():
    groups = [(4, ["a"]), (3, ["b", "c"]), (3, ["d"])]
    assert sorted(zh_replay._select(groups, 6)) == ["b", "c", "d"]
    with pytest.raises(ValueError, match="whole-group"):
        zh_replay._select(groups, 5)


@pytest.mark.parametrize("total", [True, 0, -20, 21, 20, 60])
def test_unattainable_never_publishes(tmp_path, total):
    # At total=20 the general 5% share would need a one-token example.
    with pytest.raises(ValueError):
        _freeze(tmp_path, _sources(tmp_path), total)
    assert not (tmp_path / "arms").exists()


def test_cross_domain_prompt_leakage(tmp_path):
    specialist, general = _sources(tmp_path)
    messages = [dict(role="user", content="specialist train 第0题"), dict(role="assistant", content="y")]
    (general / "dev.jsonl").write_bytes(encode(dict(messages=messages)))
    with pytest.raises(ValueError, match="leakage"):
        _freeze(tmp_path, (specialist, general))
    assert not (tmp_path / "arms").exists()


def _meta(plan):
    digest = plan["recipe_sha256"]
    resume = dict(step=3, committed_examples=20, committed_targets=40, data_fingerprint=digest,
                  config=dict(num_iterations=-1, sampling_recipe_sha256=digest))
    return dict(step=3, model_config={}, sft_final_eval_required=True, sft_resume=resume,
                sft_coverage=dict(committed_examples=20, effective_targets=40, rejected_seen=0),
                sft_exposures=dict(local_distribution=deepcopy(plan["distribution"])),
                sampling_state=dict(recipe_sha256=digest), sft_parent_id="parent", checkpoint_id="child")


def _report(plan, task, decisions, parent):
    checkpoint = "parent" if parent else "child"
    settings = dict(split="test", tasks=[task], mode="free")
    protocol = fingerprint_protocol(suite_sha256="a" * 64, tokenizer_sha256=plan["tokenizer"],
                                    checkpoint_id=checkpoint, settings=settings)
    items = [dict(id=f"{task}#{i}", task=task, skill="demo", group_id="g", answer="x",
                  scoring="exact", correct=v) for i, v in enumerate(decisions)]
    return dict(protocol=protocol, suite=dict(sha256="a" * 64, split="test"), items=items,
                model=dict(checkpoint_id=checkpoint, step=1 if parent else 3), summary=dict(turns=len(items)))


def test_compare_rejects_stale_or_partial_measurements(tmp_path):
    _freeze(tmp_path, _sources(tmp_path))
    recipe = tmp_path / "arms/replay-10/recipe.json"
    plan = local_recipe.read_recipe(recipe)
    meta = _meta(plan)
    reports = {name: [_report(plan, name, [name == "general", False, None], True),
                      _report(plan, name, [False, True, None], False)] for name in zh_replay.DOMAINS}
    result = zh_replay.compare(recipe, meta, reports)
    assert result["replay_percent"] == 10 and result["supervised_tokens"] == 40
    common = result["metrics"]["general"]
    assert common["retention_rate"] == 0 and common["accuracy_delta"] == 0
    assert common["regressed_ids"] == ["general#0"] and common["recovered_ids"] == ["general#1"]
    assert common["unscored_turns"] == 1
    assert result["metrics"]["specialist"]["retention_rate"] == zh_replay.UNVERIFIED
    broken = deepcopy(reports)
    broken["general"][1]["items"][0]["id"] = "general#1"
    with pytest.raises(ValueError, match="duplicate"):
        zh_replay.compare(recipe, meta, broken)
    broken = deepcopy(reports)
    broken["general"][1]["protocol"]["settings"]["mode"] = "verified"
    with pytest.raises(ValueError, match="protocol"):
        zh_replay.compare(recipe, meta, broken)
    with pytest.raises(ValueError, match="protocol"):
        zh_replay.compare(recipe, dict(meta, sft_parent_id="wrong"), reports)
    meta["sft_exposures"]["local_distribution"]["domain"]["general"]["supervised"] -= 1
    with pytest.raises(ValueError, match="committed"):
        zh_replay.compare(recipe, meta, reports)
