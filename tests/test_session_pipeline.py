"""Cross-stage checks using frozen Parquet views, native JSONL and local SFT."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.session_identity import SESSION_VERSION, compact_hash, session_hash
from eval.strict import check_inventory
from nanochat.training_routes import session_audit
from nanochat.training_routes.admission import prompt_key
from nanochat.training_routes.pipeline_audit import audit_stage_splits, imported_reward
from scripts.text_inventory import prepare_view


def _view(tmp_path):
    data = tmp_path / "raw"
    for split, text, group in (("train", "东 站\nＦＯＯ", "pool"), ("val", "西 站\nBar", "reserved")):
        folder = data / "base" / split
        folder.mkdir(parents=True)
        pq.write_table(pa.table({"text": [text], "session_id": [group],
                                 "source_document": [[f"source-{group}"]]}), folder / "data.parquet")
    root, manifest = prepare_view(data, tmp_path / "cache", [], base_only=True)
    return dict(directory=str(root), **manifest)


def _stage(tmp_path, mode, train, validation):
    paths = [tmp_path / f"{mode}-{key}.jsonl" for key in ("train", "val")]
    for path, row in zip(paths, (train, validation), strict=True):
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return dict(name=mode, mode=mode, args=["--train", str(paths[0]), "--validation", str(paths[1])])


def _dialogue(prompt, answer, **fields):
    return dict(messages=[dict(role="user", content=prompt), dict(role="assistant", content=answer)], **fields)


def test_new_policy_is_explicit_and_pinned():
    spec = {}
    assert not session_audit.configure(spec) and not spec
    assert session_audit.configure(spec, True) and spec["session_isolation"] == SESSION_VERSION
    with pytest.raises(ValueError, match="version"):
        session_audit.enabled(dict(session_isolation="unsupported"))
    assert session_hash(["Ａ b", "c"]) == session_hash(["ab", "Ｃ"])
    assert session_hash(["a", "bc"]) != session_hash(["ab", "c"])
    with pytest.raises(ValueError):
        session_hash(["q", " "])


@pytest.mark.parametrize("train,held", [
    (_dialogue("西站", "ＢＡＲ"), _dialogue("新问题", "新回复")),
    (_dialogue("新问题", "新回复"), _dialogue("东站", "foo")),
    (_dialogue("其他内容", "回复", conversation_id="reserved"), _dialogue("新问题", "新回复")),
    (_dialogue("不同上下文", "答案", document_id="source-reserved"), _dialogue("新问题", "新回复")),
    (_dialogue("其他问题", "新的答案"), _dialogue("另一份数据", "参考", source_document_id="source-pool")),
])
def test_both_directions_and_metadata(tmp_path, train, held):
    stage = _stage(tmp_path, "distill", train, held)
    with pytest.raises(ValueError, match="Validation leakage"):
        audit_stage_splits([stage], session_isolation=True, parquet_view=_view(tmp_path))


def test_unanswered_tail_removed_before_parquet_comparison(tmp_path):
    for name in ("base", "dialogue"):
        for split in ("train", "val"):
            folder = tmp_path / "data" / name / split
            folder.mkdir(parents=True)
            values = {"text": [f"base-{split}"]} if name == "base" else {
                "turns": [[f"问题-{split}", "正确", "未回复"]]}
            pq.write_table(pa.table(values), folder / "one.parquet")
    root, manifest = prepare_view(tmp_path / "data", tmp_path / "cache", [])
    opts = dict(session_isolation=True, parquet_view=dict(directory=str(root), **manifest))
    audit_stage_splits([], [dict(messages="未回复")], **opts)
    with pytest.raises(ValueError, match="Validation leakage"):
        audit_stage_splits([], [dict(messages="问题- TRAIN")], **opts)


def test_local_lccc_audit_identity_does_not_change_training_examples(tmp_path):
    from tasks.lccc import LCCC
    split = tmp_path / "train"
    split.mkdir()
    pq.write_table(pa.table({"turns": [["问", "答"]], "conversation_id": ["abc"],
                             "sample_id": ["row"]}), split / "a.parquet")
    raw = LCCC(tmp_path, "train")[0]
    audited = LCCC(tmp_path, "train", include_identity=True)[0]
    assert set(raw) == {"messages"}
    assert audited == dict(raw, conversation_id="abc", sample_id="row")
    with pytest.raises(ValueError, match="conversation"):
        audit_stage_splits([], sft_rows=([audited], [_dialogue("新问题", "新答", session_id="abc")]),
                           session_isolation=True)


def test_local_sft_replay_repair_and_preferences(tmp_path):
    local = ([_dialogue("甲", "乙", session_id=0)], [_dialogue("丙", "丁")])
    stage = _stage(tmp_path, "cpt", dict(text="安全训练"), dict(text="另外的内容", episode_id="0"))
    with pytest.raises(ValueError, match="conversation"):
        audit_stage_splits([stage], sft_rows=local, session_isolation=True)
    with pytest.raises(ValueError, match="Validation leakage"):
        audit_stage_splits([], sft_rows=local, repair_train=[dict(prompt=" 丙 ")], session_isolation=True)
    preference = _stage(tmp_path, "dpo", dict(prompt="q", chosen="ok", rejected="No"),
                        dict(prompt="new", chosen="up", rejected="down"))
    with pytest.raises(ValueError, match="compact"):
        audit_stage_splits([preference], [dict(messages="Ｑ NO")], session_isolation=True)
    config = tmp_path / "replay.json"
    config.write_text(json.dumps(dict(domains=dict(news=dict(train=stage["args"][1],
                                                             validation=stage["args"][3])))))
    with pytest.raises(ValueError, match="conversation"):
        audit_stage_splits([], continual_paths=[config], session_isolation=True, sft_rows=local)


def test_inventory_failure_is_atomic_and_resume_pins_both_sets(tmp_path):
    view = _view(tmp_path)
    target = tmp_path / "training.sha256"
    with pytest.raises(ValueError, match="leakage"):
        with session_audit.extended_inventory(tmp_path, view) as stream:
            audit_stage_splits([], [dict(messages="东站foo")], session_isolation=True,
                               parquet_view=view, inventory=stream)
    assert not target.exists()
    for _ in range(2):
        with session_audit.extended_inventory(tmp_path, view) as stream:
            audit_stage_splits([], session_isolation=True, parquet_view=view, inventory=stream)
        assert check_inventory(target) != view["inventory_digest"]
        assert {prompt_key("东 站\nＦＯＯ").hex(), compact_hash("东站foo")} <= set(target.read_text().splitlines())
    assert check_inventory(Path(view["directory"]) / target.name) == view["inventory_digest"]
    target.write_bytes(b"x")
    with pytest.raises(ValueError):
        with session_audit.extended_inventory(tmp_path, view):
            pass
    assert target.read_bytes() == b"x"


def test_reward_inventory_cannot_downgrade_in_session_mode(tmp_path):
    import torch
    path = tmp_path / "head.pt"
    stage = dict(args=["--online-reward", str(path)])
    original = dict(prompts=[prompt_key("Ａ b").hex()])
    torch.save(original, path)
    assert imported_reward(stage)[1] == set(original["prompts"])
    with pytest.raises(ValueError, match="session inventory"):
        imported_reward(stage, session_isolation=True)
    torch.save(dict(original, session_isolation=SESSION_VERSION, compact_prompts=[compact_hash("Ａ b")]), path)
    _, prompts = imported_reward(stage, session_isolation=True)
    with pytest.raises(ValueError, match="overlaps"):
        audit_stage_splits([], [dict(messages="ab")], session_isolation=True, reward_prompts=prompts)
