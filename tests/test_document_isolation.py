"""Document identity must survive derivation and conversion into different training views."""
import json

import pytest

from nanochat.training_ops.quality import audit_rows
from nanochat.training_ops.recipe_sources import split_guard
from nanochat.training_routes.admission import SplitGuard, document_ids
from nanochat.training_routes.continual import register
from nanochat.training_routes.mining import validation_rows
from nanochat.training_routes.pipeline_audit import audit_stage_splits


def _chat(question, **fields):
    return dict(messages=[dict(role="user", content=question), dict(role="assistant", content="reply")],
                **fields)


@pytest.mark.parametrize("session", [False, True])
def test_held_out_document_blocks_unrelated_derived_questions(session):
    held = set()
    register(held, dict(text="original article", document_id=0), True, session_isolation=session)
    guard = SplitGuard("distill", held_out=held, session_isolation=session)
    for fields in (dict(source_document_id=" 0 "), dict(source_document=["other", 0]),
                   dict(agent_metadata=dict(split="train", source_document=["chapter", "0"]))):
        with pytest.raises(ValueError, match="Validation leakage.*document"):
            guard.check(_chat("different prompt", **fields), False)
    guard.check(_chat("novel prompt", source_id=0, group_id=0, source_document=[]), False)
    guard.check(_chat("no document"), False)
    guard.check(_chat("outside", agent_metadata=dict(split="train", source_document=[])), False)


@pytest.mark.parametrize("fields", [
    dict(document_id=[]), dict(source_document_id=False), dict(source_document=" "),
    dict(source_document=[0, None]), dict(source_document=[["doc"]]),
    dict(agent_metadata=dict(source_document=["doc", True])),
])
def test_bad_ids_cannot_silently_disable_isolation(fields):
    with pytest.raises(ValueError, match="Invalid .*document"):
        list(document_ids(fields))


def test_source_aliases_survive_mining_without_copying_the_rubric():
    row = dict(prompt=[dict(role="user", content="prompt")], chosen="a", rejected="b", rubric="private",
               document_id="root", source_document_id="parent", source_document=["sub", "extra"])
    for mode in ("distill", "dpo"):
        derived, = validation_rows([row], mode)
        assert set(document_ids(derived)) == {"root", "parent", "sub", "extra"}
        assert "rubric" not in derived


def test_development_cases_and_local_sft_retain_source_ids(tmp_path):
    train, val = tmp_path / "train", tmp_path / "val"
    train.write_text(json.dumps(dict(text="training article", source_document_id="ref-a")), encoding="utf8")
    val.write_text(json.dumps(dict(text="dev article", document_id="ref-b")), encoding="utf8")
    stage = dict(name="read", mode="cpt", args=["--train", str(train), "--validation", str(val)])
    with pytest.raises(ValueError, match="document"):
        audit_stage_splits([stage], dev_cases=[dict(messages="question", document_id="ref-a")])
    with pytest.raises(ValueError, match="document"):
        audit_stage_splits([stage], sft_rows=([], [_chat("qa", source_document=["ref-a"])]))
    with pytest.raises(ValueError, match="document"):
        audit_stage_splits([stage], sft_rows=([_chat("zz", source_document=["ref-b"])], []))
    audit_stage_splits([stage], sft_rows=([_chat("new", source_id="ref-b")], []))


def test_recipe_and_quality_share_nested_sources():
    train = _chat("train", agent_metadata=dict(question_sha256="xyz", source_document=["a", "b"]))
    dev = _chat("dev", source_document_id="b")
    with pytest.raises(ValueError, match="document"):
        split_guard([train], [dev])
    report = audit_rows([dict(source_id="recipe", split=split, rows=iter([row]))
                         for split, row in (("train", train), ("dev", dev))])
    assert report["status"] == "BLOCKED"
    assert report["leakage"]["document"] == 1
