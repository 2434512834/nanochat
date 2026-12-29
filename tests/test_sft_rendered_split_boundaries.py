import pytest

from data.session_identity import session_hash
from scripts.chat_sft_core import ConversationPacker
from scripts.sft_admission import reject_rendered_overlap, verify_lccc_rendered_overlap
from tasks.lccc import classify_lccc_turns, render_lccc_conversation
from tokenizer_test_helpers import make_tokenizer


@pytest.fixture
def pack():
    tokenizer = make_tokenizer()
    end = tokenizer.encode_special("<|assistant_end|>")

    def build(*rows):
        def render(turns):
            classified = classify_lccc_turns(turns)
            if classified["status"] == "rejected":
                return None
            return render_lccc_conversation(tokenizer, classified, 64, end)

        return ConversationPacker(rows, render, 0, 64, 1)

    return build


@pytest.mark.parametrize("tail", [[], ["Unanswered follow-up"]])
def test_collision_reports_rendered_split_indices(pack, tail):
    pair = ["What is two plus two?", "Four."]
    train = pack(["Unrelated question", "Different answer"], pair + tail)
    validation = pack(pair)
    with pytest.raises(ValueError, match=r"train\[1\] and val\[0\]"):
        reject_rendered_overlap(train, validation)
    with pytest.raises(ValueError, match=r"test\[0\] and val\[0\]"):
        reject_rendered_overlap(pack(["Unrelated question", "Different answer"]),
                                validation, test=pack(pair + tail))


def test_distinct_and_rejected_dialogues_do_not_form_overlap(pack):
    train = pack([], ["Question", 3], ["Train question", "Train answer"])
    validation = pack([], ["Question", 3], ["Validation question", "Validation answer"])
    for dataset in (train, validation):
        assert dataset.prepare_example(0) == (None, "no_complete_reply")
        assert dataset.prepare_example(1) == (None, "no_complete_reply")
        assert dataset.prepare_example(2)[0] is not None
    reject_rendered_overlap(train, validation)


def test_lccc_overlap_cache_only_reuses_matching_success(pack, tmp_path):
    pair = ["Validation question", "Validation answer"]
    validation = pack(pair)
    train = pack(["Train question", "Train answer"])
    train.data_binding = {"data_fingerprint": "first"}
    assert not verify_lccc_rendered_overlap(train, validation, None, tmp_path, {"context": 63})
    assert verify_lccc_rendered_overlap(train, validation, None, tmp_path, {"context": 63})
    overlapping = pack(pair)
    overlapping.data_binding = {"data_fingerprint": "changed"}
    for _ in range(2):
        with pytest.raises(ValueError, match=r"train\[0\] and val\[0\]"):
            verify_lccc_rendered_overlap(overlapping, validation, None, tmp_path, {"context": 63})


def test_session_normalization_preserves_dialogue_boundaries():
    assert session_hash([" Ｑ uestion ", "ＡＮＳＷＥＲ"]) == session_hash(["question", "answer"])
    assert session_hash(["question ans", "wer"]) != session_hash(["question", "answer"])


def test_mixed_split_audit_distinguishes_normalized_duplicate_and_answer_variant():
    tokenizer = make_tokenizer()
    end = tokenizer.encode_special("<|assistant_end|>")

    def row(prompt, answer):
        return {"messages": [{"role": "user", "content": prompt},
                             {"role": "assistant", "content": answer}]}

    duplicate = row("Ｑuestion\u3000here", "First answer")
    variant = row("Question here", "Second answer")
    repeated_train = row("Different question", "First answer")

    def build(rows):
        return ConversationPacker(
            rows, lambda item: render_lccc_conversation(tokenizer, item, 64, end),
            tokenizer.get_bos_token_id(), 64, 1,
        )

    audit = reject_rendered_overlap(
        build([duplicate, variant, repeated_train, repeated_train]),
        build([row("Question here", "First  answer")]),
        test=build([row("Held out question", "Held out answer")]),
        exclude_train=True,
    )
    train = audit["splits"]["train"]
    assert audit["excluded_train"] == [0]
    assert train["counts"]["overlap_prompt"] == 2
    assert train["counts"]["overlap_conversation"] == 1
    assert train["counts"]["effective_examples"] == 3
    assert train["rejection_reasons"] == {"heldout_overlap": 1}


def test_shared_base_source_rejects_heldout_copy_and_dialogue_prefix(tmp_path):
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq

    from nanochat.dataset_isolation import checked_sha256
    from scripts.sft_admission import audit_shared_base_source

    train = tmp_path / "train.parquet"
    pq.write_table(pa.table({"text": ["Question here\nFirst answer"]}), train)
    saved = {"shards": [{"split": "train", "source": "lccc", "path": str(train),
                          "sha256": checked_sha256(train)[0]}]}
    val = tmp_path / "val.parquet"
    shutil.copyfile(train, val)
    with pytest.raises(ValueError, match="held-out shard was in Base Train"):
        audit_shared_base_source(saved, tmp_path, {"val": [val]})

    pq.write_table(pa.table({"turns": [["Ｑuestion here", "First  answer", "More?"]]}), val)
    with pytest.raises(ValueError, match="held-out text matches Base Train"):
        audit_shared_base_source(saved, tmp_path, {"val": [val]})

    pq.write_table(pa.table({"turns": [["Question here", "Another answer"]]}), val)
    result = audit_shared_base_source(saved, tmp_path, {"val": [val]})
    assert result == {"status": "passed", "base_train_shards": 1, "base_train_documents": 1,
                      "sft_heldout_shards": 1}
