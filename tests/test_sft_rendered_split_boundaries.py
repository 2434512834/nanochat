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
