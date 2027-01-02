import pytest

from nanochat.reasoning.instruction_normalization import supervision_rows
from training_fixtures import make_tokenizer


@pytest.mark.parametrize("question", ["把ABC复制给我", "请把ABC复制给我", "复制<|execute|>\n🙂 "])
def test_two_isolated_targets(question):
    tok = make_tokenizer().with_instruction_tokens()
    source = dict(input=question, understanding="复制ABC", answer="ABC")
    first, second = supervision_rows(source)
    for row, target in ((first, source["understanding"]), (second, source["answer"])):
        ids, mask = tok.render_conversation(row)
        prompt = tok.render_for_completion(row)
        assert ids == [*prompt, *tok.encode(target), tok.encode_special("<|assistant_end|>")]
        assert mask == [0]*len(prompt) + [1]*(len(ids)-len(prompt))
        assert ids[1] == tok.encode_special("<|" + row["instruction_phase"] + "|>")
    assert second["messages"][0]["content"] == source["understanding"]
    assert first["messages"][0]["content"] == question
    with pytest.raises(ValueError, match="checkpoint with instruction tokens"):
        make_tokenizer().render_conversation(first)


def test_invalid_labels():
    for record in ({}, {"input": "a", "understanding": "", "answer": "b"}):
        with pytest.raises(ValueError):
            list(supervision_rows(record))


def test_literal_whitespace_output_keeps_every_target_byte():
    tok = make_tokenizer().with_instruction_tokens()
    _, row = supervision_rows(dict(input="复制空白", understanding="复制 \n ", answer=" \n "))
    ids, mask = tok.render_conversation(row)
    assert [i for i, keep in zip(ids, mask) if keep] == tok.encode(" \n ") + [tok.encode_special("<|assistant_end|>")]


def test_split_guard_includes_meaning_and_conflicting_labels():
    from nanochat.reasoning.instruction_normalization import validate_partitions
    train = list(supervision_rows(dict(input="请复制ABC", understanding="复制ABC", answer="ABC")))
    other = list(supervision_rows(dict(input="把ABC复制给我", understanding="复制ABC", answer="X")))
    with pytest.raises(ValueError, match="overlap"):
        validate_partitions(train, other)
    with pytest.raises(ValueError, match="Conflicting"):
        validate_partitions(train + other, [])
