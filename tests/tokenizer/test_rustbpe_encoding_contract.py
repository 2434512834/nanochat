import pytest
import tiktoken

from nanochat.tokenizer.tokenizer import SPLIT_PATTERN


def test_native_training_exports_identical_tiktoken_ids():
    rustbpe = pytest.importorskip("rustbpe")
    native = rustbpe.Tokenizer()
    corpus = ["aaaaa"] * 4 + ["ababab"] * 3 + ["岚涵岚", "涵岚涵"] * 2
    native.train_from_iterator(iter(corpus), 268, buffer_size=2, pattern=SPLIT_PATTERN)
    ranks = dict(native.get_mergeable_ranks())
    assert len(ranks) == 268

    runtime = tiktoken.Encoding(
        name="rustbpe-encoding-contract",
        pat_str=native.get_pattern(),
        mergeable_ranks=ranks,
        special_tokens={},
    )
    for text in (*corpus, "岚涵，OpenAI 358", "你好🙂\r\n", "e\u0301", "𠮷野家", "展\U00032E3D+"):
        ids = native.encode(text)
        assert runtime.encode_ordinary(text) == ids, repr(text)
        assert runtime.decode_bytes(ids) == text.encode("utf-8")

    # "ab" can contribute only one merge, so an exact-size retrain must fail.
    with pytest.raises(ValueError, match="could not reach the requested vocab size"):
        native.train_from_iterator(iter(["ab"] * 3), 258, pattern=SPLIT_PATTERN)
    assert dict(native.get_mergeable_ranks()) == ranks
    assert native.encode("岚涵") == runtime.encode_ordinary("岚涵")
