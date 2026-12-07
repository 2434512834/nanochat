import pytest

from nanochat.tokenizer.tokenizer import SPLIT_PATTERN


def _train(native, corpus, *, size=264, buffer=2, **kwargs):
    native.train_from_iterator(
        iter(corpus), size, buffer_size=buffer, pattern=SPLIT_PATTERN, **kwargs
    )


def _state(native):
    return native.get_pattern(), dict(native.get_mergeable_ranks()), native.get_last_training_stats()


def test_training_rank_determinism():
    native = pytest.importorskip("rustbpe").Tokenizer()
    corpus = ["aaaaaaaa", "abababab", "中文中文", "ab", "cd", "ab", ""]
    _train(native, corpus)
    expected = _state(native)[1]
    for docs in (corpus, list(reversed(corpus)), [doc for doc in corpus if doc]):
        for buffer in (1, 4, 32):
            _train(native, docs, buffer=buffer)
            assert _state(native)[1] == expected


def test_pair_ties_and_document_boundaries():
    native = pytest.importorskip("rustbpe").Tokenizer()
    _train(native, ["cd", "ab"], size=257)
    assert _state(native)[1][b"ab"] == 256
    before = _state(native)
    with pytest.raises(ValueError, match="could not reach the requested vocab size"):
        _train(native, ["a", "", "b", "a", "b"], size=257)
    assert _state(native) == before


@pytest.mark.parametrize("fault", [RuntimeError, KeyboardInterrupt])
def test_iterator_failure_rolls_back_complete_state(fault):
    native = pytest.importorskip("rustbpe").Tokenizer()
    _train(native, ["abcabcabc", "aaaaaaaa", "中文中文"])
    before = _state(native)

    def records():
        yield "newnew"
        yield "otherother"
        yield "moremore"
        raise fault("iterator stopped")

    with pytest.raises(fault, match="iterator stopped"):
        _train(native, records())
    assert _state(native) == before


def test_budget_rejects_before_iterator_consumption_and_during_ingestion():
    native = pytest.importorskip("rustbpe").Tokenizer()
    _train(native, ["abcabcabc", "aaaaaaaa", "中文中文"])
    before = _state(native)
    consumed = []

    def records():
        consumed.append(True)
        yield "中文" * 500_000

    with pytest.raises(MemoryError):
        _train(native, records(), memory_limit_bytes=1)
    assert not consumed
    assert _state(native) == before

    budget = before[2]["estimated_peak_bytes"]
    with pytest.raises(MemoryError):
        _train(native, records(), memory_limit_bytes=budget)
    assert consumed == [True]
    assert _state(native) == before
