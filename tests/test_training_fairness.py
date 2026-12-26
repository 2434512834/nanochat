import json

import pytest

from nanochat.training_routes.fairness import FairSampler
from scripts.indexer_train import document_windows


def test_weighted_coverage_resume_and_zero_weight():
    queue = FairSampler(17)

    def draw(q):
        name = q.choose(("main", "small", "disabled"), (3, 1, 0))
        return name, q.index(name, 6 if name == "main" else 2)

    prefix = [draw(queue) for _ in range(3)]
    snapshot = queue.snapshot()
    tail = [draw(queue) for _ in range(5)]
    restored = FairSampler(17, json.loads(json.dumps(snapshot)))
    assert [draw(restored) for _ in range(5)] == tail
    assert queue.report() == restored.report()
    assert queue.report()["source_share"] == {"main": .75, "small": .25}
    for source, n in (("main", 6), ("small", 2)):
        assert sorted(i for name, i in prefix + tail if name == source) == list(range(n))
    assert queue.report()["max_source_wait_draws"]["small"] <= 3


def test_distributed_fair_pass():
    ranks = [FairSampler(17) for _ in range(3)]
    indices = [queue.index("main", 7, rank, 3) for _ in range(7) for rank, queue in enumerate(ranks)]
    for start in range(0, 21, 7):
        assert sorted(indices[start:start + 7]) == list(range(7))


@pytest.mark.parametrize("weights,reason", [
    ((1e308, 1e308), "finite sum"),
    ((1., 2. ** -54), "sampling resolution"),
    ((2. ** -54, 1.), "sampling resolution"),
])
def test_unrepresentable_sft_source_weights_do_not_commit_a_draw(weights, reason):
    sampler = FairSampler(17)
    sampler.index("train", 4)
    before = sampler.snapshot()

    with pytest.raises(ValueError, match=reason):
        sampler.choose(("train", "replay"), weights)

    assert sampler.snapshot() == before
    restored = FairSampler(17, before)
    assert sampler.choose(("train", "replay"), (2., 1.)) == restored.choose(("train", "replay"), (2., 1.))


def test_permutation_cache_never_advances_a_prefetched_consumer(monkeypatch):
    producer = FairSampler(42)
    baseline = FairSampler(42)
    calls = []
    original = producer.permutation

    def build(name, size, epoch):
        calls.append((name, size, epoch))
        return original(name, size, epoch)

    monkeypatch.setattr(producer, "permutation", build)
    for draw in range(8):
        for name, size in (("train", 13), ("tiny", 5)):
            epoch, offset = divmod(3 * draw + 2, size)
            start, stride = baseline.permutation(name, size, epoch)
            assert producer.index(name, size, 2, 3) == (start + stride * offset) % size
    assert [epoch for name, _, epoch in calls if name == "train"] == [0, 1]
    assert [epoch for name, _, epoch in calls if name == "tiny"] == list(range(5))
    snapshot = json.loads(json.dumps(producer.snapshot()))
    assert set(snapshot) == {"counts", "last", "credit", "max_gap"}
    tail = [producer.index("train", 13, 2, 3) for _ in range(20)]
    consumer = FairSampler(42, snapshot)
    assert [consumer.index("train", 13, 2, 3) for _ in range(20)] == tail
    producer.restore(snapshot)
    assert [producer.index("train", 13, 2, 3) for _ in range(20)] == tail
    assert producer.report() == consumer.report()
    # A different size can still be in the same epoch.
    start, stride = baseline.permutation("new", 19, 0)
    producer.index("new", 18)
    assert producer.index("new", 19) == (start + stride) % 19


def test_indexer_preserves_each_next_token_once():
    for size in range(2, 30):
        tokens = list(range(size))
        windows = list(document_windows(tokens, 5, True))
        assert all(2 <= len(w) <= 5 for w in windows)
        assert [t for window in windows for t in window[1:]] == tokens[1:]
        assert list(document_windows(tokens, 5, False)) == [tokens[:5]]
